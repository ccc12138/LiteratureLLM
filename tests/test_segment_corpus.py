import json
import tempfile
import unittest
from pathlib import Path

from literature_llm.segment_corpus import segment_corpus


class SegmentCorpusTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.source = self.root / "sample.txt"

    def test_sections_paragraphs_and_sentences_keep_exact_source_spans(self) -> None:
        original = "第一部\r\n第一章 开始\r\n甲说：你好。乙回答！\r\n\r\n第二章 重复\r\n再次出现。\r\n"
        self.source.write_bytes(original.encode("utf-8"))

        report, segments = segment_corpus(
            self.source,
            encoding="utf-8",
            paragraph_mode="line",
            include_sentences=True,
        )

        self.assertEqual(report["heading_count"], 3)
        sections = [segment for segment in segments if segment["segment_type"] == "section"]
        self.assertEqual([section["title"] for section in sections], ["第一部", "第一章 开始", "第二章 重复"])
        self.assertNotEqual(sections[1]["segment_id"], sections[2]["segment_id"])

        for segment in segments:
            source_ref = segment.get("source_ref", {})
            if "text" in segment:
                self.assertEqual(
                    original[source_ref["start_offset"] : source_ref["end_offset"]],
                    segment["text"],
                )

        paragraphs = [segment for segment in segments if segment["segment_type"] == "paragraph"]
        first_paragraph = paragraphs[0]
        sentences = [
            segment
            for segment in segments
            if segment["segment_type"] == "sentence"
            and segment["parent_id"] == first_paragraph["segment_id"]
        ]
        self.assertEqual("".join(sentence["text"] for sentence in sentences), first_paragraph["text"])

    def test_manual_overrides_can_accept_and_ignore_duplicate_titles(self) -> None:
        self.source.write_text("作品甲\n第一章\n作品甲\n正文\n", encoding="utf-8")
        overrides = self.root / "overrides.json"
        overrides.write_text(
            json.dumps(
                {
                    "headings": [
                        {"line": 1, "level": 1, "title": "作品甲"},
                        {"line": 3, "level": 1, "title": "作品甲"},
                    ],
                    "ignore_ranges": [[2, 2]],
                }
            ),
            encoding="utf-8",
        )

        report, segments = segment_corpus(
            self.source,
            encoding="utf-8",
            paragraph_mode="line",
            overrides_path=overrides,
        )

        sections = [segment for segment in segments if segment["segment_type"] == "section"]
        self.assertEqual(len(sections), 2)
        self.assertEqual(report["unresolved_override_lines"], [])
        paragraphs = [segment for segment in segments if segment["segment_type"] == "paragraph"]
        self.assertEqual([paragraph["text"] for paragraph in paragraphs], ["正文"])

    def test_chinese_acts_and_prologue_sections_are_detected(self) -> None:
        original = "序 章 白帝城\n开场。\n第一幕 卡塞尔之门\n正文一。\n第二幕 黄金瞳\n正文二。\n"
        self.source.write_text(original, encoding="utf-8")

        report, segments = segment_corpus(
            self.source,
            encoding="utf-8",
            paragraph_mode="line",
        )

        sections = [segment for segment in segments if segment["segment_type"] == "section"]
        self.assertEqual(
            [section["title"] for section in sections],
            ["序 章 白帝城", "第一幕 卡塞尔之门", "第二幕 黄金瞳"],
        )
        self.assertEqual(report["heading_count"], 3)


if __name__ == "__main__":
    unittest.main()

class SegmentDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)

    def test_segment_dataset_preserves_document_and_work_provenance(self) -> None:
        from literature_llm.corpus_input import resolve_dataset_input
        from literature_llm.segment_corpus import segment_dataset

        root = self.root / "library"
        root.mkdir()
        first = root / "first.txt"
        second = root / "second.txt"
        first.write_text("第一章\n甲。\n", encoding="utf-8")
        second.write_text("第二章\n乙。\n", encoding="utf-8")
        manifest = root / "dataset.json"
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "dataset_id": "library",
                    "root": ".",
                    "documents": [
                        {
                            "document_id": "book/01",
                            "path": "first.txt",
                            "work_id": "book",
                            "role": "primary_text",
                            "order": 0,
                        },
                        {
                            "document_id": "book/02",
                            "path": "second.txt",
                            "work_id": "book",
                            "role": "appendix",
                            "order": 1,
                            "exclude_from_training": True,
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        report, segments = segment_dataset(resolve_dataset_input(manifest), paragraph_mode="line")

        self.assertEqual(report["document_count"], 2)
        self.assertEqual({item["document_id"] for item in segments}, {"book/01", "book/02"})
        self.assertEqual({item["work_id"] for item in segments}, {"book"})
        self.assertTrue(any(item["training_eligible"] for item in segments))
        self.assertTrue(any(not item["training_eligible"] for item in segments))
        for segment in segments:
            source_ref = segment.get("source_ref", {})
            if "text" in segment:
                document = first if segment["document_id"] == "book/01" else second
                text = document.read_text(encoding="utf-8")
                self.assertEqual(text[source_ref["start_offset"] : source_ref["end_offset"]], segment["text"])

    def test_blank_paragraphs_can_be_split_at_line_boundaries(self) -> None:
        source = self.root / "long.txt"
        source.write_text("abcdefghij\nklmnopqrst\nuvwxyz\n", encoding="utf-8")

        report, segments = segment_corpus(
            source,
            encoding="utf-8",
            paragraph_mode="blank",
            max_paragraph_characters=12,
        )

        paragraphs = [segment for segment in segments if segment["segment_type"] == "paragraph"]
        self.assertEqual(report["paragraph_count"], 3)
        self.assertEqual([segment["text"] for segment in paragraphs], ["abcdefghij", "klmnopqrst", "uvwxyz"])
        raw = source.read_text(encoding="utf-8")
        for segment in paragraphs:
            source_ref = segment["source_ref"]
            self.assertEqual(raw[source_ref["start_offset"] : source_ref["end_offset"]], segment["text"])
