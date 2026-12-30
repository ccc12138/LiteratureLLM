from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from literature_llm.corpus_prepare import prepare_corpus


class CorpusPrepareTests(unittest.TestCase):
    def test_prepare_runs_audit_segmentation_and_draft_split_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "work.txt"
            source.write_text(
                "\n".join(
                    line
                    for number in range(1, 20)
                    for line in (f"第{number}章", f"正文段落 {number}。")
                )
                + "\n",
                encoding="utf-8",
            )
            output = root / "prepared"
            result = prepare_corpus(
                source,
                output,
                "generic-work",
                encoding="utf-8",
                paragraph_mode="line",
                split_mode="auto",
            )

            self.assertEqual(result["manifest"]["review_status"], "draft")
            self.assertEqual(result["manifest"]["split_config"]["mode"], "contiguous_sections")
            for filename in (
                "audit.json",
                "segments.jsonl",
                "segmentation-report.json",
                "split-manifest.json",
                "split-manifest.review.json",
            ):
                self.assertTrue((output / filename).is_file(), filename)

            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                prepare_corpus(source, output, "generic-work", encoding="utf-8")

            review = json.loads((output / "split-manifest.review.json").read_text())
            self.assertEqual(review["manifest_id"], result["manifest"]["manifest_id"])
            self.assertIn("small_group_review", review)

    def test_prepare_accepts_manifest_with_multiple_works_and_keeps_local_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "a.txt").write_text("甲一。\n\n甲二。\n", encoding="utf-8")
            (root / "b.txt").write_text("乙一。\n\n乙二。\n", encoding="utf-8")
            (root / "c.txt").write_text("丙一。\n\n丙二。\n", encoding="utf-8")
            manifest_path = root / "dataset.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "dataset_id": "library",
                        "root": ".",
                        "documents": [
                            {"document_id": "a", "path": "a.txt", "work_id": "a", "order": 0},
                            {"document_id": "b", "path": "b.txt", "work_id": "b", "order": 1},
                            {"document_id": "c", "path": "c.txt", "work_id": "c", "order": 2},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            output = root / "prepared"
            result = prepare_corpus(
                manifest_path,
                output,
                dataset_manifest=manifest_path,
                paragraph_mode="blank",
            )

            self.assertEqual(result["manifest"]["split_config"]["mode"], "work_holdout")
            self.assertEqual(result["manifest"]["source_group_strategy"], "explicit_work_id")
            segments = [json.loads(line) for line in (output / "segments.jsonl").read_text().splitlines()]
            paragraphs = [segment for segment in segments if segment["segment_type"] == "paragraph"]
            self.assertEqual({segment["document_id"] for segment in paragraphs}, {"a", "b", "c"})
            self.assertEqual({segment["work_id"] for segment in paragraphs}, {"a", "b", "c"})
            self.assertEqual(
                {segment["source_ref"]["document_id"] for segment in paragraphs}, {"a", "b", "c"}
            )

    def test_prepare_does_not_split_one_work_across_multiple_files_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "volume-1.txt").write_text("第一章\n甲。\n", encoding="utf-8")
            (root / "volume-2.txt").write_text("第二章\n乙。\n", encoding="utf-8")
            manifest_path = root / "dataset.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "dataset_id": "library",
                        "documents": [
                            {"document_id": "v1", "path": "volume-1.txt", "work_id": "book"},
                            {"document_id": "v2", "path": "volume-2.txt", "work_id": "book"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "multiple documents for one work_id"):
                prepare_corpus(manifest_path, root / "prepared", dataset_manifest=manifest_path)


if __name__ == "__main__":
    unittest.main()
