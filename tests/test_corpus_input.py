from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from literature_llm.corpus_input import (
    discover_directory,
    load_dataset_manifest,
    read_document,
    resolve_dataset_input,
)


class CorpusInputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)

    def test_directory_discovery_is_recursive_and_does_not_merge_works(self) -> None:
        (self.root / "part-a.txt").write_text("甲", encoding="utf-8")
        (self.root / "book" / "part-b.txt").parent.mkdir()
        (self.root / "book" / "part-b.txt").write_text("乙", encoding="utf-8")
        (self.root / "book" / ".hidden.txt").write_text("ignore", encoding="utf-8")
        (self.root / "notes.csv").write_text("ignore", encoding="utf-8")
        (self.root / "README.md").write_text("documentation", encoding="utf-8")

        dataset = discover_directory(self.root, dataset_id="sample")

        self.assertEqual(dataset.document_ids, ("book/part-b.txt", "part-a.txt"))
        self.assertEqual(dataset.work_ids, dataset.document_ids)
        self.assertEqual(dataset.fingerprint(), dataset.fingerprint())
        self.assertEqual(read_document(dataset.documents[0]).text, "乙")

    def test_manifest_groups_documents_into_one_work_and_keeps_metadata(self) -> None:
        (self.root / "one.txt").write_text("第一卷", encoding="utf-8")
        (self.root / "two.txt").write_text("第二卷", encoding="utf-8")
        manifest_path = self.root / "dataset.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "dataset_id": "series",
                    "root": ".",
                    "documents": [
                        {
                            "document_id": "series/01",
                            "path": "one.txt",
                            "work_id": "series",
                            "title": "第一卷",
                            "metadata": {"language": "zh"},
                        },
                        {
                            "document_id": "series/02",
                            "path": "two.txt",
                            "work_id": "series",
                        },
                    ],
                    "works": [{"work_id": "series", "title": "系列", "order": 1}],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        dataset = load_dataset_manifest(manifest_path)

        self.assertEqual(dataset.dataset_id, "series")
        self.assertEqual(dataset.work_ids, ("series",))
        self.assertEqual(dataset.documents[0].metadata["language"], "zh")
        self.assertEqual(dataset.to_dict(include_file_fingerprints=False)["documents"][0]["path"], "one.txt")
        self.assertEqual(resolve_dataset_input(manifest_path).fingerprint(), dataset.fingerprint())

    def test_fingerprint_is_independent_of_manifest_document_order(self) -> None:
        first = self.root / "one.txt"
        second = self.root / "two.txt"
        first.write_text("一", encoding="utf-8")
        second.write_text("二", encoding="utf-8")
        manifest_path = self.root / "dataset.json"
        payload = {
            "dataset_id": "series",
            "documents": [
                {"document_id": "one", "path": "one.txt", "work_id": "one"},
                {"document_id": "two", "path": "two.txt", "work_id": "two"},
            ],
        }
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")
        first_fingerprint = load_dataset_manifest(manifest_path).fingerprint()
        payload["documents"].reverse()
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(first_fingerprint, load_dataset_manifest(manifest_path).fingerprint())

    def test_manifest_rejects_unknown_work_and_duplicate_document_ids(self) -> None:
        (self.root / "one.txt").write_text("x", encoding="utf-8")
        manifest_path = self.root / "bad.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "dataset_id": "bad",
                    "documents": [
                        {"document_id": "same", "path": "one.txt", "work_id": "missing"},
                        {"document_id": "same", "path": "one.txt", "work_id": "missing"},
                    ],
                    "works": [{"work_id": "other"}],
                }
            ),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "duplicate document_id"):
            load_dataset_manifest(manifest_path)

    def test_strict_decode_reports_encoding_error(self) -> None:
        source = self.root / "gb.txt"
        source.write_bytes("中文".encode("gb18030"))
        dataset = resolve_dataset_input(source, encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "could not decode"):
            read_document(dataset.documents[0])

    def test_manifest_rejects_absolute_and_escaping_paths(self) -> None:
        source = self.root / "one.txt"
        source.write_text("x", encoding="utf-8")
        for path_value in ("../outside.txt", str(source)):
            manifest_path = self.root / "dataset.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "dataset_id": "bad",
                        "documents": [{"path": path_value}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "relative to root|escapes root"):
                load_dataset_manifest(manifest_path)


if __name__ == "__main__":
    unittest.main()
