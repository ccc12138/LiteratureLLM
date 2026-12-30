from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from literature_llm.dataset_manifest import (
    audit_dataset,
    dataset_manifest_fingerprint,
    load_dataset_manifest,
    resolve_dataset_documents,
    validate_dataset_manifest,
)


class DatasetManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        (self.root / "texts").mkdir()
        (self.root / "texts" / "a-1.txt").write_text("第一章\n甲。\n", encoding="utf-8")
        (self.root / "texts" / "a-2.txt").write_bytes("第二章\n乙。\n".encode("utf-16"))
        self.manifest_path = self.root / "dataset.json"

    def make_manifest(self) -> dict:
        return {
            "schema_version": "1.0",
            "dataset_id": "example",
            "language": "zh-Hans",
            "metadata": {"owner": "test"},
            "documents": [
                {
                    "document_id": "work-a-2",
                    "path": "texts/a-2.txt",
                    "work_id": "work-a",
                    "role": "primary_text",
                    "encoding": "utf-16",
                    "order": 1,
                },
                {
                    "document_id": "work-a-1",
                    "path": "texts/a-1.txt",
                    "work_id": "work-a",
                    "role": "primary_text",
                    "encoding": "utf-8",
                    "order": 0,
                    "group_id": "work-a",
                },
            ],
        }

    def write_manifest(self, manifest: dict | None = None) -> dict:
        manifest = manifest or self.make_manifest()
        self.manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return manifest

    def test_valid_multi_document_manifest_resolves_and_hashes(self) -> None:
        manifest = self.write_manifest()
        self.assertEqual(validate_dataset_manifest(manifest), [])
        loaded = load_dataset_manifest(self.manifest_path)
        documents = resolve_dataset_documents(self.manifest_path, loaded)

        self.assertEqual([document.document_id for document in documents], ["work-a-1", "work-a-2"])
        self.assertEqual(documents[0].relative_path, "texts/a-1.txt")
        self.assertEqual(documents[0].work_id, documents[1].work_id)
        self.assertEqual(documents[1].byte_count, len((self.root / "texts" / "a-2.txt").read_bytes()))
        self.assertEqual(len(documents[0].source_sha256), 64)

    def test_duplicate_document_id_is_rejected(self) -> None:
        manifest = self.make_manifest()
        manifest["documents"][1]["document_id"] = manifest["documents"][0]["document_id"]
        errors = validate_dataset_manifest(manifest)
        self.assertTrue(any("duplicate" in error for error in errors))
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_dataset_manifest(self.manifest_path)

    def test_missing_work_id_is_rejected(self) -> None:
        manifest = self.make_manifest()
        del manifest["documents"][0]["work_id"]
        errors = validate_dataset_manifest(manifest)
        self.assertTrue(any("work_id" in error for error in errors))

    def test_path_escape_is_rejected_before_resolution(self) -> None:
        manifest = self.make_manifest()
        manifest["documents"][0]["path"] = "../outside.txt"
        errors = validate_dataset_manifest(manifest)
        self.assertTrue(any("escape" in error for error in errors))
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "escape"):
            resolve_dataset_documents(self.manifest_path, manifest)

    def test_file_does_not_exist_is_rejected(self) -> None:
        manifest = self.make_manifest()
        manifest["documents"][0]["path"] = "texts/missing.txt"
        self.write_manifest(manifest)
        with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
            resolve_dataset_documents(self.manifest_path, manifest)

    def test_fingerprint_is_document_order_insensitive(self) -> None:
        self.write_manifest()
        loaded = load_dataset_manifest(self.manifest_path)
        first = dataset_manifest_fingerprint(self.manifest_path, loaded)
        loaded["documents"] = list(reversed(loaded["documents"]))
        second = dataset_manifest_fingerprint(self.manifest_path, loaded)
        self.assertEqual(first, second)

    def test_file_content_changes_fingerprint(self) -> None:
        manifest = self.write_manifest()
        first = dataset_manifest_fingerprint(self.manifest_path, manifest)
        (self.root / "texts" / "a-1.txt").write_text("改变内容。\n", encoding="utf-8")
        second = dataset_manifest_fingerprint(self.manifest_path, manifest)
        self.assertNotEqual(first, second)

    def test_audit_reports_hash_and_decoded_statistics(self) -> None:
        self.write_manifest()
        report = audit_dataset(self.manifest_path)
        self.assertEqual(report["dataset_id"], "example")
        self.assertEqual(report["document_count"], 2)
        self.assertEqual(report["errors"], [])
        self.assertEqual(len(report["dataset_fingerprint"]), 64)
        self.assertEqual(
            {item["document_id"] for item in report["documents"]},
            {"work-a-1", "work-a-2"},
        )
        for item in report["documents"]:
            self.assertEqual(len(item["source_sha256"]), 64)
            self.assertGreater(item["character_count"], 0)
            self.assertGreater(item["line_count"], 0)

    def test_audit_keeps_decode_errors_in_report(self) -> None:
        manifest = self.make_manifest()
        manifest["documents"][0]["encoding"] = "definitely-not-an-encoding"
        self.write_manifest(manifest)
        report = audit_dataset(self.manifest_path)
        self.assertIsNone(report["dataset_fingerprint"])
        self.assertTrue(any("decode" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
