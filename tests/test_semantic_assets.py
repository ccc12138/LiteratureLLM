import copy
import hashlib
import json
import unittest
from pathlib import Path

from literature_llm.semantic_assets import (
    validate_asset,
    validate_assets,
    validate_source_locations,
)

EXAMPLE_PATH = Path(__file__).parents[1] / "examples/semantic-assets/semantic-assets.example.jsonl"


def load_examples() -> list[dict]:
    return [json.loads(line) for line in EXAMPLE_PATH.read_text(encoding="utf-8").splitlines()]


class SemanticAssetValidationTests(unittest.TestCase):
    def test_json_schema_is_valid_json_with_expected_version(self) -> None:
        schema_path = Path(__file__).parents[1] / "schemas/semantic-asset.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertEqual(schema["properties"]["schema_version"]["const"], "1.0")

    def test_heterogeneous_examples_validate_with_closed_references(self) -> None:
        assets = load_examples()
        self.assertEqual(validate_assets(assets, require_closed_references=True), [])

    def test_non_synthetic_assets_require_source_evidence(self) -> None:
        asset = copy.deepcopy(load_examples()[0])
        asset["source_refs"] = []
        errors = validate_asset(asset)
        self.assertTrue(any("require at least one source_ref" in error for error in errors))

    def test_offsets_must_be_nonempty_and_references_can_be_closed(self) -> None:
        assets = load_examples()
        assets[0]["source_refs"][0]["end_offset"] = 0
        assets[1]["related_assets"][0]["target_id"] = "missing-asset"
        errors = validate_assets(assets, require_closed_references=True)
        self.assertTrue(any("end_offset must be greater" in error for error in errors))
        self.assertTrue(any("related asset 'missing-asset' is missing" in error for error in errors))

    def test_payload_remains_heterogeneous_but_top_level_is_checked(self) -> None:
        asset = copy.deepcopy(load_examples()[0])
        asset["payload"]["additional_domain_specific_field"] = {"values": [1, 2, 3]}
        self.assertEqual(validate_asset(asset), [])
        asset["unregistered_top_level_field"] = True
        self.assertTrue(any("unknown top-level fields" in error for error in validate_asset(asset)))

    def test_source_hash_and_offset_bounds_can_be_checked_against_source(self) -> None:
        source = Path(__file__).parent / "fixtures/source.txt"
        assets = load_examples()
        source_text = source.read_text(encoding="utf-8")
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        for asset in assets[:2]:
            asset["source_refs"] = [
                {
                    "corpus_id": "test-corpus",
                    "document_id": "test-document",
                    "source_sha256": source_hash,
                    "encoding": "utf-8",
                    "start_offset": 0,
                    "end_offset": len(source_text),
                    "offset_unit": "unicode_code_point",
                }
            ]

        self.assertEqual(
            validate_source_locations(assets, {"test-document": source}), []
        )
        assets[0]["source_refs"][0]["end_offset"] = len(source_text) + 1
        errors = validate_source_locations(assets, {"test-document": source})
        self.assertTrue(any("offsets exceed" in error for error in errors))

    def test_source_validator_rejects_hash_mismatch(self) -> None:
        source = Path(__file__).parent / "fixtures/source.txt"
        asset = load_examples()[0]
        asset["source_refs"][0]["source_sha256"] = "b" * 64
        errors = validate_source_locations([asset], {"example-document": source})
        self.assertTrue(any("SHA-256 does not match" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
