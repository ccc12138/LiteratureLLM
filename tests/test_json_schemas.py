from __future__ import annotations

import json
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).parents[1]
SCHEMAS = ROOT / "schemas"
EXAMPLE_FIXTURES = {
    "dataset-input.schema.json": ["examples/datasets/dataset-manifest.example.json"],
    "dataset-manifest.schema.json": ["examples/datasets/dataset-manifest.example.json"],
    "evaluation-example.schema.json": ["examples/evaluation/development-examples.example.jsonl"],
    "evaluation-split-manifest.schema.json": ["examples/evaluation/split-manifest.example.json"],
    "research-result.schema.json": ["examples/semantic-research/research-results.example.jsonl"],
    "research-task.schema.json": ["examples/semantic-research/research-tasks.example.jsonl"],
    "semantic-asset.schema.json": ["examples/semantic-assets/semantic-assets.example.jsonl"],
    "training-example.schema.json": ["examples/training-data/training-examples.example.jsonl"],
}


def load_fixture(path: Path) -> list[object]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [json.loads(path.read_text(encoding="utf-8"))]


class JsonSchemaTests(unittest.TestCase):
    def test_every_public_schema_is_valid_draft_2020_12(self) -> None:
        for schema_path in sorted(SCHEMAS.glob("*.schema.json")):
            with self.subTest(schema=schema_path.name):
                schema = json.loads(schema_path.read_text(encoding="utf-8"))
                self.assertEqual(
                    schema.get("$schema"),
                    "https://json-schema.org/draft/2020-12/schema",
                )
                Draft202012Validator.check_schema(schema)

    def test_generic_examples_validate_against_their_schemas(self) -> None:
        for schema_name, fixture_paths in EXAMPLE_FIXTURES.items():
            schema = json.loads((SCHEMAS / schema_name).read_text(encoding="utf-8"))
            validator = Draft202012Validator(schema)
            for fixture_path in fixture_paths:
                for index, record in enumerate(load_fixture(ROOT / fixture_path)):
                    with self.subTest(schema=schema_name, fixture=fixture_path, record=index):
                        errors = sorted(validator.iter_errors(record), key=lambda error: list(error.path))
                        self.assertEqual(
                            errors,
                            [],
                            "\n".join(
                                f"{list(error.path)}: {error.message}" for error in errors
                            ),
                        )


if __name__ == "__main__":
    unittest.main()
