import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from literature_llm.quality_review import build_quality_report
from literature_llm.training_data import (
    main,
    validate_source_files,
    validate_training_example,
    validate_training_examples,
    write_accepted_examples,
)

EXAMPLE_PATH = Path(__file__).parents[1] / "examples/training-data/training-examples.example.jsonl"


def load_examples() -> list[dict]:
    return [json.loads(line) for line in EXAMPLE_PATH.read_text(encoding="utf-8").splitlines()]


class TrainingDataValidationTests(unittest.TestCase):
    def test_heterogeneous_training_examples_validate(self) -> None:
        examples = load_examples()
        self.assertEqual(validate_training_examples(examples), [])

    def test_dpo_requires_a_preference_pair(self) -> None:
        example = copy.deepcopy(load_examples()[0])
        example["training_stage"] = "DPO"
        errors = validate_training_example(example)
        self.assertTrue(any("DPO examples must use preference_pair" in error for error in errors))

    def test_test_split_and_native_format_are_rejected(self) -> None:
        example = copy.deepcopy(load_examples()[0])
        example["data_split"] = "test"
        example["format"] = "instruction_response"
        errors = validate_training_example(example)
        self.assertTrue(any("data_split 'train'" in error for error in errors))
        self.assertTrue(any("native_corpus path must use native_text" in error for error in errors))

    def test_candidate_and_rejected_records_are_allowed(self) -> None:
        examples = load_examples()
        examples[0]["quality_control"]["status"] = "rejected"
        examples[0]["quality_control"]["decision_reasons"] = ["near-copy detected"]
        self.assertEqual(validate_training_examples(examples), [])

    def test_unknown_payload_fields_are_rejected(self) -> None:
        example = copy.deepcopy(load_examples()[1])
        example["payload"]["prompt_template"] = "unexpected top-level payload field"
        errors = validate_training_example(example)
        self.assertTrue(any("payload has unknown fields" in error for error in errors))

    def test_source_asset_and_group_manifests_are_checked(self) -> None:
        examples = load_examples()
        asset_errors = validate_training_examples(
            examples,
            available_asset_ids={"asset-interpretation-001"},
        )
        self.assertTrue(any("asset-abstract-pattern-001' is unavailable" in error for error in asset_errors))

        group_errors = validate_training_examples(
            examples,
            allowed_source_groups={"group-train-native-001"},
        )
        self.assertTrue(any("source group 'group-train-transfer-001' is not allowed" in error for error in group_errors))

    def test_source_hash_and_offsets_are_checked_against_files(self) -> None:
        examples = load_examples()
        source = Path(__file__).parent / "fixtures/source.txt"
        self.assertEqual(
            validate_source_files(examples, {"example-document": source}), []
        )
        examples[0]["source_refs"][0]["end_offset"] = 99
        errors = validate_source_files(examples, {"example-document": source})
        self.assertTrue(any("offsets exceed" in error for error in errors))

    def test_export_only_keeps_accepted_records(self) -> None:
        examples = load_examples()
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "accepted.jsonl"
            count = write_accepted_examples(examples, destination)
            exported = [
                json.loads(line)
                for line in destination.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(count, 2)
        self.assertEqual(
            {item["example_id"] for item in exported},
            {"train-native-001", "train-preference-001"},
        )

    def test_malformed_enums_and_references_report_errors_without_crashing(self) -> None:
        example = copy.deepcopy(load_examples()[1])
        example["format"] = []
        example["path"] = {}
        example["provenance"]["contributors"][0]["role"] = []
        example["source_refs"][0]["document_id"] = []
        errors = validate_training_example(example)
        self.assertTrue(any("format must be one of" in error for error in errors))
        self.assertTrue(any("path must be one of" in error for error in errors))
        self.assertTrue(any("invalid role" in error for error in errors))
        source_errors = validate_source_files(
            [example], {"example-document": Path(__file__).parent / "fixtures/source.txt"}
        )
        self.assertTrue(any("invalid document_id" in error for error in source_errors))

    def test_malformed_line_numbers_report_errors_without_crashing(self) -> None:
        example = copy.deepcopy(load_examples()[0])
        example["source_refs"][0]["line_start"] = "one"
        example["source_refs"][0]["line_end"] = 2
        errors = validate_training_example(example)
        self.assertTrue(any("line_start must be a positive integer" in error for error in errors))

    def test_schema_constraints_are_checked_by_python_validator(self) -> None:
        example = copy.deepcopy(load_examples()[1])
        example["capability_tags"] = "reasoning"
        example["quality_control"]["decision_reasons"] = []
        example["difficulty"]["basis"]["context_span"] = "wide"
        example["provenance"]["unexpected"] = "value"
        errors = validate_training_example(example)
        self.assertTrue(any("capability_tags must be" in error for error in errors))
        self.assertTrue(any("decision_reasons must be a non-empty" in error for error in errors))
        self.assertTrue(any("context_span must be a non-negative number" in error for error in errors))
        self.assertTrue(any("provenance has unknown fields" in error for error in errors))

    def test_cpt_path_and_format_constraints_are_checked(self) -> None:
        example = copy.deepcopy(load_examples()[0])
        example["path"] = "comprehension_reasoning"
        example["format"] = "instruction_response"
        example["payload"] = {"prompt": "Question", "target": "Answer"}
        errors = validate_training_example(example)
        self.assertTrue(any("CPT examples must use native_corpus" in error for error in errors))
        self.assertTrue(any("CPT examples must use a text" in error for error in errors))

    def test_invalid_source_encoding_is_reported_without_crashing(self) -> None:
        example = copy.deepcopy(load_examples()[0])
        example["source_refs"][0]["encoding"] = []
        errors = validate_source_files(
            [example], {"example-document": Path(__file__).parent / "fixtures/source.txt"}
        )
        self.assertTrue(any("cannot decode" in error for error in errors))

    def test_export_helper_rejects_invalid_examples(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "accepted.jsonl"
            with self.assertRaises(ValueError):
                write_accepted_examples([{}], destination)
            self.assertFalse(destination.exists())

    def test_cli_refuses_export_over_source_and_manifest_files(self) -> None:
        examples = EXAMPLE_PATH
        source = Path(__file__).parent / "fixtures/source.txt"
        split_manifest = Path(__file__).parents[1] / "examples/evaluation/split-manifest.example.json"
        assets = Path(__file__).parents[1] / "examples/training-data/available-assets.example.json"
        source_bytes = source.read_bytes()
        manifest_bytes = split_manifest.read_bytes()

        with contextlib.redirect_stderr(io.StringIO()):
            source_result = main([
                str(examples),
                "--split-manifest", str(split_manifest),
                "--available-assets", str(assets),
                "--source", f"example-document={source}",
                "--export-accepted", str(source),
            ])
            groups_result = main([
                str(examples),
                "--split-manifest", str(split_manifest),
                "--available-assets", str(assets),
                "--source", f"example-document={source}",
                "--export-accepted", str(split_manifest),
            ])
            report_result = main([
                str(examples),
                "--split-manifest", str(split_manifest),
                "--available-assets", str(assets),
                "--source", f"example-document={source}",
                "--quality-report", str(source),
            ])

        self.assertEqual(source_result, 2)
        self.assertEqual(groups_result, 2)
        self.assertEqual(report_result, 2)
        self.assertEqual(source.read_bytes(), source_bytes)
        self.assertEqual(split_manifest.read_bytes(), manifest_bytes)

    def test_cli_requires_training_source_group_manifest(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
            main([str(EXAMPLE_PATH)])
        self.assertEqual(result.exception.code, 2)

    def test_accepted_examples_require_all_quality_checks_to_pass(self) -> None:
        example = copy.deepcopy(load_examples()[0])
        example["quality_control"]["checks"][0]["status"] = "not_run"
        errors = validate_training_example(example)
        self.assertTrue(any("accepted examples require all quality checks to pass" in error for error in errors))

    def test_dpo_pair_with_identical_responses_is_rejected(self) -> None:
        example = copy.deepcopy(load_examples()[3])
        example["payload"]["rejected"] = "  " + example["payload"]["chosen"] + "  "
        errors = validate_training_example(example)
        self.assertTrue(any("DPO chosen and rejected responses must differ" in error for error in errors))

    def test_quality_report_is_deterministic_and_summarizes_duplicates(self) -> None:
        examples = load_examples()
        duplicate = copy.deepcopy(examples[1])
        duplicate["example_id"] = "duplicate-payload"
        examples.append(duplicate)

        report = build_quality_report(examples, "a" * 64)
        repeated_report = build_quality_report(examples, "a" * 64)

        self.assertEqual(report, repeated_report)
        self.assertEqual(report["record_count"], 5)
        self.assertEqual(report["source_dataset_sha256"], "a" * 64)
        self.assertEqual(report["counts"]["quality_status"]["candidate"], 3)
        self.assertEqual(
            report["exact_payload_duplicates"][0]["example_ids"],
            ["duplicate-payload", "train-reasoning-001"],
        )


if __name__ == "__main__":
    unittest.main()
