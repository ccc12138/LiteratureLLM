import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from literature_llm.evaluation_data import (
    fingerprint_source_corpus,
    main,
    validate_evaluation_example,
    validate_evaluation_examples,
    validate_evaluation_run_report,
    validate_split_manifest,
)

ROOT = Path(__file__).parents[1]
EXAMPLES_PATH = ROOT / "examples/evaluation/development-examples.example.jsonl"
MANIFEST_PATH = ROOT / "examples/evaluation/split-manifest.example.json"
TRAINING_PATH = ROOT / "examples/training-data/training-examples.example.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def make_run_report() -> dict:
    case = load_jsonl(EXAMPLES_PATH)[0]
    return {
        "schema_version": "1.0",
        "report_id": "development-run-example-001",
        "dataset_id": "fictional-literary-example",
        "split_manifest_id": "fictional-literary-example-split-v1",
        "data_split": "development",
        "evaluation_file_sha256": hashlib.sha256(EXAMPLES_PATH.read_bytes()).hexdigest(),
        "evaluated_at": "2026-12-14T10:00:00Z",
        "protocol_version": "example-protocol-1.0",
        "run_configuration": {"temperature": 0},
        "models": [
            {
                "model_id": "placeholder-baseline",
                "role": "baseline",
                "inference_configuration": {"temperature": 0},
            }
        ],
        "case_results": [
            {
                "case_id": case["case_id"],
                "model_id": "placeholder-baseline",
                "benchmark_category": case["benchmark_category"],
                "status": "scored",
                "rubric_scores": [
                    {
                        "dimension_id": "evidence_accuracy",
                        "value": 3,
                        "scale": "illustrative 0-4 scale",
                        "evaluator_type": "human",
                        "evaluator_id": "reviewer-1",
                    }
                ],
                "error_tags": [],
            }
        ],
        "aggregate_results": [
            {
                "metric_id": "evidence_accuracy_mean",
                "benchmark_category": "E",
                "value": 3,
                "sample_count": 1,
                "interval": {"lower": 2.5, "upper": 3.5, "method": "illustrative"},
                "reviewer_disagreement": {"review_count": 2, "summary": "Example only"},
            }
        ],
    }


class EvaluationDataValidationTests(unittest.TestCase):
    def test_development_examples_are_valid_and_separate_from_training_groups(self) -> None:
        examples = load_jsonl(EXAMPLES_PATH)
        training_examples = load_jsonl(TRAINING_PATH)
        self.assertEqual(
            validate_evaluation_examples(examples, load_manifest(), training_examples), []
        )

    def test_duplicate_case_ids_are_rejected(self) -> None:
        examples = load_jsonl(EXAMPLES_PATH)
        examples[1]["case_id"] = examples[0]["case_id"]
        errors = validate_evaluation_examples(examples, load_manifest())
        self.assertTrue(any("duplicates line" in error for error in errors))

    def test_evaluation_groups_must_match_assigned_split(self) -> None:
        example = copy.deepcopy(load_jsonl(EXAMPLES_PATH)[0])
        example["source_group_ids"] = ["group-train-native-001"]
        errors = validate_evaluation_examples([example], load_manifest())
        self.assertTrue(any("is not assigned to development" in error for error in errors))

    def test_training_groups_must_all_be_assigned_to_train(self) -> None:
        training_examples = load_jsonl(TRAINING_PATH)
        training_examples[0]["source_group_ids"] = ["group-development-example-001"]
        errors = validate_evaluation_examples(
            load_jsonl(EXAMPLES_PATH), load_manifest(), training_examples
        )
        self.assertTrue(any("is not assigned to train" in error for error in errors))
        self.assertTrue(any("overlaps evaluation data" in error for error in errors))

    def test_empty_evaluation_file_is_rejected(self) -> None:
        errors = validate_evaluation_examples([], load_manifest())
        self.assertTrue(any("must contain at least one example" in error for error in errors))

    def test_training_lineage_requires_train_split(self) -> None:
        training_examples = load_jsonl(TRAINING_PATH)
        training_examples[0]["data_split"] = "development"
        errors = validate_evaluation_examples(
            load_jsonl(EXAMPLES_PATH), load_manifest(), training_examples
        )
        self.assertTrue(any("data_split must be 'train'" in error for error in errors))

    def test_manifest_rejects_group_overlap_between_splits(self) -> None:
        manifest = load_manifest()
        manifest["assignments"]["development"].append("group-train-native-001")
        errors, _ = validate_split_manifest(manifest)
        self.assertTrue(any("assigned to both" in error for error in errors))

    def test_source_corpus_fingerprint_is_checked_when_supplied(self) -> None:
        errors = validate_evaluation_examples(
            load_jsonl(EXAMPLES_PATH),
            load_manifest(),
            source_corpus_sha256="f" * 64,
        )
        self.assertTrue(any("source corpus SHA-256 does not match" in error for error in errors))

    def test_source_directory_fingerprint_changes_with_file_content(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            corpus_directory = Path(temporary_directory) / "corpus"
            corpus_directory.mkdir()
            (corpus_directory / "b.txt").write_text("second", encoding="utf-8")
            (corpus_directory / "a.txt").write_text("first", encoding="utf-8")
            original = fingerprint_source_corpus(corpus_directory)
            (corpus_directory / "a.txt").write_text("changed", encoding="utf-8")
            changed = fingerprint_source_corpus(corpus_directory)
        self.assertNotEqual(original, changed)

    def test_split_manifest_requires_segment_allowlist_for_see(self) -> None:
        manifest = load_manifest()
        del manifest["train_segment_ids"]
        errors, _ = validate_split_manifest(manifest)
        self.assertTrue(any("train_segment_ids must be" in error for error in errors))

    def test_sealed_test_file_is_bound_to_manifest_hash_and_count(self) -> None:
        example = copy.deepcopy(load_jsonl(EXAMPLES_PATH)[0])
        example["case_id"] = "sealed-boundary-001"
        example["data_split"] = "sealed_test"
        example["access_level"] = "restricted"
        example["source_group_ids"] = ["group-sealed-example-001"]
        raw = (json.dumps(example, ensure_ascii=False) + "\n").encode("utf-8")
        manifest = load_manifest()
        manifest["sealed_test_artifact"] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "record_count": 1,
            "access_level": "restricted",
        }
        errors = validate_evaluation_examples(
            [example], manifest, source_file_sha256=hashlib.sha256(raw).hexdigest()
        )
        self.assertEqual(errors, [])

        manifest["sealed_test_artifact"]["sha256"] = "f" * 64
        errors = validate_evaluation_examples(
            [example], manifest, source_file_sha256=hashlib.sha256(raw).hexdigest()
        )
        self.assertTrue(any("SHA-256 does not match" in error for error in errors))

    def test_sealed_test_requires_manifest_artifact_metadata(self) -> None:
        example = copy.deepcopy(load_jsonl(EXAMPLES_PATH)[0])
        example["data_split"] = "sealed_test"
        example["access_level"] = "restricted"
        manifest = load_manifest()
        errors = validate_evaluation_examples([example], manifest)
        self.assertTrue(any("requires sealed_test_artifact metadata" in error for error in errors))

    def test_malformed_nested_types_are_reported_without_crashing(self) -> None:
        example = copy.deepcopy(load_jsonl(EXAMPLES_PATH)[0])
        example["task"]["response_mode"] = []
        example["input"]["messages"] = [{"role": [], "content": "bad"}]
        example["provenance"]["created_by"] = []
        errors = validate_evaluation_example(example)
        self.assertTrue(any("response_mode" in error for error in errors))
        self.assertTrue(any("role/content" in error for error in errors))
        self.assertTrue(any("created_by is invalid" in error for error in errors))

    def test_cli_validates_development_records_and_training_lineage(self) -> None:
        result = main([
            str(EXAMPLES_PATH),
            "--split-manifest", str(MANIFEST_PATH),
            "--training-data", str(TRAINING_PATH),
        ])
        self.assertEqual(result, 0)

    def test_cli_rejects_sealed_file_hash_mismatch(self) -> None:
        example = copy.deepcopy(load_jsonl(EXAMPLES_PATH)[0])
        example["case_id"] = "sealed-cli-001"
        example["data_split"] = "sealed_test"
        example["access_level"] = "restricted"
        example["source_group_ids"] = ["group-sealed-example-001"]
        with tempfile.TemporaryDirectory() as temporary_directory:
            eval_path = Path(temporary_directory) / "sealed.jsonl"
            eval_path.write_text(json.dumps(example) + "\n", encoding="utf-8")
            manifest = load_manifest()
            manifest["sealed_test_artifact"] = {
                "sha256": "f" * 64,
                "record_count": 1,
                "access_level": "restricted",
            }
            manifest_path = Path(temporary_directory) / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            result = main([
                str(eval_path),
                "--split-manifest", str(manifest_path),
            ])
        self.assertEqual(result, 1)

    def test_evaluation_run_report_matches_dataset_manifest_and_cases(self) -> None:
        examples = load_jsonl(EXAMPLES_PATH)
        report = make_run_report()
        file_hash = hashlib.sha256(EXAMPLES_PATH.read_bytes()).hexdigest()
        self.assertEqual(
            validate_evaluation_run_report(report, examples, load_manifest(), file_hash), []
        )

        report["case_results"][0]["benchmark_category"] = "A"
        errors = validate_evaluation_run_report(report, examples, load_manifest(), file_hash)
        self.assertTrue(any("category does not match" in error for error in errors))

    def test_evaluation_run_report_hash_is_bound_to_input_file(self) -> None:
        errors = validate_evaluation_run_report(
            make_run_report(),
            load_jsonl(EXAMPLES_PATH),
            load_manifest(),
            "f" * 64,
        )
        self.assertTrue(any("hash does not match" in error for error in errors))

    def test_cli_validates_evaluation_run_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            report_path = Path(temporary_directory) / "run-report.json"
            report_path.write_text(json.dumps(make_run_report()), encoding="utf-8")
            self.assertEqual(main([
                str(EXAMPLES_PATH),
                "--split-manifest", str(MANIFEST_PATH),
                "--training-data", str(TRAINING_PATH),
                "--run-report", str(report_path),
            ]), 0)

    def test_malformed_evaluation_run_report_reports_errors_without_crashing(self) -> None:
        report = make_run_report()
        report["data_split"] = []
        report["case_results"][0]["case_id"] = []
        report["case_results"][0]["model_id"] = []
        report["case_results"][0]["status"] = []
        errors = validate_evaluation_run_report(
            report,
            load_jsonl(EXAMPLES_PATH),
            load_manifest(),
            hashlib.sha256(EXAMPLES_PATH.read_bytes()).hexdigest(),
        )
        self.assertTrue(any("data_split" in error for error in errors))
        self.assertTrue(any("case_id must be" in error for error in errors))
        self.assertTrue(any("model_id must be" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
