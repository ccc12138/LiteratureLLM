import contextlib
import copy
import io
import json
import unittest
from pathlib import Path

from literature_llm.semantic_research import main, validate_task, validate_tasks

EXAMPLES_PATH = Path(__file__).parents[1] / "examples/semantic-research/research-tasks.example.jsonl"


def load_tasks() -> list[dict]:
    return [json.loads(line) for line in EXAMPLES_PATH.read_text(encoding="utf-8").splitlines()]


class SemanticResearchTaskValidationTests(unittest.TestCase):
    def test_cli_requires_train_split_manifest(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
            main([str(EXAMPLES_PATH)])
        self.assertEqual(result.exception.code, 2)

    def test_cli_validates_against_required_train_split_manifest(self) -> None:
        manifest = Path(__file__).parents[1] / "examples/evaluation/split-manifest.example.json"
        self.assertEqual(main([
            str(EXAMPLES_PATH),
            "--closed-lineage",
            "--split-manifest", str(manifest),
        ]), 0)

    def test_example_queue_has_train_only_closed_lineage(self) -> None:
        tasks = load_tasks()
        self.assertEqual(validate_tasks(tasks, require_closed_lineage=True), [])

    def test_sealed_test_split_is_rejected(self) -> None:
        task = copy.deepcopy(load_tasks()[0])
        task["scope"]["data_split"] = "test"
        errors = validate_task(task)
        self.assertTrue(any("only use data_split 'train'" in error for error in errors))

    def test_completed_tasks_require_stop_reason(self) -> None:
        task = copy.deepcopy(load_tasks()[0])
        task["status"] = "completed"
        errors = validate_task(task)
        self.assertTrue(any("require a valid stop_reason" in error for error in errors))

    def test_lineage_cycles_and_duplicate_ids_are_rejected(self) -> None:
        tasks = load_tasks()
        tasks[0]["parent_task_id"] = tasks[1]["task_id"]
        tasks[1]["parent_task_id"] = tasks[0]["task_id"]
        cycle_errors = validate_tasks(tasks, require_closed_lineage=True)
        self.assertTrue(any("lineage cycle" in error for error in cycle_errors))

        tasks[1]["task_id"] = tasks[0]["task_id"]
        duplicate_errors = validate_tasks(tasks)
        self.assertTrue(any("duplicates line" in error for error in duplicate_errors))

    def test_malformed_enum_types_are_reported_without_crashing(self) -> None:
        task = copy.deepcopy(load_tasks()[0])
        task["pass_id"] = ["P01"]
        task["status"] = []
        errors = validate_task(task)
        self.assertTrue(any("pass_id must be one of" in error for error in errors))
        self.assertTrue(any("status must be one of" in error for error in errors))

    def test_train_manifest_rejects_segment_ids_outside_train_allowlist(self) -> None:
        tasks = load_tasks()
        manifest = {
            "fictional-literary-example": {"segment-a", "segment-b", "segment-c"}
        }
        errors = validate_tasks(tasks, train_segments_by_dataset=manifest)
        self.assertTrue(any("segment 'segment-d' is not in the train split" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
