from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .dataset_splits import reviewed_manifest_error, validate_split_manifest

PASS_IDS = {f"P{number:02d}" for number in range(1, 10)}
TASK_KINDS = {"coverage", "follow_up", "review", "synthesis"}
TASK_STATUSES = {"queued", "in_progress", "completed", "blocked", "stopped"}
STOP_REASONS = {
    "evidence_sufficient",
    "no_new_information",
    "repetition",
    "insufficient_evidence",
    "budget_exhausted",
    "scope_unavailable",
    "superseded",
}
CREATED_BY = {"human", "orchestrator", "research_agent"}
GRANULARITIES = {f"L{level}" for level in range(1, 9)}
TASK_FIELDS = {
    "schema_version",
    "task_id",
    "task_kind",
    "pass_id",
    "question",
    "scope",
    "parent_task_id",
    "trigger_asset_ids",
    "focus_tags",
    "priority",
    "status",
    "budget",
    "stop_policy",
    "stop_reason",
    "created_by",
}


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _string_list(value: Any, allowed: set[str] | None = None) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(_non_empty_string(item) for item in value)
        and len(value) == len(set(value))
        and (allowed is None or all(item in allowed for item in value))
    )


def validate_task(task: Any, line_number: int | None = None) -> list[str]:
    prefix = f"line {line_number}: " if line_number is not None else ""
    if not isinstance(task, dict):
        return [f"{prefix}task must be an object"]

    errors = []
    unknown = set(task) - TASK_FIELDS
    if unknown:
        errors.append(f"{prefix}unknown task fields {sorted(unknown)}")
    required = {
        "schema_version",
        "task_id",
        "task_kind",
        "pass_id",
        "question",
        "scope",
        "priority",
        "status",
        "budget",
        "stop_policy",
        "created_by",
    }
    missing = required - set(task)
    if missing:
        errors.append(f"{prefix}missing required fields {sorted(missing)}")
    if task.get("schema_version") != "1.0":
        errors.append(f"{prefix}schema_version must be '1.0'")
    if not _non_empty_string(task.get("task_id")):
        errors.append(f"{prefix}task_id must be a non-empty string")
    if not isinstance(task.get("task_kind"), str) or task["task_kind"] not in TASK_KINDS:
        errors.append(f"{prefix}task_kind must be one of {sorted(TASK_KINDS)}")
    if not isinstance(task.get("pass_id"), str) or task["pass_id"] not in PASS_IDS:
        errors.append(f"{prefix}pass_id must be one of {sorted(PASS_IDS)}")
    if not _non_empty_string(task.get("question")):
        errors.append(f"{prefix}question must be a non-empty string")
    if not isinstance(task.get("created_by"), str) or task["created_by"] not in CREATED_BY:
        errors.append(f"{prefix}created_by must be one of {sorted(CREATED_BY)}")

    scope = task.get("scope")
    if not isinstance(scope, dict):
        errors.append(f"{prefix}scope must be an object")
    else:
        unknown_scope = set(scope) - {"dataset_id", "data_split", "segment_ids", "granularity"}
        if unknown_scope:
            errors.append(f"{prefix}scope has unknown fields {sorted(unknown_scope)}")
        if not _non_empty_string(scope.get("dataset_id")):
            errors.append(f"{prefix}scope.dataset_id must be a non-empty string")
        if scope.get("data_split") != "train":
            errors.append(f"{prefix}SEE tasks may only use data_split 'train'")
        if not _string_list(scope.get("segment_ids")):
            errors.append(f"{prefix}scope.segment_ids must be a non-empty unique string array")
        if "granularity" in scope and not _string_list(
            scope["granularity"], GRANULARITIES
        ):
            errors.append(f"{prefix}scope.granularity contains invalid values")

    if "parent_task_id" in task and not _non_empty_string(task["parent_task_id"]):
        errors.append(f"{prefix}parent_task_id must be a non-empty string")
    if "trigger_asset_ids" in task and not _string_list(task["trigger_asset_ids"]):
        errors.append(f"{prefix}trigger_asset_ids must be a non-empty unique string array")
    if "focus_tags" in task and not _string_list(task["focus_tags"]):
        errors.append(f"{prefix}focus_tags must be a non-empty unique string array")

    priority = task.get("priority")
    if not isinstance(priority, dict):
        errors.append(f"{prefix}priority must be an object")
    else:
        unknown_priority = set(priority) - {
            "score",
            "rationale",
            "coverage_gap",
            "information_value",
            "uncertainty",
            "conflict",
            "novelty",
            "estimated_cost",
        }
        if unknown_priority:
            errors.append(f"{prefix}priority has unknown fields {sorted(unknown_priority)}")
        score = priority.get("score")
        if not isinstance(score, int) or isinstance(score, bool) or not 0 <= score <= 100:
            errors.append(f"{prefix}priority.score must be an integer from 0 to 100")
        if not _non_empty_string(priority.get("rationale")):
            errors.append(f"{prefix}priority.rationale must be a non-empty string")
        for field in (
            "coverage_gap",
            "information_value",
            "uncertainty",
            "conflict",
            "novelty",
        ):
            if field in priority:
                value = priority[field]
                if (
                    not isinstance(value, (float, int))
                    or isinstance(value, bool)
                    or not 0 <= value <= 1
                ):
                    errors.append(f"{prefix}priority.{field} must be between 0 and 1")
        if "estimated_cost" in priority:
            value = priority["estimated_cost"]
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
                errors.append(f"{prefix}priority.estimated_cost must be non-negative")

    if not isinstance(task.get("status"), str) or task["status"] not in TASK_STATUSES:
        errors.append(f"{prefix}status must be one of {sorted(TASK_STATUSES)}")
    status = task.get("status")
    if isinstance(status, str) and status in {"completed", "stopped"}:
        if not isinstance(task.get("stop_reason"), str) or task["stop_reason"] not in STOP_REASONS:
            errors.append(f"{prefix}{status} tasks require a valid stop_reason")
    elif "stop_reason" in task and (
        not isinstance(task["stop_reason"], str)
        or task["stop_reason"] not in STOP_REASONS
    ):
        errors.append(f"{prefix}stop_reason must be one of {sorted(STOP_REASONS)}")

    budget = task.get("budget")
    if not isinstance(budget, dict):
        errors.append(f"{prefix}budget must be an object")
    else:
        unknown_budget = set(budget) - {
            "max_model_calls",
            "max_input_tokens",
            "max_output_tokens",
        }
        if unknown_budget:
            errors.append(f"{prefix}budget has unknown fields {sorted(unknown_budget)}")
        for field in ("max_model_calls", "max_input_tokens", "max_output_tokens"):
            value = budget.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                errors.append(f"{prefix}budget.{field} must be a positive integer")

    stop_policy = task.get("stop_policy")
    if not isinstance(stop_policy, dict):
        errors.append(f"{prefix}stop_policy must be an object")
    else:
        unknown_stop_policy = set(stop_policy) - {
            "stagnation_rounds",
            "require_cited_findings",
            "minimum_independent_sources",
            "human_review_required_for_acceptance",
        }
        if unknown_stop_policy:
            errors.append(f"{prefix}stop_policy has unknown fields {sorted(unknown_stop_policy)}")
        stagnation_rounds = stop_policy.get("stagnation_rounds")
        if (
            not isinstance(stagnation_rounds, int)
            or isinstance(stagnation_rounds, bool)
            or stagnation_rounds < 1
        ):
            errors.append(f"{prefix}stop_policy.stagnation_rounds must be positive")
        if not isinstance(stop_policy.get("require_cited_findings"), bool):
            errors.append(f"{prefix}stop_policy.require_cited_findings must be boolean")
        if "minimum_independent_sources" in stop_policy:
            minimum_sources = stop_policy["minimum_independent_sources"]
            if (
                not isinstance(minimum_sources, int)
                or isinstance(minimum_sources, bool)
                or minimum_sources < 1
            ):
                errors.append(
                    f"{prefix}stop_policy.minimum_independent_sources must be positive"
                )
        if "human_review_required_for_acceptance" in stop_policy and not isinstance(
            stop_policy["human_review_required_for_acceptance"], bool
        ):
            errors.append(
                f"{prefix}stop_policy.human_review_required_for_acceptance must be boolean"
            )
    return errors


def validate_tasks(
    tasks: list[Any],
    require_closed_lineage: bool = False,
    train_segments_by_dataset: dict[str, set[str]] | None = None,
) -> list[str]:
    errors = []
    task_lines: dict[str, int] = {}
    for line_number, task in enumerate(tasks, start=1):
        errors.extend(validate_task(task, line_number))
        if isinstance(task, dict) and _non_empty_string(task.get("task_id")):
            task_id = task["task_id"]
            if task_id in task_lines:
                errors.append(
                    f"line {line_number}: task_id '{task_id}' duplicates line {task_lines[task_id]}"
                )
            else:
                task_lines[task_id] = line_number

    for line_number, task in enumerate(tasks, start=1):
        if not isinstance(task, dict):
            continue
        scope = task.get("scope")
        if isinstance(scope, dict) and train_segments_by_dataset is not None:
            dataset_id = scope.get("dataset_id")
            allowed_segments = (
                train_segments_by_dataset.get(dataset_id)
                if _non_empty_string(dataset_id)
                else None
            )
            if allowed_segments is None:
                errors.append(
                    f"line {line_number}: dataset '{dataset_id}' is missing from the train split manifest"
                )
            elif isinstance(scope.get("segment_ids"), list):
                for segment_id in scope["segment_ids"]:
                    if (
                        _non_empty_string(segment_id)
                        and segment_id not in allowed_segments
                    ):
                        errors.append(
                            f"line {line_number}: segment '{segment_id}' is not in the "
                            f"train split for dataset '{dataset_id}'"
                        )
        parent_id = task.get("parent_task_id")
        if parent_id == task.get("task_id"):
            errors.append(f"line {line_number}: task cannot be its own parent")
        elif (
            require_closed_lineage
            and _non_empty_string(parent_id)
            and parent_id not in task_lines
        ):
            errors.append(f"line {line_number}: parent task '{parent_id}' is missing")

    if require_closed_lineage:
        for task in tasks:
            if not isinstance(task, dict):
                continue
            visited = set()
            current = task
            while (
                isinstance(current, dict)
                and _non_empty_string(current.get("parent_task_id"))
                and current["parent_task_id"] in task_lines
            ):
                current_id = current.get("task_id")
                if current_id in visited:
                    errors.append(f"task lineage cycle includes '{current_id}'")
                    break
                visited.add(current_id)
                parent_line = task_lines[current["parent_task_id"]]
                current = tasks[parent_line - 1]
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a JSONL queue of bounded semantic research tasks."
    )
    parser.add_argument("source_file", type=Path, help="Path to the task queue JSONL")
    parser.add_argument(
        "--closed-lineage",
        action="store_true",
        help="Require parent tasks to appear in this file and reject cycles",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        required=True,
        help="Frozen train/development/sealed-test assignment manifest",
    )
    args = parser.parse_args(argv)

    try:
        tasks = []
        with args.source_file.open(encoding="utf-8") as source_file:
            for line_number, line in enumerate(source_file, start=1):
                if not line.strip():
                    continue
                try:
                    tasks.append(json.loads(line))
                except json.JSONDecodeError as error:
                    print(f"line {line_number}: invalid JSON ({error.msg})", file=sys.stderr)
                    return 1
    except OSError as error:
        print(f"Could not read task queue: {error}", file=sys.stderr)
        return 2

    try:
        split_manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        manifest_errors, _ = validate_split_manifest(split_manifest)
        if manifest_errors:
            raise ValueError("; ".join(manifest_errors))
        review_error = reviewed_manifest_error(split_manifest)
        if review_error:
            raise ValueError(review_error)
        dataset_id = split_manifest["dataset_id"]
        train_segment_ids = split_manifest["train_segment_ids"]
        train_segments_by_dataset = {dataset_id: set(train_segment_ids)}
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        print(f"Could not read split manifest: {error}", file=sys.stderr)
        return 2

    errors = validate_tasks(
        tasks,
        require_closed_lineage=args.closed_lineage,
        train_segments_by_dataset=train_segments_by_dataset,
    )
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Validated {len(tasks)} research tasks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
