from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .dataset_splits import SOURCE_HASH, reviewed_manifest_error, validate_split_manifest

BENCHMARK_CATEGORIES = {"A", "B", "C", "D", "E", "F"}
DATA_SPLITS = {"development", "sealed_test"}
RESPONSE_MODES = {"short_text", "long_text", "structured", "creative"}


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _string_list(value: Any, minimum: int = 1) -> bool:
    return (
        isinstance(value, list)
        and len(value) >= minimum
        and all(_non_empty_string(item) for item in value)
        and len(value) == len(set(value))
    )


def _integer(value: Any, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _finite_number(value: Any) -> bool:
    if isinstance(value, int) and not isinstance(value, bool):
        return True
    if not isinstance(value, float):
        return False
    return math.isfinite(value)


def fingerprint_source_corpus(path: Path) -> str:
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if not path.is_dir():
        raise ValueError(f"source corpus path is not a file or directory: {path}")

    inventory = []
    for source_path in sorted(item for item in path.rglob("*") if item.is_file()):
        relative_path = source_path.relative_to(path).as_posix()
        source_bytes = source_path.read_bytes()
        inventory.append(
            {
                "path": relative_path,
                "size_bytes": len(source_bytes),
                "sha256": hashlib.sha256(source_bytes).hexdigest(),
            }
        )
    if not inventory:
        raise ValueError("source corpus directory contains no files")
    canonical_inventory = json.dumps(
        inventory, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical_inventory).hexdigest()


def validate_evaluation_example(example: Any, line_number: int | None = None) -> list[str]:
    prefix = f"line {line_number}: " if line_number is not None else ""
    if not isinstance(example, dict):
        return [f"{prefix}evaluation example must be an object"]

    allowed_fields = {
        "schema_version",
        "case_id",
        "dataset_id",
        "benchmark_category",
        "data_split",
        "access_level",
        "task",
        "input",
        "target",
        "rubric",
        "source_group_ids",
        "source_refs",
        "provenance",
        "tags",
    }
    errors = []
    unknown = set(example) - allowed_fields
    if unknown:
        errors.append(f"{prefix}unknown evaluation fields {sorted(unknown)}")

    required_fields = allowed_fields - {"source_refs", "tags"}
    missing = required_fields - set(example)
    if missing:
        errors.append(f"{prefix}missing required fields {sorted(missing)}")

    if example.get("schema_version") != "1.0":
        errors.append(f"{prefix}schema_version must be '1.0'")
    for field in ("case_id", "dataset_id"):
        if not _non_empty_string(example.get(field)):
            errors.append(f"{prefix}{field} must be a non-empty string")

    category = example.get("benchmark_category")
    if not isinstance(category, str) or category not in BENCHMARK_CATEGORIES:
        errors.append(f"{prefix}benchmark_category must be one of A-F")

    data_split = example.get("data_split")
    if not isinstance(data_split, str) or data_split not in DATA_SPLITS:
        errors.append(f"{prefix}data_split must be development or sealed_test")
    expected_access = "open" if data_split == "development" else "restricted"
    if example.get("access_level") != expected_access:
        errors.append(f"{prefix}{data_split} records require access_level '{expected_access}'")

    task = example.get("task")
    if not isinstance(task, dict):
        errors.append(f"{prefix}task must be an object")
    else:
        if set(task) != {"instruction", "response_mode", "capability_tags"}:
            errors.append(f"{prefix}task must contain instruction, response_mode and capability_tags only")
        if not _non_empty_string(task.get("instruction")):
            errors.append(f"{prefix}task.instruction must be a non-empty string")
        response_mode = task.get("response_mode")
        if not isinstance(response_mode, str) or response_mode not in RESPONSE_MODES:
            errors.append(f"{prefix}task.response_mode must be one of {sorted(RESPONSE_MODES)}")
        if not _string_list(task.get("capability_tags")):
            errors.append(f"{prefix}task.capability_tags must be a non-empty unique string array")

    input_data = example.get("input")
    if not isinstance(input_data, dict):
        errors.append(f"{prefix}input must be an object")
    else:
        if set(input_data) - {"prompt", "context", "messages"}:
            errors.append(f"{prefix}input has unknown fields")
        if not _non_empty_string(input_data.get("prompt")):
            errors.append(f"{prefix}input.prompt must be a non-empty string")
        if "context" in input_data and not _non_empty_string(input_data["context"]):
            errors.append(f"{prefix}input.context must be a non-empty string")
        if "messages" in input_data:
            messages = input_data["messages"]
            if not isinstance(messages, list) or not messages:
                errors.append(f"{prefix}input.messages must be a non-empty array")
            else:
                for index, message in enumerate(messages):
                    if not isinstance(message, dict) or set(message) != {"role", "content"}:
                        errors.append(f"{prefix}input.messages[{index}] must contain role and content only")
                    elif (
                        not isinstance(message.get("role"), str)
                        or message["role"] not in {"system", "user", "assistant"}
                        or not _non_empty_string(message.get("content"))
                    ):
                        errors.append(f"{prefix}input.messages[{index}] has invalid role/content")

    target = example.get("target")
    if not isinstance(target, dict) or not target:
        errors.append(f"{prefix}target must be a non-empty object")
    else:
        target_fields = {"reference_answer", "expected_evidence", "expected_behaviors", "known_limits"}
        if set(target) - target_fields:
            errors.append(f"{prefix}target has unknown fields")
        for field in target_fields:
            if field not in target:
                continue
            value = target[field]
            if field == "reference_answer":
                if not _non_empty_string(value):
                    errors.append(f"{prefix}target.reference_answer must be a non-empty string")
            elif not _string_list(value):
                errors.append(f"{prefix}target.{field} must be a non-empty unique string array")

    rubric = example.get("rubric")
    if (
        not isinstance(rubric, dict)
        or "dimensions" not in rubric
        or set(rubric) - {"dimensions", "review_notes"}
    ):
        errors.append(f"{prefix}rubric must contain dimensions and optional review_notes")
    else:
        dimensions = rubric.get("dimensions")
        if not isinstance(dimensions, list) or not dimensions:
            errors.append(f"{prefix}rubric.dimensions must be a non-empty array")
        else:
            dimension_ids = []
            for index, dimension in enumerate(dimensions):
                if not isinstance(dimension, dict) or set(dimension) != {"dimension_id", "description"}:
                    errors.append(f"{prefix}rubric.dimensions[{index}] must contain dimension_id and description only")
                    continue
                if not _non_empty_string(dimension.get("dimension_id")) or not _non_empty_string(
                    dimension.get("description")
                ):
                    errors.append(f"{prefix}rubric.dimensions[{index}] has an empty field")
                dimension_ids.append(dimension.get("dimension_id"))
            valid_ids = [value for value in dimension_ids if _non_empty_string(value)]
            if len(valid_ids) != len(set(valid_ids)):
                errors.append(f"{prefix}rubric dimension IDs must be unique")
        if "review_notes" in rubric and not isinstance(rubric["review_notes"], str):
            errors.append(f"{prefix}rubric.review_notes must be a string")

    if not _string_list(example.get("source_group_ids")):
        errors.append(f"{prefix}source_group_ids must be a non-empty unique string array")

    source_refs = example.get("source_refs", [])
    if not isinstance(source_refs, list):
        errors.append(f"{prefix}source_refs must be an array")
    else:
        seen_refs = set()
        for index, source_ref in enumerate(source_refs):
            ref_prefix = f"{prefix}source_refs[{index}]"
            if not isinstance(source_ref, dict):
                errors.append(f"{ref_prefix} must be an object")
                continue
            allowed_ref_fields = {
                "corpus_id", "document_id", "source_sha256", "encoding",
                "start_offset", "end_offset", "offset_unit",
            }
            if set(source_ref) != allowed_ref_fields:
                errors.append(f"{ref_prefix} has missing or unknown fields")
            for field in ("corpus_id", "document_id", "encoding"):
                if not _non_empty_string(source_ref.get(field)):
                    errors.append(f"{ref_prefix}.{field} must be a non-empty string")
            digest = source_ref.get("source_sha256")
            if not isinstance(digest, str) or not SOURCE_HASH.fullmatch(digest):
                errors.append(f"{ref_prefix}.source_sha256 must be lowercase SHA-256 hex")
            start = source_ref.get("start_offset")
            end = source_ref.get("end_offset")
            if not _integer(start) or not _integer(end, 1) or end <= start:
                errors.append(f"{ref_prefix} offsets must satisfy 0 <= start < end")
            if source_ref.get("offset_unit") != "unicode_code_point":
                errors.append(f"{ref_prefix}.offset_unit must be 'unicode_code_point'")
            ref_key = json.dumps(source_ref, sort_keys=True)
            if ref_key in seen_refs:
                errors.append(f"{ref_prefix} duplicates an earlier reference")
            seen_refs.add(ref_key)

    provenance = example.get("provenance")
    if not isinstance(provenance, dict):
        errors.append(f"{prefix}provenance must be an object")
    else:
        if set(provenance) - {"created_by", "producer", "model_id", "method", "version"}:
            errors.append(f"{prefix}provenance has unknown fields")
        if "created_by" not in provenance or "method" not in provenance:
            errors.append(f"{prefix}provenance requires created_by and method")
        created_by = provenance.get("created_by")
        if not isinstance(created_by, str) or created_by not in {"human", "model", "imported"}:
            errors.append(f"{prefix}provenance.created_by is invalid")
        for field in ("producer", "method", "version"):
            if field in provenance and not _non_empty_string(provenance[field]):
                errors.append(f"{prefix}provenance.{field} must be a non-empty string")
        if created_by == "model" and not _non_empty_string(provenance.get("model_id")):
            errors.append(f"{prefix}model provenance requires model_id")
        if "model_id" in provenance and not _non_empty_string(provenance["model_id"]):
            errors.append(f"{prefix}provenance.model_id must be a non-empty string")

    if "tags" in example and not _string_list(example["tags"], minimum=0):
        errors.append(f"{prefix}tags must be a unique string array")
    return errors


def validate_evaluation_examples(
    examples: list[Any],
    manifest: Any,
    training_examples: list[Any] | None = None,
    source_file_sha256: str | None = None,
    source_corpus_sha256: str | None = None,
) -> list[str]:
    errors, groups_by_split = validate_split_manifest(manifest)
    if errors:
        return errors
    review_error = reviewed_manifest_error(manifest)
    if review_error:
        return [review_error]

    if not examples:
        errors.append("evaluation file must contain at least one example")
        return errors

    dataset_id = manifest["dataset_id"]
    if (
        source_corpus_sha256 is not None
        and manifest.get("source_corpus_sha256") != source_corpus_sha256
    ):
        errors.append("source corpus SHA-256 does not match the split manifest")
    seen_case_ids: dict[str, int] = {}
    observed_split: str | None = None
    observed_groups: set[str] = set()
    for line_number, example in enumerate(examples, start=1):
        errors.extend(validate_evaluation_example(example, line_number))
        if not isinstance(example, dict):
            continue
        case_id = example.get("case_id")
        if _non_empty_string(case_id):
            if case_id in seen_case_ids:
                errors.append(f"line {line_number}: case_id '{case_id}' duplicates line {seen_case_ids[case_id]}")
            else:
                seen_case_ids[case_id] = line_number
        if example.get("dataset_id") != dataset_id:
            errors.append(f"line {line_number}: dataset_id does not match split manifest")
        split = example.get("data_split")
        if isinstance(split, str) and split in DATA_SPLITS:
            if observed_split is None:
                observed_split = split
            elif split != observed_split:
                errors.append(f"line {line_number}: an evaluation file must contain one data_split only")
        group_ids = example.get("source_group_ids")
        if isinstance(group_ids, list):
            for group_id in group_ids:
                if not _non_empty_string(group_id):
                    continue
                observed_groups.add(group_id)
                if (
                    isinstance(split, str)
                    and split in groups_by_split
                    and group_id not in groups_by_split[split]
                ):
                    errors.append(f"line {line_number}: source group '{group_id}' is not assigned to {split}")

    if observed_split == "sealed_test":
        artifact = manifest.get("sealed_test_artifact")
        if not isinstance(artifact, dict):
            errors.append(
                "sealed_test evaluation requires sealed_test_artifact metadata in the split manifest"
            )
        else:
            if source_file_sha256 is not None and artifact["sha256"] != source_file_sha256:
                errors.append("sealed test file SHA-256 does not match the split manifest")
            if artifact["record_count"] != len(examples):
                errors.append("sealed test record count does not match the split manifest")

    if training_examples is not None:
        train_groups = groups_by_split["train"]
        for line_number, example in enumerate(training_examples, start=1):
            if not isinstance(example, dict):
                errors.append(f"training line {line_number}: example must be an object")
                continue
            group_ids = example.get("source_group_ids")
            if example.get("data_split") != "train":
                errors.append(f"training line {line_number}: data_split must be 'train'")
            if not _string_list(group_ids):
                errors.append(f"training line {line_number}: source_group_ids must be a non-empty array")
                continue
            for group_id in group_ids:
                if not _non_empty_string(group_id):
                    errors.append(
                        f"training line {line_number}: source_group_ids must contain non-empty strings"
                    )
                    continue
                if group_id not in train_groups:
                    errors.append(
                        f"training line {line_number}: source group '{group_id}' is not assigned to train"
                    )
                if group_id in observed_groups:
                    errors.append(
                        f"training line {line_number}: source group '{group_id}' overlaps evaluation data"
                    )
    return errors


def validate_evaluation_run_report(
    report: Any,
    examples: list[Any],
    manifest: Any,
    evaluation_file_sha256: str,
) -> list[str]:
    if not isinstance(report, dict):
        return ["evaluation run report must be an object"]
    errors = []
    allowed_fields = {
        "schema_version", "report_id", "dataset_id", "split_manifest_id", "data_split",
        "evaluation_file_sha256", "evaluated_at", "protocol_version", "run_configuration",
        "models", "case_results", "aggregate_results", "notes",
    }
    if set(report) - allowed_fields:
        errors.append("evaluation run report has unknown fields")
    required_fields = {
        "schema_version", "report_id", "dataset_id", "split_manifest_id", "data_split",
        "evaluation_file_sha256", "evaluated_at", "protocol_version", "models", "case_results",
    }
    if required_fields - set(report):
        errors.append(f"evaluation run report is missing fields {sorted(required_fields - set(report))}")
    if report.get("schema_version") != "1.0":
        errors.append("evaluation run report.schema_version must be '1.0'")
    for field in ("report_id", "dataset_id", "split_manifest_id", "protocol_version"):
        if not _non_empty_string(report.get(field)):
            errors.append(f"evaluation run report.{field} must be a non-empty string")
    data_split = report.get("data_split")
    if not isinstance(data_split, str) or data_split not in DATA_SPLITS:
        errors.append("evaluation run report.data_split must be development or sealed_test")
    digest = report.get("evaluation_file_sha256")
    if not isinstance(digest, str) or not SOURCE_HASH.fullmatch(digest):
        errors.append("evaluation run report.evaluation_file_sha256 must be lowercase SHA-256 hex")
    elif digest != evaluation_file_sha256:
        errors.append("evaluation run report hash does not match the evaluation file")
    try:
        evaluated_at = datetime.fromisoformat(report["evaluated_at"].replace("Z", "+00:00"))
        if evaluated_at.tzinfo is None:
            raise ValueError("timezone is required")
    except (AttributeError, KeyError, TypeError, ValueError):
        errors.append("evaluation run report.evaluated_at must be an ISO 8601 date-time with timezone")
    if "run_configuration" in report and not isinstance(report["run_configuration"], dict):
        errors.append("evaluation run report.run_configuration must be an object")
    if "notes" in report and not isinstance(report["notes"], str):
        errors.append("evaluation run report.notes must be a string")

    manifest_errors, _ = validate_split_manifest(manifest)
    if manifest_errors:
        errors.extend(manifest_errors)
    else:
        review_error = reviewed_manifest_error(manifest)
        if review_error:
            errors.append(review_error)
        if report.get("dataset_id") != manifest.get("dataset_id"):
            errors.append("evaluation run report.dataset_id does not match split manifest")
        if report.get("split_manifest_id") != manifest.get("manifest_id"):
            errors.append("evaluation run report.split_manifest_id does not match split manifest")
    observed_split = {
        example.get("data_split")
        for example in examples
        if isinstance(example, dict)
        and isinstance(example.get("data_split"), str)
        and example.get("data_split") in DATA_SPLITS
    }
    if (
        len(observed_split) == 1
        and isinstance(data_split, str)
        and data_split not in observed_split
    ):
        errors.append("evaluation run report.data_split does not match evaluation examples")

    models = report.get("models")
    model_ids: set[str] = set()
    if not isinstance(models, list) or not models:
        errors.append("evaluation run report.models must be a non-empty array")
    else:
        for index, model in enumerate(models):
            if not isinstance(model, dict):
                errors.append(f"evaluation run report.models[{index}] must be an object")
                continue
            allowed_model_fields = {
                "model_id", "role", "base_model_id", "weights_sha256", "inference_configuration",
            }
            if set(model) - allowed_model_fields:
                errors.append(f"evaluation run report.models[{index}] has unknown fields")
            model_id = model.get("model_id")
            if not _non_empty_string(model_id):
                errors.append(f"evaluation run report.models[{index}].model_id must be non-empty")
            elif model_id in model_ids:
                errors.append(f"evaluation run report.models duplicates model_id '{model_id}'")
            else:
                model_ids.add(model_id)
            role = model.get("role")
            if not isinstance(role, str) or role not in {"baseline", "candidate", "reference"}:
                errors.append(f"evaluation run report.models[{index}].role is invalid")
            if "base_model_id" in model and not _non_empty_string(model["base_model_id"]):
                errors.append(f"evaluation run report.models[{index}].base_model_id must be non-empty")
            weight_hash = model.get("weights_sha256")
            if weight_hash is not None and (
                not isinstance(weight_hash, str) or not SOURCE_HASH.fullmatch(weight_hash)
            ):
                errors.append(f"evaluation run report.models[{index}].weights_sha256 is invalid")
            if not isinstance(model.get("inference_configuration"), dict):
                errors.append(f"evaluation run report.models[{index}].inference_configuration must be an object")

    cases_by_id = {
        example.get("case_id"): example
        for example in examples
        if isinstance(example, dict) and _non_empty_string(example.get("case_id"))
    }
    case_results = report.get("case_results")
    result_pairs: set[tuple[str, str]] = set()
    if not isinstance(case_results, list) or not case_results:
        errors.append("evaluation run report.case_results must be a non-empty array")
    else:
        for index, result in enumerate(case_results):
            result_prefix = f"evaluation run report.case_results[{index}]"
            if not isinstance(result, dict):
                errors.append(f"{result_prefix} must be an object")
                continue
            allowed_result_fields = {
                "case_id", "model_id", "benchmark_category", "status", "rubric_scores",
                "error_tags", "response_sha256", "reviewer_disagreement",
            }
            required_result_fields = {
                "case_id", "model_id", "benchmark_category", "status", "rubric_scores", "error_tags",
            }
            if required_result_fields - set(result) or set(result) - allowed_result_fields:
                errors.append(f"{result_prefix} has missing or unknown fields")
            case_id = result.get("case_id")
            model_id = result.get("model_id")
            if not _non_empty_string(case_id):
                errors.append(f"{result_prefix}.case_id must be a non-empty string")
            elif case_id not in cases_by_id:
                errors.append(f"{result_prefix} references unknown case_id '{case_id}'")
            elif result.get("benchmark_category") != cases_by_id[case_id].get("benchmark_category"):
                errors.append(f"{result_prefix} benchmark category does not match evaluation case")
            if not _non_empty_string(model_id):
                errors.append(f"{result_prefix}.model_id must be a non-empty string")
            elif model_id not in model_ids:
                errors.append(f"{result_prefix} references unknown model_id '{model_id}'")
            if isinstance(case_id, str) and isinstance(model_id, str):
                pair = (case_id, model_id)
                if pair in result_pairs:
                    errors.append(f"{result_prefix} duplicates a case/model result")
                result_pairs.add(pair)
            status = result.get("status")
            scores = result.get("rubric_scores")
            if not isinstance(status, str) or status not in {"scored", "not_scored"}:
                errors.append(f"{result_prefix}.status is invalid")
            if not isinstance(scores, list):
                errors.append(f"{result_prefix}.rubric_scores must be an array")
                scores = []
            if status == "scored" and not scores:
                errors.append(f"{result_prefix} scored result requires rubric scores")
            if status == "not_scored" and scores:
                errors.append(f"{result_prefix} not_scored result cannot have rubric scores")
            error_tags = result.get("error_tags")
            if not _string_list(error_tags, minimum=0):
                errors.append(f"{result_prefix}.error_tags must be a unique string array")
            if "response_sha256" in result and (
                not isinstance(result["response_sha256"], str)
                or not SOURCE_HASH.fullmatch(result["response_sha256"])
            ):
                errors.append(f"{result_prefix}.response_sha256 is invalid")
            if "reviewer_disagreement" in result and not isinstance(
                result["reviewer_disagreement"], str
            ):
                errors.append(f"{result_prefix}.reviewer_disagreement must be a string")
            score_keys = set()
            for score_index, score in enumerate(scores):
                score_prefix = f"{result_prefix}.rubric_scores[{score_index}]"
                if not isinstance(score, dict):
                    errors.append(f"{score_prefix} must be an object")
                    continue
                allowed_score_fields = {
                    "dimension_id", "value", "scale", "evaluator_type", "evaluator_id", "rationale",
                }
                required_score_fields = {
                    "dimension_id", "value", "evaluator_type", "evaluator_id",
                }
                if required_score_fields - set(score) or set(score) - allowed_score_fields:
                    errors.append(f"{score_prefix} has missing or unknown fields")
                dimension_id = score.get("dimension_id")
                evaluator_id = score.get("evaluator_id")
                if not _non_empty_string(dimension_id) or not _non_empty_string(evaluator_id):
                    errors.append(f"{score_prefix} requires dimension_id and evaluator_id")
                value = score.get("value")
                if not (_finite_number(value) or isinstance(value, str)):
                    errors.append(f"{score_prefix}.value must be a finite number or string")
                evaluator_type = score.get("evaluator_type")
                if not isinstance(evaluator_type, str) or evaluator_type not in {"human", "model", "rule"}:
                    errors.append(f"{score_prefix}.evaluator_type is invalid")
                if "scale" in score and not _non_empty_string(score["scale"]):
                    errors.append(f"{score_prefix}.scale must be non-empty")
                if "rationale" in score and not isinstance(score["rationale"], str):
                    errors.append(f"{score_prefix}.rationale must be a string")
                if _non_empty_string(dimension_id) and _non_empty_string(evaluator_id):
                    key = (dimension_id, evaluator_id)
                    if key in score_keys:
                        errors.append(f"{score_prefix} duplicates a dimension/evaluator score")
                    score_keys.add(key)

    aggregate_results = report.get("aggregate_results", [])
    if not isinstance(aggregate_results, list):
        errors.append("evaluation run report.aggregate_results must be an array")
    else:
        for index, aggregate in enumerate(aggregate_results):
            if not isinstance(aggregate, dict):
                errors.append(f"evaluation run report.aggregate_results[{index}] must be an object")
                continue
            allowed_aggregate_fields = {
                "metric_id", "benchmark_category", "capability_tag", "value", "unit",
                "sample_count", "interval", "reviewer_disagreement",
            }
            required_aggregate_fields = {"metric_id", "value", "sample_count"}
            if required_aggregate_fields - set(aggregate) or set(aggregate) - allowed_aggregate_fields:
                errors.append(f"evaluation run report.aggregate_results[{index}] has missing or unknown fields")
            if not _non_empty_string(aggregate.get("metric_id")):
                errors.append(f"evaluation run report.aggregate_results[{index}].metric_id must be non-empty")
            if not _integer(aggregate.get("sample_count"), 1):
                errors.append(f"evaluation run report.aggregate_results[{index}].sample_count must be positive")
            if "benchmark_category" in aggregate and (
                not isinstance(aggregate["benchmark_category"], str)
                or aggregate["benchmark_category"] not in BENCHMARK_CATEGORIES
            ):
                errors.append(f"evaluation run report.aggregate_results[{index}].benchmark_category is invalid")
            if "capability_tag" in aggregate and not _non_empty_string(aggregate["capability_tag"]):
                errors.append(f"evaluation run report.aggregate_results[{index}].capability_tag must be non-empty")
            value = aggregate.get("value")
            if not (_finite_number(value) or isinstance(value, str)):
                errors.append(f"evaluation run report.aggregate_results[{index}].value must be a finite number or string")
            if "unit" in aggregate and not _non_empty_string(aggregate["unit"]):
                errors.append(f"evaluation run report.aggregate_results[{index}].unit must be non-empty")
            interval = aggregate.get("interval")
            if interval is not None:
                if (
                    not isinstance(interval, dict)
                    or set(interval) != {"lower", "upper", "method"}
                    or not _finite_number(interval.get("lower"))
                    or not _finite_number(interval.get("upper"))
                    or not _non_empty_string(interval.get("method"))
                ):
                    errors.append(f"evaluation run report.aggregate_results[{index}].interval is invalid")
                elif interval["lower"] > interval["upper"]:
                    errors.append(f"evaluation run report.aggregate_results[{index}].interval lower exceeds upper")
            disagreement = aggregate.get("reviewer_disagreement")
            if disagreement is not None:
                if (
                    not isinstance(disagreement, dict)
                    or set(disagreement) - {"review_count", "summary", "agreement_value", "agreement_scale"}
                    or not _integer(disagreement.get("review_count"), 2)
                    or not _non_empty_string(disagreement.get("summary"))
                ):
                    errors.append(f"evaluation run report.aggregate_results[{index}].reviewer_disagreement is invalid")
                elif "agreement_value" in disagreement and (
                    not _finite_number(disagreement["agreement_value"])
                ):
                    errors.append(f"evaluation run report.aggregate_results[{index}].agreement_value must be numeric")
                elif "agreement_scale" in disagreement and not _non_empty_string(disagreement["agreement_scale"]):
                    errors.append(f"evaluation run report.aggregate_results[{index}].agreement_scale must be non-empty")
    return errors


def _read_jsonl(path: Path) -> tuple[list[Any], bytes]:
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    examples = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            examples.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"line {line_number}: invalid JSON ({error.msg})") from error
    return examples, raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a development or sealed evaluation dataset against its split manifest."
    )
    parser.add_argument("evaluation_file", type=Path, help="Evaluation examples JSONL")
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--training-data", type=Path, help="Optional training examples JSONL for lineage checks")
    parser.add_argument("--source-corpus", type=Path, help="Optional raw source corpus for fingerprint verification")
    parser.add_argument("--run-report", type=Path, help="Optional evaluation run report JSON to validate")
    args = parser.parse_args(argv)

    try:
        examples, raw = _read_jsonl(args.evaluation_file)
        manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        training_examples = _read_jsonl(args.training_data)[0] if args.training_data else None
        run_report = json.loads(args.run_report.read_text(encoding="utf-8")) if args.run_report else None
        source_corpus_sha256 = (
            fingerprint_source_corpus(args.source_corpus)
            if args.source_corpus
            else None
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        print(f"Could not read evaluation inputs: {error}", file=sys.stderr)
        return 2

    errors = validate_evaluation_examples(
        examples,
        manifest,
        training_examples=training_examples,
        source_file_sha256=hashlib.sha256(raw).hexdigest(),
        source_corpus_sha256=source_corpus_sha256,
    )
    if run_report is not None:
        errors.extend(
            validate_evaluation_run_report(
                run_report,
                examples,
                manifest,
                hashlib.sha256(raw).hexdigest(),
            )
        )
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Validated {len(examples)} evaluation examples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
