from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

from .dataset_splits import reviewed_manifest_error, validate_split_manifest
from .semantic_assets import validate_source_locations

PATHS = {
    "native_corpus",
    "knowledge_reconstruction",
    "comprehension_reasoning",
    "transfer",
    "creative_generation",
    "critique_correction",
}
STAGES = {"CPT", "SFT", "DPO"}
FORMATS = {
    "native_text",
    "knowledge_article",
    "research_report",
    "instruction_response",
    "multi_turn_dialogue",
    "completion",
    "transformation",
    "scenario_simulation",
    "positive_negative",
    "preference_pair",
}
INPUT_MODES = {
    "not_applicable",
    "closed_book",
    "context_conditioned",
    "continuation",
    "preference",
}
DIFFICULTIES = {f"TD{level}" for level in range(1, 8)}
QC_STATUSES = {"candidate", "accepted", "rejected"}
QC_CHECK_STATUSES = {"pass", "fail", "not_run"}
CONTRIBUTOR_ROLES = {"source_author", "generator", "teacher", "reviewer", "editor"}
PRODUCER_TYPES = {"human", "model", "rule", "pipeline"}
TOP_LEVEL_FIELDS = {
    "schema_version",
    "example_id",
    "path",
    "training_stage",
    "task",
    "format",
    "payload",
    "source_asset_ids",
    "source_refs",
    "source_group_ids",
    "data_split",
    "difficulty",
    "capability_tags",
    "provenance",
    "quality_control",
    "parent_example_ids",
}
PAYLOAD_FIELDS = {
    "text",
    "prompt",
    "target",
    "prefix",
    "continuation",
    "source_text",
    "instruction",
    "scenario",
    "flawed_response",
    "corrected_response",
    "error_type",
    "chosen",
    "rejected",
    "messages",
    "preference_rationale",
}


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _unique_strings(value: Any, minimum: int = 0) -> bool:
    return (
        isinstance(value, list)
        and len(value) >= minimum
        and all(_non_empty_string(item) for item in value)
        and len(value) == len(set(value))
    )


def _integer(value: Any, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and (isinstance(value, int) or math.isfinite(value))
    )


def _validate_source_ref(source_ref: Any, path: str) -> list[str]:
    errors = []
    expected = {
        "corpus_id",
        "document_id",
        "source_sha256",
        "encoding",
        "start_offset",
        "end_offset",
        "offset_unit",
        "line_start",
        "line_end",
    }
    if not isinstance(source_ref, dict):
        return [f"{path} must be an object"]
    unknown = set(source_ref) - expected
    if unknown:
        errors.append(f"{path} has unknown fields {sorted(unknown)}")
    for field in ("corpus_id", "document_id", "encoding"):
        if not _non_empty_string(source_ref.get(field)):
            errors.append(f"{path}.{field} must be a non-empty string")
    digest = source_ref.get("source_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        errors.append(f"{path}.source_sha256 must be lowercase SHA-256 hex")
    start = source_ref.get("start_offset")
    end = source_ref.get("end_offset")
    if not _integer(start) or not _integer(end, 1):
        errors.append(f"{path}.start_offset/end_offset must be non-negative integers")
    elif end <= start:
        errors.append(f"{path}.end_offset must be greater than start_offset")
    if source_ref.get("offset_unit") != "unicode_code_point":
        errors.append(f"{path}.offset_unit must be 'unicode_code_point'")
    for field in ("line_start", "line_end"):
        if field in source_ref and not _integer(source_ref[field], 1):
            errors.append(f"{path}.{field} must be a positive integer")
    if ("line_start" in source_ref) != ("line_end" in source_ref):
        errors.append(f"{path}.line_start and line_end must be provided together")
    elif (
        "line_start" in source_ref
        and _integer(source_ref["line_start"], 1)
        and _integer(source_ref["line_end"], 1)
        and source_ref["line_end"] < source_ref["line_start"]
    ):
        errors.append(f"{path}.line_end must be >= line_start")
    return errors


def _validate_payload(payload: Any, format_name: Any, stage: Any, path_name: Any) -> list[str]:
    errors = []
    if not isinstance(payload, dict):
        return ["payload must be an object"]
    unknown = set(payload) - PAYLOAD_FIELDS
    if unknown:
        errors.append(f"payload has unknown fields {sorted(unknown)}")

    requirements = {
        "native_text": {"text"},
        "knowledge_article": {"text"},
        "research_report": {"text"},
        "instruction_response": {"prompt", "target"},
        "multi_turn_dialogue": {"messages"},
        "completion": {"prefix", "continuation"},
        "transformation": {"source_text", "instruction", "target"},
        "scenario_simulation": {"scenario", "messages"},
        "positive_negative": {"prompt", "flawed_response", "corrected_response"},
        "preference_pair": {"prompt", "chosen", "rejected"},
    }
    required = requirements.get(format_name, set()) if isinstance(format_name, str) else set()
    for field in required:
        if field == "messages":
            messages = payload.get(field)
            if not isinstance(messages, list) or not messages:
                errors.append(f"payload.{field} must be a non-empty array")
            else:
                for index, message in enumerate(messages):
                    if not isinstance(message, dict) or set(message) != {"role", "content"}:
                        errors.append(
                            f"payload.messages[{index}] must contain role and content only"
                        )
                    elif (
                        not isinstance(message.get("role"), str)
                        or message["role"] not in {"system", "user", "assistant"}
                        or not _non_empty_string(message.get("content"))
                    ):
                        errors.append(f"payload.messages[{index}] has invalid role/content")
        elif field not in payload:
            errors.append(f"payload.{field} must be a non-empty string")

    for field in set(payload) - {"messages"}:
        if not _non_empty_string(payload[field]):
            errors.append(f"payload.{field} must be a non-empty string")

    if "messages" in payload and "messages" not in required:
        messages = payload["messages"]
        if not isinstance(messages, list) or not messages:
            errors.append("payload.messages must be a non-empty array")
        else:
            for index, message in enumerate(messages):
                if not isinstance(message, dict) or set(message) != {"role", "content"}:
                    errors.append(
                        f"payload.messages[{index}] must contain role and content only"
                    )
                elif (
                    not isinstance(message.get("role"), str)
                    or message["role"] not in {"system", "user", "assistant"}
                    or not _non_empty_string(message.get("content"))
                ):
                    errors.append(f"payload.messages[{index}] has invalid role/content")

    if stage == "DPO" and format_name != "preference_pair":
        errors.append("DPO examples must use preference_pair format")
    if stage != "DPO" and format_name == "preference_pair":
        errors.append("preference_pair format is reserved for DPO")
    if stage == "DPO" and format_name == "preference_pair":
        chosen = payload.get("chosen")
        rejected = payload.get("rejected")
        if (
            isinstance(chosen, str)
            and isinstance(rejected, str)
            and " ".join(chosen.split()) == " ".join(rejected.split())
        ):
            errors.append("DPO chosen and rejected responses must differ")
    if path_name == "native_corpus" and format_name != "native_text":
        errors.append("native_corpus path must use native_text format")
    if path_name == "critique_correction" and format_name not in {
        "positive_negative",
        "preference_pair",
        "instruction_response",
    }:
        errors.append("critique_correction path needs a critique or preference format")
    return errors


def validate_training_example(example: Any, line_number: int | None = None) -> list[str]:
    prefix = f"line {line_number}: " if line_number is not None else ""
    if not isinstance(example, dict):
        return [f"{prefix}example must be an object"]
    errors = []
    unknown = set(example) - TOP_LEVEL_FIELDS
    if unknown:
        errors.append(f"{prefix}unknown top-level fields {sorted(unknown)}")
    required = {
        "schema_version",
        "example_id",
        "path",
        "training_stage",
        "task",
        "format",
        "payload",
        "source_asset_ids",
        "source_refs",
        "source_group_ids",
        "data_split",
        "provenance",
        "quality_control",
    }
    missing = required - set(example)
    if missing:
        errors.append(f"{prefix}missing required fields {sorted(missing)}")
    if example.get("schema_version") != "1.0":
        errors.append(f"{prefix}schema_version must be '1.0'")
    for field in ("example_id",):
        if not _non_empty_string(example.get(field)):
            errors.append(f"{prefix}{field} must be a non-empty string")
    path_name = example.get("path")
    if not isinstance(path_name, str) or path_name not in PATHS:
        errors.append(f"{prefix}path must be one of {sorted(PATHS)}")
    training_stage = example.get("training_stage")
    if not isinstance(training_stage, str) or training_stage not in STAGES:
        errors.append(f"{prefix}training_stage must be one of {sorted(STAGES)}")
    format_name = example.get("format")
    if not isinstance(format_name, str) or format_name not in FORMATS:
        errors.append(f"{prefix}format must be one of {sorted(FORMATS)}")
    if training_stage == "CPT":
        if path_name not in {"native_corpus", "knowledge_reconstruction"}:
            errors.append(
                f"{prefix}CPT examples must use native_corpus or knowledge_reconstruction path"
            )
        if format_name not in {"native_text", "knowledge_article", "research_report"}:
            errors.append(f"{prefix}CPT examples must use a text, article, or report format")
    if example.get("data_split") != "train":
        errors.append(f"{prefix}training examples must use data_split 'train'")
    if not _unique_strings(example.get("source_asset_ids")):
        errors.append(f"{prefix}source_asset_ids must be a unique string array")
    if not _unique_strings(example.get("source_group_ids"), minimum=1):
        errors.append(f"{prefix}source_group_ids must be a non-empty unique string array")
    source_refs = example.get("source_refs")
    if not isinstance(source_refs, list):
        errors.append(f"{prefix}source_refs must be an array")
    else:
        seen_source_refs = []
        for index, source_ref in enumerate(source_refs):
            errors.extend(_validate_source_ref(source_ref, f"source_refs[{index}]"))
            if source_ref in seen_source_refs:
                errors.append(f"{prefix}source_refs[{index}] duplicates an earlier reference")
            else:
                seen_source_refs.append(source_ref)
    if path_name == "native_corpus" and not source_refs:
        errors.append(f"{prefix}native corpus examples require source_refs")
    if path_name != "native_corpus" and not example.get("source_asset_ids") and not source_refs:
        errors.append(
            f"{prefix}derived examples require source_asset_ids or source_refs for lineage"
        )

    task = example.get("task")
    if not isinstance(task, dict):
        errors.append(f"{prefix}task must be an object")
    else:
        if set(task) - {"category", "name", "input_mode", "instruction_id"}:
            errors.append(f"{prefix}task has unknown fields")
        for field in ("category", "name"):
            if not _non_empty_string(task.get(field)):
                errors.append(f"{prefix}task.{field} must be a non-empty string")
        input_mode = task.get("input_mode")
        if not isinstance(input_mode, str) or input_mode not in INPUT_MODES:
            errors.append(f"{prefix}task.input_mode must be one of {sorted(INPUT_MODES)}")
        if training_stage == "CPT" and input_mode != "not_applicable":
            errors.append(f"{prefix}CPT task input_mode must be 'not_applicable'")
        if training_stage == "DPO" and input_mode != "preference":
            errors.append(f"{prefix}DPO task input_mode must be 'preference'")
        if "instruction_id" in task and not _non_empty_string(task["instruction_id"]):
            errors.append(f"{prefix}task.instruction_id must be a non-empty string")

    errors.extend(
        f"{prefix}{error}"
        for error in _validate_payload(
            example.get("payload"),
            example.get("format"),
            example.get("training_stage"),
            example.get("path"),
        )
    )

    difficulty = example.get("difficulty")
    if "difficulty" in example:
        if not isinstance(difficulty, dict) or set(difficulty) != {"level", "basis"}:
            errors.append(f"{prefix}difficulty must contain level and basis only")
        else:
            if not isinstance(difficulty.get("level"), str) or difficulty["level"] not in DIFFICULTIES:
                errors.append(f"{prefix}difficulty.level must be one of {sorted(DIFFICULTIES)}")
            basis = difficulty.get("basis")
            allowed_basis_fields = {
                "rationale",
                "context_span",
                "relation_distance",
                "reasoning_hops",
                "ambiguity",
                "output_openness",
            }
            if not isinstance(basis, dict):
                errors.append(f"{prefix}difficulty.basis requires a rationale")
            else:
                if set(basis) - allowed_basis_fields:
                    errors.append(f"{prefix}difficulty.basis has unknown fields")
                if not _non_empty_string(basis.get("rationale")):
                    errors.append(f"{prefix}difficulty.basis requires a rationale")
                for field in ("context_span", "relation_distance"):
                    if field in basis and (
                        not _finite_number(basis[field])
                        or basis[field] < 0
                    ):
                        errors.append(
                            f"{prefix}difficulty.basis.{field} must be a non-negative number"
                        )
                if "reasoning_hops" in basis and not _integer(basis["reasoning_hops"]):
                    errors.append(
                        f"{prefix}difficulty.basis.reasoning_hops must be a non-negative integer"
                    )
                for field in ("ambiguity", "output_openness"):
                    if field in basis and (
                        not _finite_number(basis[field])
                        or not 0 <= basis[field] <= 1
                    ):
                        errors.append(
                            f"{prefix}difficulty.basis.{field} must be between 0 and 1"
                        )

    for field in ("capability_tags", "parent_example_ids"):
        if field in example and not _unique_strings(example[field]):
            errors.append(f"{prefix}{field} must be a unique string array")

    provenance = example.get("provenance")
    if not isinstance(provenance, dict):
        errors.append(f"{prefix}provenance must be an object")
    else:
        unknown = set(provenance) - {
            "generator_version",
            "run_id",
            "prompt_id",
            "prompt_version",
            "contributors",
        }
        if unknown:
            errors.append(f"{prefix}provenance has unknown fields {sorted(unknown)}")
        if not _non_empty_string(provenance.get("generator_version")):
            errors.append(f"{prefix}provenance.generator_version must be non-empty")
        for field in ("run_id", "prompt_id", "prompt_version"):
            if field in provenance and not _non_empty_string(provenance[field]):
                errors.append(f"{prefix}provenance.{field} must be non-empty")
        contributors = provenance.get("contributors")
        if not isinstance(contributors, list) or not contributors:
            errors.append(f"{prefix}provenance.contributors must be non-empty")
        else:
            for index, contributor in enumerate(contributors):
                if not isinstance(contributor, dict):
                    errors.append(f"{prefix}provenance.contributors[{index}] must be an object")
                    continue
                unknown = set(contributor) - {"role", "producer_type", "producer", "model_id"}
                if unknown:
                    errors.append(f"{prefix}contributor {index} has unknown fields {sorted(unknown)}")
                if not isinstance(contributor.get("role"), str) or contributor["role"] not in CONTRIBUTOR_ROLES:
                    errors.append(f"{prefix}contributor {index} has invalid role")
                producer_type = contributor.get("producer_type")
                if not isinstance(producer_type, str) or producer_type not in PRODUCER_TYPES:
                    errors.append(f"{prefix}contributor {index} has invalid producer_type")
                if not _non_empty_string(contributor.get("producer")):
                    errors.append(f"{prefix}contributor {index} producer must be non-empty")
                if contributor.get("producer_type") == "model" and not _non_empty_string(
                    contributor.get("model_id")
                ):
                    errors.append(f"{prefix}model contributor {index} needs model_id")
                if "model_id" in contributor and not _non_empty_string(contributor["model_id"]):
                    errors.append(f"{prefix}contributor {index} model_id must be non-empty")

    quality_control = example.get("quality_control")
    if not isinstance(quality_control, dict):
        errors.append(f"{prefix}quality_control must be an object")
    else:
        unknown = set(quality_control) - {"status", "checks", "decision_reasons"}
        if unknown:
            errors.append(f"{prefix}quality_control has unknown fields {sorted(unknown)}")
        qc_status = quality_control.get("status")
        if not isinstance(qc_status, str) or qc_status not in QC_STATUSES:
            errors.append(f"{prefix}quality_control.status is invalid")
        checks = quality_control.get("checks")
        if not isinstance(checks, list):
            errors.append(f"{prefix}quality_control.checks must be an array")
        else:
            for index, check in enumerate(checks):
                    if not isinstance(check, dict):
                        errors.append(f"{prefix}quality check {index} must be an object")
                    elif set(check) - {"name", "status", "reviewer", "note"}:
                        errors.append(f"{prefix}quality check {index} has unknown fields")
                    elif not _non_empty_string(check.get("name")):
                        errors.append(f"{prefix}quality check {index} needs a name")
                    elif not isinstance(check.get("status"), str) or check["status"] not in QC_CHECK_STATUSES:
                        errors.append(f"{prefix}quality check {index} has invalid status")
                    else:
                        if "reviewer" in check and not _non_empty_string(check["reviewer"]):
                            errors.append(f"{prefix}quality check {index} reviewer must be non-empty")
                        if "note" in check and not isinstance(check["note"], str):
                            errors.append(f"{prefix}quality check {index} note must be a string")
            if qc_status == "accepted":
                check_statuses = [
                    check.get("status") for check in checks if isinstance(check, dict)
                ]
                if not checks:
                    errors.append(f"{prefix}accepted examples require at least one quality check")
                elif len(check_statuses) != len(checks) or any(
                    status != "pass" for status in check_statuses
                ):
                    errors.append(f"{prefix}accepted examples require all quality checks to pass")
        if not _unique_strings(quality_control.get("decision_reasons"), minimum=1):
            errors.append(
                f"{prefix}quality_control.decision_reasons must be a non-empty string array"
            )
    return errors


def validate_training_examples(
    examples: list[Any],
    available_asset_ids: set[str] | None = None,
    allowed_source_groups: set[str] | None = None,
) -> list[str]:
    errors = []
    ids: dict[str, int] = {}
    example_groups: dict[str, set[str]] = {}
    for line_number, example in enumerate(examples, start=1):
        errors.extend(validate_training_example(example, line_number))
        if isinstance(example, dict) and _non_empty_string(example.get("example_id")):
            example_id = example["example_id"]
            if example_id in ids:
                errors.append(
                    f"line {line_number}: example_id '{example_id}' duplicates line {ids[example_id]}"
                )
            else:
                ids[example_id] = line_number
            group_ids = example.get("source_group_ids", [])
            if _unique_strings(group_ids):
                example_groups[example_id] = set(group_ids)
            for group_id in group_ids if isinstance(group_ids, list) else []:
                if (
                    allowed_source_groups is not None
                    and _non_empty_string(group_id)
                    and group_id not in allowed_source_groups
                ):
                    errors.append(
                        f"line {line_number}: source group '{group_id}' is not allowed"
                    )

    for line_number, example in enumerate(examples, start=1):
        if not isinstance(example, dict):
            continue
        if available_asset_ids is not None:
            source_asset_ids = example.get("source_asset_ids", [])
            if isinstance(source_asset_ids, list):
                for asset_id in source_asset_ids:
                    if _non_empty_string(asset_id) and asset_id not in available_asset_ids:
                        errors.append(
                            f"line {line_number}: source asset '{asset_id}' is unavailable"
                        )
        parent_ids = example.get("parent_example_ids", [])
        if not isinstance(parent_ids, list):
            errors.append(f"line {line_number}: parent_example_ids must be an array")
            continue
        for parent_id in parent_ids:
            if not isinstance(parent_id, str):
                errors.append(f"line {line_number}: parent_example_ids must be an array")
            elif not _non_empty_string(parent_id):
                errors.append(f"line {line_number}: parent_example_ids must contain non-empty strings")
            elif parent_id not in ids:
                errors.append(f"line {line_number}: parent example '{parent_id}' is missing")
            elif parent_id == example.get("example_id"):
                errors.append(f"line {line_number}: example cannot be its own parent")
            elif example.get("example_id") in example_groups and parent_id in example_groups:
                if example_groups[example["example_id"]].isdisjoint(example_groups[parent_id]):
                    errors.append(
                        f"line {line_number}: parent and derived example have no shared source group"
                    )
    return errors


def validate_source_files(
    examples: list[Any], source_paths: dict[str, Path]
) -> list[str]:
    return validate_source_locations(examples, source_paths)


def write_accepted_examples(examples: list[Any], destination: Path) -> int:
    validation_errors = validate_training_examples(examples)
    if validation_errors:
        raise ValueError("Cannot export invalid training examples: " + "; ".join(validation_errors))
    accepted = [
        example
        for example in examples
        if isinstance(example, dict)
        and isinstance(example.get("quality_control"), dict)
        and example["quality_control"].get("status") == "accepted"
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        for example in accepted:
            output.write(json.dumps(example, ensure_ascii=False) + "\n")
    return len(accepted)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a JSONL collection of LiteratureLLM training examples."
    )
    parser.add_argument("source_file", type=Path, help="Path to training examples JSONL")
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument(
        "--available-assets",
        type=Path,
        help="Optional JSON file containing {asset_ids: [...]} from the semantic asset store",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="DOCUMENT_ID=PATH",
        help="Source file used to verify hashes and offsets; repeat as needed",
    )
    parser.add_argument(
        "--export-accepted",
        type=Path,
        help="Write only accepted examples to a JSONL file after validation",
    )
    parser.add_argument(
        "--quality-report",
        type=Path,
        help="Write a deterministic quality-review inventory as JSON",
    )
    args = parser.parse_args(argv)
    try:
        source_bytes = args.source_file.read_bytes()
        source_text = source_bytes.decode("utf-8")
        examples = []
        for line_number, line in enumerate(io.StringIO(source_text, newline=None), start=1):
            if not line.strip():
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as error:
                print(f"line {line_number}: invalid JSON ({error.msg})", file=sys.stderr)
                return 1
        split_manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        split_errors, groups_by_split = validate_split_manifest(split_manifest)
        if split_errors:
            raise ValueError("; ".join(split_errors))
        review_error = reviewed_manifest_error(split_manifest)
        if review_error:
            raise ValueError(review_error)
        allowed_source_groups = groups_by_split["train"]
        available_asset_ids = None
        if args.available_assets:
            manifest = json.loads(args.available_assets.read_text(encoding="utf-8"))
            asset_ids = manifest["asset_ids"]
            if not _unique_strings(asset_ids):
                raise ValueError("asset_ids must be a non-empty unique string array")
            available_asset_ids = set(asset_ids)
        source_paths = {}
        for value in args.source:
            if "=" not in value:
                raise ValueError("--source must use DOCUMENT_ID=PATH syntax")
            document_id, path = value.split("=", 1)
            if not document_id or not path or document_id in source_paths:
                raise ValueError(f"invalid or duplicate --source mapping '{value}'")
            source_paths[document_id] = Path(path)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        print(f"Could not read training data: {error}", file=sys.stderr)
        return 2

    errors = validate_training_examples(
        examples,
        available_asset_ids=available_asset_ids,
        allowed_source_groups=allowed_source_groups,
    )
    if source_paths:
        errors.extend(validate_source_files(examples, source_paths))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    output_paths = [
        path for path in (args.export_accepted, args.quality_report) if path is not None
    ]
    if output_paths:
        protected_paths = [args.source_file, *source_paths.values()]
        protected_paths.append(args.split_manifest)
        if args.available_assets:
            protected_paths.append(args.available_assets)
        resolved_outputs = [path.resolve() for path in output_paths]
        if len(set(resolved_outputs)) != len(resolved_outputs):
            print("--export-accepted and --quality-report must use different paths", file=sys.stderr)
            return 2
        if any(path in {source.resolve() for source in protected_paths} for path in resolved_outputs):
            print(
                "output paths must differ from every input and source file",
                file=sys.stderr,
            )
            return 2

        try:
            if args.quality_report:
                from .quality_review import write_quality_report

                dataset_sha256 = hashlib.sha256(source_bytes).hexdigest()
                write_quality_report(examples, dataset_sha256, args.quality_report)
            if args.export_accepted:
                count = write_accepted_examples(examples, args.export_accepted)
        except (OSError, ValueError) as error:
            print(f"Could not write training-data output: {error}", file=sys.stderr)
            return 2

    if args.export_accepted:
        print(f"Validated {len(examples)} examples and exported {count} accepted records")
    elif args.quality_report:
        print(f"Validated {len(examples)} examples and wrote a quality-review report")
    else:
        print(f"Validated {len(examples)} training examples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
