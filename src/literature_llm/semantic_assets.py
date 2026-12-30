from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
EVIDENCE_TYPES = {"explicit", "inferred", "interpretive", "synthetic"}
GRANULARITIES = {f"L{level}" for level in range(1, 9)}
UNDERSTANDING_DEPTHS = {f"D{depth}" for depth in range(1, 7)}
REVIEW_STATUSES = {"draft", "pending", "accepted", "rejected"}
PROVENANCE_KINDS = {"human", "model", "rule", "pipeline", "imported"}
TOP_LEVEL_FIELDS = {
    "schema_version",
    "asset_id",
    "asset_type",
    "evidence_type",
    "source_refs",
    "granularity",
    "understanding_depth",
    "domain_tags",
    "related_assets",
    "confidence",
    "review_status",
    "provenance",
    "payload",
}
SOURCE_REF_FIELDS = {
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
PROVENANCE_FIELDS = {"kind", "producer", "model_id", "prompt_id", "method"}
SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _string_list(value: Any, allowed: set[str] | None = None) -> bool:
    return (
        isinstance(value, list)
        and all(_non_empty_string(item) for item in value)
        and len(value) == len(set(value))
        and (allowed is None or all(item in allowed for item in value))
    )


def _validate_source_ref(source_ref: Any, path: str) -> list[str]:
    errors = []
    if not isinstance(source_ref, dict):
        return [f"{path} must be an object"]

    unknown = set(source_ref) - SOURCE_REF_FIELDS
    if unknown:
        errors.append(f"{path} has unknown fields {sorted(unknown)}")
    for field in ("corpus_id", "document_id", "encoding"):
        if not _non_empty_string(source_ref.get(field)):
            errors.append(f"{path}.{field} must be a non-empty string")
    if not isinstance(source_ref.get("source_sha256"), str) or not SHA256_PATTERN.fullmatch(
        source_ref.get("source_sha256", "")
    ):
        errors.append(f"{path}.source_sha256 must be a lowercase SHA-256 hex digest")
    for field in ("start_offset", "end_offset"):
        value = source_ref.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            errors.append(f"{path}.{field} must be a non-negative integer")
    start = source_ref.get("start_offset")
    end = source_ref.get("end_offset")
    if isinstance(start, int) and isinstance(end, int) and end <= start:
        errors.append(f"{path}.end_offset must be greater than start_offset")
    if source_ref.get("offset_unit") != "unicode_code_point":
        errors.append(f"{path}.offset_unit must be 'unicode_code_point'")

    for field in ("line_start", "line_end"):
        if field in source_ref:
            value = source_ref[field]
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                errors.append(f"{path}.{field} must be a positive integer")
    line_start = source_ref.get("line_start")
    line_end = source_ref.get("line_end")
    if (line_start is None) != (line_end is None):
        errors.append(f"{path}.line_start and line_end must be provided together")
    elif (
        isinstance(line_start, int)
        and not isinstance(line_start, bool)
        and isinstance(line_end, int)
        and not isinstance(line_end, bool)
        and line_end < line_start
    ):
        errors.append(f"{path}.line_end must be greater than or equal to line_start")
    return errors


def validate_asset(asset: Any, line_number: int | None = None) -> list[str]:
    prefix = f"line {line_number}: " if line_number is not None else ""
    if not isinstance(asset, dict):
        return [f"{prefix}asset must be an object"]

    errors = []
    unknown = set(asset) - TOP_LEVEL_FIELDS
    if unknown:
        errors.append(f"{prefix}unknown top-level fields {sorted(unknown)}")
    required = {
        "schema_version",
        "asset_id",
        "asset_type",
        "evidence_type",
        "source_refs",
        "provenance",
        "payload",
    }
    missing = required - set(asset)
    if missing:
        errors.append(f"{prefix}missing required fields {sorted(missing)}")

    if asset.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"{prefix}schema_version must be '{SCHEMA_VERSION}'")
    for field in ("asset_id", "asset_type"):
        if not _non_empty_string(asset.get(field)):
            errors.append(f"{prefix}{field} must be a non-empty string")

    evidence_type = asset.get("evidence_type")
    if not isinstance(evidence_type, str) or evidence_type not in EVIDENCE_TYPES:
        errors.append(f"{prefix}evidence_type must be one of {sorted(EVIDENCE_TYPES)}")

    source_refs = asset.get("source_refs")
    if not isinstance(source_refs, list):
        errors.append(f"{prefix}source_refs must be an array")
    else:
        if evidence_type in {"explicit", "inferred", "interpretive"} and not source_refs:
            errors.append(f"{prefix}{evidence_type} assets require at least one source_ref")
        for index, source_ref in enumerate(source_refs):
            errors.extend(_validate_source_ref(source_ref, f"source_refs[{index}]"))

    for field, allowed in (
        ("granularity", GRANULARITIES),
        ("understanding_depth", UNDERSTANDING_DEPTHS),
        ("domain_tags", None),
    ):
        if field in asset and not _string_list(asset[field], allowed):
            errors.append(f"{prefix}{field} must be a unique array of valid strings")

    if "related_assets" in asset:
        relations = asset["related_assets"]
        if not isinstance(relations, list):
            errors.append(f"{prefix}related_assets must be an array")
        else:
            seen_relations = set()
            for index, relation in enumerate(relations):
                relation_path = f"related_assets[{index}]"
                if not isinstance(relation, dict):
                    errors.append(f"{prefix}{relation_path} must be an object")
                    continue
                if set(relation) != {"target_id", "relation_type"}:
                    errors.append(f"{prefix}{relation_path} must contain target_id and relation_type only")
                    continue
                if not _non_empty_string(relation["target_id"]):
                    errors.append(f"{prefix}{relation_path}.target_id must be a non-empty string")
                if not _non_empty_string(relation["relation_type"]):
                    errors.append(f"{prefix}{relation_path}.relation_type must be a non-empty string")
                target_id = relation["target_id"]
                relation_type = relation["relation_type"]
                if _non_empty_string(target_id) and _non_empty_string(relation_type):
                    pair = (target_id, relation_type)
                    if pair in seen_relations:
                        errors.append(f"{prefix}{relation_path} duplicates a relationship")
                    seen_relations.add(pair)

    confidence = asset.get("confidence")
    if "confidence" in asset and confidence is not None:
        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 1
        ):
            errors.append(f"{prefix}confidence must be null or a number from 0 to 1")
    if "review_status" in asset and (
        not isinstance(asset["review_status"], str)
        or asset["review_status"] not in REVIEW_STATUSES
    ):
        errors.append(f"{prefix}review_status must be one of {sorted(REVIEW_STATUSES)}")

    provenance = asset.get("provenance")
    if not isinstance(provenance, dict):
        errors.append(f"{prefix}provenance must be an object")
    else:
        unknown_provenance = set(provenance) - PROVENANCE_FIELDS
        if unknown_provenance:
            errors.append(f"{prefix}provenance has unknown fields {sorted(unknown_provenance)}")
        if (
            not isinstance(provenance.get("kind"), str)
            or provenance["kind"] not in PROVENANCE_KINDS
        ):
            errors.append(f"{prefix}provenance.kind must be one of {sorted(PROVENANCE_KINDS)}")
        if not _non_empty_string(provenance.get("producer")):
            errors.append(f"{prefix}provenance.producer must be a non-empty string")
        if provenance.get("kind") == "model" and not _non_empty_string(
            provenance.get("model_id")
        ):
            errors.append(f"{prefix}model provenance requires a non-empty model_id")
        for field in ("model_id", "prompt_id", "method"):
            if field in provenance and not _non_empty_string(provenance[field]):
                errors.append(f"{prefix}provenance.{field} must be a non-empty string")

    if not isinstance(asset.get("payload"), dict):
        errors.append(f"{prefix}payload must be an object")
    return errors


def validate_assets(
    assets: list[Any], require_closed_references: bool = False
) -> list[str]:
    errors = []
    ids: dict[str, int] = {}
    for line_number, asset in enumerate(assets, start=1):
        errors.extend(validate_asset(asset, line_number))
        if isinstance(asset, dict) and _non_empty_string(asset.get("asset_id")):
            asset_id = asset["asset_id"]
            if asset_id in ids:
                errors.append(
                    f"line {line_number}: asset_id '{asset_id}' duplicates line {ids[asset_id]}"
                )
            else:
                ids[asset_id] = line_number

    if require_closed_references:
        for line_number, asset in enumerate(assets, start=1):
            if not isinstance(asset, dict) or not isinstance(asset.get("related_assets"), list):
                continue
            for relation in asset["related_assets"]:
                if (
                    isinstance(relation, dict)
                    and _non_empty_string(relation.get("target_id"))
                    and relation["target_id"] not in ids
                ):
                    errors.append(
                        f"line {line_number}: related asset '{relation['target_id']}' is missing"
                    )
    return errors


def validate_source_locations(
    assets: list[Any], source_paths: dict[str, Path]
) -> list[str]:
    decoded_sources = {}
    errors = []
    for document_id, path in source_paths.items():
        try:
            raw = path.read_bytes()
            decoded_sources[document_id] = (raw, hashlib.sha256(raw).hexdigest())
        except OSError as error:
            errors.append(f"could not read source for '{document_id}': {error}")

    for asset_index, asset in enumerate(assets, start=1):
        if not isinstance(asset, dict) or not isinstance(asset.get("source_refs"), list):
            continue
        for ref_index, source_ref in enumerate(asset["source_refs"]):
            if not isinstance(source_ref, dict):
                continue
            document_id = source_ref.get("document_id")
            if not isinstance(document_id, str) or not document_id:
                errors.append(
                    f"line {asset_index}: source_refs[{ref_index}] has an invalid document_id"
                )
                continue
            if document_id not in source_paths:
                errors.append(
                    f"line {asset_index}: source_refs[{ref_index}] references "
                    f"document '{document_id}' without a supplied source file"
                )
                continue
            if document_id not in decoded_sources:
                continue

            raw, source_hash = decoded_sources[document_id]
            if source_ref.get("source_sha256") != source_hash:
                errors.append(
                    f"line {asset_index}: source_refs[{ref_index}] SHA-256 does not match "
                    f"document '{document_id}'"
                )
                continue

            try:
                text = raw.decode(source_ref["encoding"], errors="strict")
            except (LookupError, UnicodeError, KeyError, TypeError) as error:
                errors.append(
                    f"line {asset_index}: source_refs[{ref_index}] cannot decode "
                    f"document '{document_id}': {error}"
                )
                continue

            start = source_ref.get("start_offset")
            end = source_ref.get("end_offset")
            if (
                isinstance(start, int)
                and not isinstance(start, bool)
                and isinstance(end, int)
                and not isinstance(end, bool)
                and not 0 <= start < end <= len(text)
            ):
                errors.append(
                    f"line {asset_index}: source_refs[{ref_index}] offsets exceed "
                    f"document '{document_id}'"
                )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a JSONL file of LiteratureLLM semantic assets."
    )
    parser.add_argument(
        "source_file", type=Path, help="Path to a semantic-assets JSONL file"
    )
    parser.add_argument(
        "--closed-references",
        action="store_true",
        help="Require every related asset ID to appear in this JSONL file",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="DOCUMENT_ID=PATH",
        help="Source file used to verify hashes and decoded offset bounds; repeat as needed",
    )
    args = parser.parse_args(argv)

    try:
        assets = []
        with args.source_file.open(encoding="utf-8") as source_file:
            for line_number, line in enumerate(source_file, start=1):
                if not line.strip():
                    continue
                try:
                    assets.append(json.loads(line))
                except json.JSONDecodeError as error:
                    print(
                        f"line {line_number}: invalid JSON ({error.msg})",
                        file=sys.stderr,
                    )
                    return 1
    except OSError as error:
        print(f"Could not read assets: {error}", file=sys.stderr)
        return 2

    source_paths = {}
    for value in args.source:
        if "=" not in value:
            print("--source must use DOCUMENT_ID=PATH syntax", file=sys.stderr)
            return 2
        document_id, path = value.split("=", 1)
        if not document_id or not path or document_id in source_paths:
            print(f"Invalid or duplicate --source mapping '{value}'", file=sys.stderr)
            return 2
        source_paths[document_id] = Path(path)

    errors = validate_assets(assets, require_closed_references=args.closed_references)
    if args.source:
        errors.extend(validate_source_locations(assets, source_paths))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1

    print(f"Validated {len(assets)} semantic assets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
