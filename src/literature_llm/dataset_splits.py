from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any

SOURCE_HASH = re.compile(r"^[a-f0-9]{64}$")
MANIFEST_SPLITS = ("train", "development", "sealed_test")


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _string_list(value: Any, minimum: int = 1) -> bool:
    return (
        isinstance(value, list)
        and len(value) >= minimum
        and all(_non_empty_string(item) for item in value)
        and len(value) == len(set(value))
    )


def reviewed_manifest_error(manifest: Any) -> str | None:
    """Require review only for manifests produced by the current split workflow."""
    if not isinstance(manifest, dict) or "split_config" not in manifest:
        return None
    if manifest.get("review_status") != "reviewed":
        return "split manifest is still a draft; review the group inventory and freeze it before use"
    return None


def validate_split_manifest(manifest: Any) -> tuple[list[str], dict[str, set[str]]]:
    if not isinstance(manifest, dict):
        return ["split manifest must be an object"], {}

    errors = []
    allowed_fields = {
        "schema_version",
        "manifest_id",
        "dataset_id",
        "source_corpus_sha256",
        "assignments",
        "train_segment_ids",
        "sealed_test_artifact",
        "created_at",
        "split_method",
        "split_config",
        "excluded_groups",
        "segments_sha256",
        "review_status",
        "reviewed_at",
        "input_fingerprint",
        "document_count",
        "work_count",
        "source_group_strategy",
    }
    unknown = set(manifest) - allowed_fields
    if unknown:
        errors.append(f"split manifest has unknown fields {sorted(unknown)}")
    for field in ("manifest_id", "dataset_id"):
        if not _non_empty_string(manifest.get(field)):
            errors.append(f"split manifest.{field} must be a non-empty string")
    if "input_fingerprint" in manifest and (
        not isinstance(manifest["input_fingerprint"], str)
        or not SOURCE_HASH.fullmatch(manifest["input_fingerprint"])
    ):
        errors.append("split manifest.input_fingerprint must be lowercase SHA-256 hex")
    for field in ("document_count", "work_count"):
        if field in manifest and (
            not isinstance(manifest[field], int)
            or isinstance(manifest[field], bool)
            or manifest[field] < 1
        ):
            errors.append(f"split manifest.{field} must be a positive integer")
    if "source_group_strategy" in manifest and not _non_empty_string(
        manifest["source_group_strategy"]
    ):
        errors.append("split manifest.source_group_strategy must be a non-empty string")
    if manifest.get("schema_version") != "1.0":
        errors.append("split manifest.schema_version must be '1.0'")
    corpus_hash = manifest.get("source_corpus_sha256")
    if not isinstance(corpus_hash, str) or not SOURCE_HASH.fullmatch(corpus_hash):
        errors.append("split manifest.source_corpus_sha256 must be lowercase SHA-256 hex")
    segments_hash = manifest.get("segments_sha256")
    if segments_hash is not None and (
        not isinstance(segments_hash, str) or not SOURCE_HASH.fullmatch(segments_hash)
    ):
        errors.append("split manifest.segments_sha256 must be lowercase SHA-256 hex")
    if not _non_empty_string(manifest.get("split_method")):
        errors.append("split manifest.split_method must be a non-empty string")
    review_status = manifest.get("review_status")
    if review_status is not None and (
        not isinstance(review_status, str)
        or review_status not in {"draft", "reviewed"}
    ):
        errors.append("split manifest.review_status must be 'draft' or 'reviewed'")
    if "split_config" in manifest and review_status is None:
        errors.append("split manifest with split_config must record review_status")
    if "split_config" in manifest and segments_hash is None:
        errors.append("split manifest with split_config must record segments_sha256")
    reviewed_at = manifest.get("reviewed_at")
    if review_status == "reviewed":
        try:
            parsed_review_time = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
            if parsed_review_time.tzinfo is None:
                raise ValueError("timezone is required")
        except (AttributeError, TypeError, ValueError):
            errors.append("reviewed split manifest must include reviewed_at with a timezone")
    elif reviewed_at is not None:
        errors.append("split manifest.reviewed_at is only valid when review_status is 'reviewed'")
    split_config = manifest.get("split_config")
    if split_config is not None:
        if not isinstance(split_config, dict):
            errors.append("split manifest.split_config must be an object")
        else:
            allowed_config_fields = {
                "mode",
                "grouping_level",
                "block_size_characters",
                "embargo_groups",
                "seed",
                "train_fraction",
                "development_fraction",
                "sealed_test_fraction",
            }
            if set(split_config) - allowed_config_fields:
                errors.append("split manifest.split_config has unknown fields")
            mode = split_config.get("mode")
            if not isinstance(mode, str) or mode not in {
                "work_holdout",
                "balanced_groups",
                "contiguous_sections",
                "contiguous_blocks",
            }:
                errors.append("split manifest.split_config.mode is unsupported")
            for field, minimum in (("grouping_level", 1), ("embargo_groups", 0)):
                value = split_config.get(field)
                if (
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value < minimum
                ):
                    errors.append(f"split manifest.split_config.{field} must be an integer >= {minimum}")
            if mode == "contiguous_blocks":
                value = split_config.get("block_size_characters")
                if (
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value < 1
                ):
                    errors.append(
                        "split manifest.split_config.block_size_characters must be a positive integer"
                    )
            elif "block_size_characters" in split_config:
                errors.append(
                    "split manifest.split_config.block_size_characters is only valid for contiguous_blocks"
                )
            if isinstance(mode, str) and mode in {"balanced_groups", "work_holdout"}:
                value = split_config.get("seed")
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    errors.append("split manifest.split_config.seed must be a non-negative integer")
            elif "seed" in split_config:
                errors.append("split manifest.split_config.seed is only valid for balanced_groups")
            fractions = [
                split_config.get(field)
                for field in (
                    "train_fraction",
                    "development_fraction",
                    "sealed_test_fraction",
                )
            ]
            if any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0
                for value in fractions
            ):
                errors.append("split manifest.split_config fractions must be positive numbers")
            elif abs(sum(fractions) - 1.0) > 1e-9:
                errors.append("split manifest.split_config fractions must sum to 1.0")
    excluded_groups = manifest.get("excluded_groups", [])
    if not isinstance(excluded_groups, list):
        errors.append("split manifest.excluded_groups must be an array")
        excluded_groups = []
    excluded_ids = []
    for index, item in enumerate(excluded_groups):
        if (
            not isinstance(item, dict)
            or set(item) != {"source_group_id", "reason"}
            or not _non_empty_string(item.get("source_group_id"))
            or not _non_empty_string(item.get("reason"))
        ):
            errors.append(
                f"split manifest.excluded_groups[{index}] must include a source_group_id and reason"
            )
            continue
        excluded_ids.append(item["source_group_id"])
    if len(excluded_ids) != len(set(excluded_ids)):
        errors.append("split manifest.excluded_groups must have unique source_group_id values")
    if "created_at" in manifest:
        try:
            created_at = manifest["created_at"]
            parsed_time = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            if parsed_time.tzinfo is None:
                raise ValueError("timezone is required")
        except (AttributeError, TypeError, ValueError):
            errors.append("split manifest.created_at must be an ISO 8601 date-time with timezone")

    train_segment_ids = manifest.get("train_segment_ids")
    if not _string_list(train_segment_ids):
        errors.append("split manifest.train_segment_ids must be a non-empty unique string array")

    assignments = manifest.get("assignments")
    groups_by_split: dict[str, set[str]] = {}
    if not isinstance(assignments, dict) or set(assignments) != set(MANIFEST_SPLITS):
        errors.append("split manifest.assignments must define train, development and sealed_test")
    else:
        for split in MANIFEST_SPLITS:
            group_ids = assignments[split]
            if not _string_list(group_ids):
                errors.append(
                    f"split manifest.assignments.{split} must be a non-empty unique string array"
                )
                continue
            groups_by_split[split] = set(group_ids)
        assigned: dict[str, str] = {}
        for split, group_ids in groups_by_split.items():
            for group_id in group_ids:
                if group_id in assigned:
                    errors.append(
                        f"source group '{group_id}' is assigned to both {assigned[group_id]} and {split}"
                    )
                else:
                    assigned[group_id] = split
        for group_id in excluded_ids:
            if group_id in assigned:
                errors.append(
                    f"source group '{group_id}' cannot be both excluded and assigned to {assigned[group_id]}"
                )

    artifact = manifest.get("sealed_test_artifact")
    if artifact is not None:
        if not isinstance(artifact, dict):
            errors.append("split manifest.sealed_test_artifact must be an object")
            return errors, groups_by_split
        if set(artifact) - {"sha256", "record_count", "access_level", "external_reference"}:
            errors.append("split manifest.sealed_test_artifact has unknown fields")
        digest = artifact.get("sha256")
        if not isinstance(digest, str) or not SOURCE_HASH.fullmatch(digest):
            errors.append("sealed_test_artifact.sha256 must be lowercase SHA-256 hex")
        if not isinstance(artifact.get("record_count"), int) or isinstance(
            artifact.get("record_count"), bool
        ) or artifact["record_count"] < 1:
            errors.append("sealed_test_artifact.record_count must be a positive integer")
        if artifact.get("access_level") != "restricted":
            errors.append("sealed_test_artifact.access_level must be 'restricted'")
        if "external_reference" in artifact and not _non_empty_string(artifact["external_reference"]):
            errors.append("sealed_test_artifact.external_reference must be a non-empty string")
    return errors, groups_by_split
