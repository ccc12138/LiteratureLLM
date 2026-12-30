from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from .corpus_input import DatasetSpec, read_document, resolve_dataset_input
from .dataset_splits import (
    MANIFEST_SPLITS,
    reviewed_manifest_error,
    validate_split_manifest,
)


class Tokenizer(Protocol):
    eos_token_id: int | None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]: ...


SUPPORTED_SFT_FORMATS = {"instruction_response", "multi_turn_dialogue"}
SMALL_GROUP_FRACTION_THRESHOLD = 0.001


def _stable_json_hash(value: Any) -> str:
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[Any]:
    records = []
    with path.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON ({error.msg})") from error
    return records


def _segment_groups(
    segments: list[Any], grouping_level: int
) -> dict[str, str]:
    if (
        not isinstance(grouping_level, int)
        or isinstance(grouping_level, bool)
        or grouping_level < 1
    ):
        raise ValueError("grouping_level must be a positive integer")

    by_id = {}
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict) or not isinstance(segment.get("segment_id"), str):
            raise ValueError(f"segment {index} must be an object with a segment_id")
        segment_id = segment["segment_id"]
        if segment_id in by_id:
            raise ValueError(f"duplicate segment_id '{segment_id}'")
        by_id[segment_id] = segment

    result = {}
    # Split only paragraph-bearing source groups. Container sections such as
    # volumes can contain many chapters and must not become independent groups.
    for segment_id, segment in by_id.items():
        if segment.get("segment_type") != "paragraph":
            continue
        if segment.get("training_eligible", True) is False:
            continue
        explicit_group = segment.get("source_group_id")
        if isinstance(explicit_group, str) and explicit_group.strip():
            result[segment_id] = explicit_group
            continue
        current = segment
        ancestors = []
        visited = set()
        while isinstance(current, dict):
            current_id = current.get("segment_id")
            if current_id in visited:
                raise ValueError(f"segment parent cycle includes '{current_id}'")
            visited.add(current_id)
            if current.get("segment_type") == "section":
                ancestors.append(current)
            parent_id = current.get("parent_id")
            if parent_id is None:
                break
            if parent_id not in by_id:
                raise ValueError(f"segment '{segment_id}' references missing parent '{parent_id}'")
            current = by_id[parent_id]

        matching = next(
            (ancestor for ancestor in ancestors if ancestor.get("level") == grouping_level),
            None,
        )
        if matching is None:
            lower_levels = [
                ancestor for ancestor in ancestors
                if isinstance(ancestor.get("level"), int)
                and ancestor["level"] < grouping_level
            ]
            matching = lower_levels[0] if lower_levels else None
        result[segment_id] = matching["segment_id"] if matching else segment_id
    return result


def _contiguous_block_groups(
    segments: list[Any], source_corpus_sha256: str, block_size_characters: int
) -> dict[str, str]:
    if (
        not isinstance(block_size_characters, int)
        or isinstance(block_size_characters, bool)
        or block_size_characters < 1
    ):
        raise ValueError("block_size_characters must be a positive integer")
    paragraphs = [
        segment
        for segment in segments
        if isinstance(segment, dict)
        and segment.get("segment_type") == "paragraph"
        and segment.get("training_eligible", True) is not False
    ]
    try:
        paragraphs.sort(
            key=lambda segment: (
                segment["source_ref"].get("document_order", 0),
                segment["source_ref"]["start_offset"],
            )
        )
    except (KeyError, TypeError) as error:
        raise ValueError("contiguous block splitting requires paragraph source offsets") from error

    result = {}
    block_start = None
    block_end = None
    block_size = 0
    block_segment_ids: list[str] = []

    def finish_block() -> None:
        if not block_segment_ids:
            return
        signature = f"{source_corpus_sha256}:{block_start}:{block_end}"
        group_id = "block-" + hashlib.sha256(signature.encode("utf-8")).hexdigest()[:24]
        for segment_id in block_segment_ids:
            result[segment_id] = group_id

    previous_document = None
    previous_end = -1
    for paragraph in paragraphs:
        source_ref = paragraph.get("source_ref")
        start = source_ref.get("start_offset") if isinstance(source_ref, dict) else None
        end = source_ref.get("end_offset") if isinstance(source_ref, dict) else None
        segment_id = paragraph.get("segment_id")
        document_id = source_ref.get("document_id") if isinstance(source_ref, dict) else None
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or start < 0
            or end <= start
            or (
                document_id == previous_document
                and start < previous_end
            )
            or not isinstance(segment_id, str)
        ):
            raise ValueError("contiguous block splitting requires ordered, non-overlapping paragraph offsets")
        text = paragraph.get("text")
        character_count = len(text) if isinstance(text, str) else end - start
        if block_segment_ids and (
            document_id != previous_document or block_size + character_count > block_size_characters
        ):
            finish_block()
            block_start = None
            block_end = None
            block_size = 0
            block_segment_ids = []
        if block_start is None:
            block_start = start
        block_end = end
        block_size += max(character_count, 1)
        block_segment_ids.append(segment_id)
        previous_document = document_id
        previous_end = end
    finish_block()
    return result


def _ordered_groups(
    segments: list[Any], segment_to_group: dict[str, str]
) -> list[str]:
    starts: dict[str, int] = {}
    for segment in segments:
        segment_id = segment.get("segment_id")
        if segment_id not in segment_to_group:
            continue
        source_ref = segment.get("source_ref")
        start = source_ref.get("start_offset") if isinstance(source_ref, dict) else None
        if not isinstance(start, int) or isinstance(start, bool) or start < 0:
            raise ValueError("contiguous splitting requires paragraph source offsets")
        group_id = segment_to_group[segment_id]
        document_order = (
            source_ref.get("document_order", 0) if isinstance(source_ref, dict) else 0
        )
        current = (document_order, start)
        old = starts.get(group_id)
        starts[group_id] = current if old is None else min(old, current)
    return sorted(starts, key=lambda group_id: (starts[group_id], group_id))


def _groups_follow_source_order(
    segments: list[Any], segment_to_group: dict[str, str]
) -> bool:
    paragraphs = [
        segment
        for segment in segments
        if isinstance(segment, dict)
        and segment.get("segment_type") == "paragraph"
        and segment.get("training_eligible", True) is not False
        and segment.get("segment_id") in segment_to_group
    ]
    try:
        paragraphs.sort(
            key=lambda segment: (
                segment["source_ref"].get("document_order", 0),
                segment["source_ref"]["start_offset"],
            )
        )
    except (KeyError, TypeError):
        return False
    closed_groups = set()
    previous_group = None
    for paragraph in paragraphs:
        group_id = segment_to_group[paragraph["segment_id"]]
        if group_id != previous_group:
            if group_id in closed_groups:
                return False
            if previous_group is not None:
                closed_groups.add(previous_group)
            previous_group = group_id
    return True


def _assign_contiguous_groups(
    ordered_group_ids: list[str],
    group_character_counts: Counter[str],
    target_fractions: dict[str, float],
    embargo_groups: int,
) -> tuple[dict[str, list[str]], list[dict[str, str]]]:
    group_count = len(ordered_group_ids)
    minimum_group_count = 4 * embargo_groups + 3
    if group_count < minimum_group_count:
        raise ValueError(
            f"contiguous split needs at least {minimum_group_count} groups with an embargo of "
            f"{embargo_groups} group(s) per boundary, found {group_count}"
        )

    prefix_characters = [0]
    for group_id in ordered_group_ids:
        prefix_characters.append(prefix_characters[-1] + group_character_counts[group_id])
    best = None
    for first_cut in range(embargo_groups + 1, group_count):
        train_end = first_cut - embargo_groups
        second_cut_min = first_cut + 2 * embargo_groups + 1
        second_cut_max = group_count - embargo_groups - 1
        if second_cut_min > second_cut_max:
            continue
        development_start = first_cut + embargo_groups
        desired_second_offset = (
            target_fractions["development"]
            * prefix_characters[-1]
        )
        desired_prefix = prefix_characters[development_start] + desired_second_offset
        nearest = bisect.bisect_left(prefix_characters, desired_prefix)
        second_cuts = {
            second_cut_min,
            second_cut_max,
            *(
                candidate
                for candidate in range(nearest - 2, nearest + 3)
                if second_cut_min <= candidate <= second_cut_max
            ),
        }
        for second_cut in second_cuts:
            development_end = second_cut - embargo_groups
            test_start = second_cut + embargo_groups
            counts = (
                prefix_characters[train_end],
                prefix_characters[development_end] - prefix_characters[development_start],
                prefix_characters[group_count] - prefix_characters[test_start],
            )
            usable_characters = sum(counts)
            fractions = tuple(count / usable_characters for count in counts)
            score = sum(
                (actual - target_fractions[split]) ** 2
                for actual, split in zip(
                    fractions, ("train", "development", "sealed_test"), strict=True
                )
            )
            candidate = (score, first_cut, second_cut)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        raise ValueError("could not create three non-empty contiguous splits with the selected embargo")

    _, first_cut, second_cut = best
    first_purged_start = first_cut - embargo_groups
    first_purged_end = first_cut + embargo_groups
    second_purged_start = second_cut - embargo_groups
    second_purged_end = second_cut + embargo_groups
    assignments = {
        "train": ordered_group_ids[:first_purged_start],
        "development": ordered_group_ids[first_purged_end:second_purged_start],
        "sealed_test": ordered_group_ids[second_purged_end:],
    }
    excluded = [
        {"source_group_id": group_id, "reason": "embargo_before_development"}
        for group_id in ordered_group_ids[first_purged_start:first_purged_end]
    ]
    excluded.extend(
        {"source_group_id": group_id, "reason": "embargo_before_sealed_test"}
        for group_id in ordered_group_ids[second_purged_start:second_purged_end]
    )
    return assignments, excluded


def _validate_contiguous_layout(
    segments: list[Any],
    segment_to_group: dict[str, str],
    manifest: dict[str, Any],
) -> None:
    split_config = manifest.get("split_config", {})
    embargo_groups = split_config.get("embargo_groups", 0)
    excluded = {
        item["source_group_id"] for item in manifest.get("excluded_groups", [])
    }
    split_by_group = {
        group_id: split
        for split, group_ids in manifest["assignments"].items()
        for group_id in group_ids
    }
    ordered_groups = _ordered_groups(segments, segment_to_group)
    labels = [
        "excluded" if group_id in excluded else split_by_group.get(group_id)
        for group_id in ordered_groups
    ]
    compressed = [label for index, label in enumerate(labels) if index == 0 or label != labels[index - 1]]
    if [label for label in compressed if label != "excluded"] != list(MANIFEST_SPLITS):
        raise ValueError("manual overrides must preserve contiguous split order")
    first_gap = labels.index("development") - labels.index("train")
    second_gap = labels.index("sealed_test") - labels.index("development")
    if first_gap <= 0 or second_gap <= 0:
        raise ValueError("manual overrides must preserve non-empty contiguous split ranges")
    if embargo_groups:
        first_excluded = sum(
            label == "excluded"
            for label in labels[labels.index("train") + 1 : labels.index("development")]
        )
        second_excluded = sum(
            label == "excluded"
            for label in labels[labels.index("development") + 1 : labels.index("sealed_test")]
        )
        required_excluded = 2 * embargo_groups
        if first_excluded < required_excluded or second_excluded < required_excluded:
            raise ValueError("manual overrides must preserve the configured contiguous embargo")


def _train_segment_allowlist(
    segments: list[Any],
    paragraph_to_group: dict[str, str],
    train_group_ids: set[str],
) -> list[str]:
    by_id = {segment["segment_id"]: segment for segment in segments}
    descendant_groups: dict[str, set[str]] = defaultdict(set)
    for segment_id, segment in by_id.items():
        current = segment
        group_id = None
        visited = set()
        while isinstance(current, dict):
            current_id = current.get("segment_id")
            if current_id in visited:
                raise ValueError(f"segment parent cycle includes '{current_id}'")
            visited.add(current_id)
            if current_id in paragraph_to_group:
                group_id = paragraph_to_group[current_id]
                break
            parent_id = current.get("parent_id")
            if parent_id is None:
                break
            if parent_id not in by_id:
                raise ValueError(f"segment '{segment_id}' references missing parent '{parent_id}'")
            current = by_id[parent_id]
        if group_id is None:
            continue
        current = segment
        while isinstance(current, dict):
            current_id = current.get("segment_id")
            descendant_groups[current_id].add(group_id)
            parent_id = current.get("parent_id")
            if parent_id is None:
                break
            current = by_id[parent_id]
    return sorted(
        segment_id
        for segment_id, group_ids in descendant_groups.items()
        if group_ids and group_ids.issubset(train_group_ids)
    )


def build_split_manifest(
    segments: list[Any],
    dataset_id: str,
    source_corpus_sha256: str,
    grouping_level: int = 2,
    split_mode: str = "auto",
    block_size_characters: int = 16000,
    embargo_groups: int | None = None,
    train_fraction: float = 0.8,
    development_fraction: float = 0.1,
    sealed_test_fraction: float = 0.1,
    seed: int = 17,
) -> tuple[dict[str, Any], dict[str, str]]:
    fractions = (train_fraction, development_fraction, sealed_test_fraction)
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
        for value in fractions
    ):
        raise ValueError("all split fractions must be positive numbers")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1.0")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("dataset_id must be a non-empty string")
    if not isinstance(source_corpus_sha256, str) or len(source_corpus_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in source_corpus_sha256
    ):
        raise ValueError("source_corpus_sha256 must be lowercase SHA-256 hex")

    supported_modes = {
        "auto",
        "work_holdout",
        "balanced_groups",
        "contiguous_sections",
        "contiguous_blocks",
    }
    if not isinstance(split_mode, str) or split_mode not in supported_modes:
        raise ValueError(f"split_mode must be one of {sorted(supported_modes)}")
    if (
        not isinstance(block_size_characters, int)
        or isinstance(block_size_characters, bool)
        or block_size_characters < 1
    ):
        raise ValueError("block_size_characters must be a positive integer")

    section_groups = _segment_groups(segments, grouping_level)
    section_ids = {
        segment["segment_id"]
        for segment in segments
        if isinstance(segment, dict)
        and segment.get("segment_type") == "section"
        and isinstance(segment.get("segment_id"), str)
    }
    grouped_section_ids = set(section_groups.values()) & section_ids
    all_groups_are_sections = set(section_groups.values()).issubset(section_ids)
    requested_embargo = 1 if embargo_groups is None else embargo_groups
    if (
        not isinstance(requested_embargo, int)
        or isinstance(requested_embargo, bool)
        or requested_embargo < 0
    ):
        raise ValueError("embargo_groups must be a non-negative integer")
    if split_mode == "auto":
        split_mode = (
            "contiguous_sections"
                if len(grouped_section_ids) >= 4 * requested_embargo + 3
            and all_groups_are_sections
            and _groups_follow_source_order(segments, section_groups)
            else "contiguous_blocks"
        )
    if split_mode == "contiguous_sections" and not all_groups_are_sections:
        raise ValueError(
            "contiguous_sections requires every paragraph to belong to a section; "
            "use contiguous_blocks or add reviewed section boundaries"
        )
    if split_mode == "contiguous_sections" and not _groups_follow_source_order(segments, section_groups):
        raise ValueError(
            "section groups are not contiguous in source order; review missing headings or use contiguous_blocks"
        )
    if split_mode == "contiguous_blocks":
        segment_to_group = _contiguous_block_groups(
            segments, source_corpus_sha256, block_size_characters
        )
    else:
        segment_to_group = section_groups

    group_ids = sorted(set(segment_to_group.values()))
    if len(group_ids) < 3:
        raise ValueError(
            "at least three independent source groups are required for train, development and sealed_test splits"
        )

    group_character_counts: Counter[str] = Counter()
    for segment in segments:
        if (
            segment.get("segment_type") != "paragraph"
            or segment.get("training_eligible", True) is False
            or segment.get("segment_id") not in segment_to_group
        ):
            continue
        group_id = segment_to_group[segment["segment_id"]]
        text = segment.get("text")
        if isinstance(text, str):
            character_count = len(text)
        else:
            source_ref = segment.get("source_ref")
            start = source_ref.get("start_offset") if isinstance(source_ref, dict) else None
            end = source_ref.get("end_offset") if isinstance(source_ref, dict) else None
            character_count = (
                end - start
                if isinstance(start, int)
                and not isinstance(start, bool)
                and isinstance(end, int)
                and not isinstance(end, bool)
                and end > start
                else 1
            )
        group_character_counts[group_id] += max(character_count, 1)

    target_fractions = {
        "train": train_fraction,
        "development": development_fraction,
        "sealed_test": sealed_test_fraction,
    }
    excluded_groups: list[dict[str, str]] = []
    resolved_embargo = 0 if split_mode in {"balanced_groups", "work_holdout"} else requested_embargo
    if split_mode in {"balanced_groups", "work_holdout"}:
        group_tie_order = list(group_ids)
        random.Random(seed).shuffle(group_tie_order)
        tie_rank = {group_id: index for index, group_id in enumerate(group_tie_order)}
        ordered_groups = sorted(
            group_ids,
            key=lambda group_id: (-group_character_counts[group_id], tie_rank[group_id]),
        )
        split_order = sorted(
            target_fractions,
            key=lambda split: (-target_fractions[split], split),
        )
        assignments: dict[str, list[str]] = {split: [] for split in MANIFEST_SPLITS}
        assigned_characters = {split: 0 for split in MANIFEST_SPLITS}
        for group_id in ordered_groups:
            selected_split = min(
                split_order,
                key=lambda split: assigned_characters[split] / target_fractions[split],
            )
            assignments[selected_split].append(group_id)
            assigned_characters[selected_split] += group_character_counts[group_id]
    else:
        ordered_groups = _ordered_groups(segments, segment_to_group)
        assignments, excluded_groups = _assign_contiguous_groups(
            ordered_groups,
            group_character_counts,
            target_fractions,
            resolved_embargo,
        )
    if any(not assignments[split] for split in MANIFEST_SPLITS):
        raise ValueError("split fractions leave no source groups for every split")
    assignments = {
        split: (
            sorted(group_ids)
            if split_mode in {"balanced_groups", "work_holdout"}
            else list(group_ids)
        )
        for split, group_ids in assignments.items()
    }
    train_segment_ids = _train_segment_allowlist(
        segments,
        segment_to_group,
        set(assignments["train"]),
    )
    segments_sha256 = segment_index_fingerprint(segments)
    split_signature = _stable_json_hash(
        {
            "grouping_level": grouping_level,
            "segments_sha256": segments_sha256,
            "fractions": {
                split: float(fraction) for split, fraction in target_fractions.items()
            },
            **({"seed": seed} if split_mode in {"balanced_groups", "work_holdout"} else {}),
            "split_mode": split_mode,
            "block_size_characters": block_size_characters,
            "embargo_groups": resolved_embargo,
            "assignments": assignments,
            "excluded_groups": excluded_groups,
        }
    )
    manifest_id = (
        f"{dataset_id}-split-{source_corpus_sha256[:12]}-{split_signature[:10]}"
    )
    manifest = {
        "schema_version": "1.0",
        "manifest_id": manifest_id,
        "dataset_id": dataset_id,
        "source_corpus_sha256": source_corpus_sha256,
        "segments_sha256": segments_sha256,
        "review_status": "draft",
        "split_config": {
            "mode": split_mode,
            "grouping_level": grouping_level,
            "embargo_groups": resolved_embargo,
            "train_fraction": float(train_fraction),
            "development_fraction": float(development_fraction),
            "sealed_test_fraction": float(sealed_test_fraction),
            **({"seed": seed} if split_mode in {"balanced_groups", "work_holdout"} else {}),
            **(
                {"block_size_characters": block_size_characters}
                if split_mode == "contiguous_blocks"
                else {}
            ),
        },
        "split_method": (
            (
                f"deterministic contiguous assignment at section level {grouping_level}, "
                f"with {resolved_embargo} embargo group(s) per boundary"
                if split_mode == "contiguous_sections"
                else (
                    f"deterministic contiguous paragraph blocks of at most "
                    f"{block_size_characters} characters, with {resolved_embargo} "
                    "embargo group(s) per boundary"
                    if split_mode == "contiguous_blocks"
                    else (
                        "deterministic whole-work assignment by explicit source_group_id, "
                        "greedy balance by decoded paragraph character count, seed "
                        f"{seed}"
                        if split_mode == "work_holdout"
                        else f"deterministic source-group assignment at section level {grouping_level}, "
                        "greedy balance by decoded paragraph character count, seed "
                        f"{seed}"
                    )
                )
            )
            + "; review group membership and character-count balance before training"
        ),
        "train_segment_ids": train_segment_ids,
        "assignments": assignments,
        "excluded_groups": excluded_groups,
    }
    errors, _ = validate_split_manifest(manifest)
    if errors:
        raise ValueError("generated split manifest is invalid: " + "; ".join(errors))
    return manifest, segment_to_group


def apply_split_group_overrides(
    manifest: dict[str, Any],
    segments: list[Any],
    segment_to_group: dict[str, str],
    group_overrides: dict[str, str],
) -> dict[str, Any]:
    errors, _ = validate_split_manifest(manifest)
    if errors:
        raise ValueError("invalid split manifest: " + "; ".join(errors))
    if not isinstance(group_overrides, dict):
        raise ValueError("group overrides must be an object mapping source groups to splits")
    if any(not isinstance(group_id, str) or not group_id.strip() for group_id in group_overrides):
        raise ValueError("group override IDs must be non-empty strings")
    groups = set(segment_to_group.values())
    unknown_groups = set(group_overrides) - groups
    if unknown_groups:
        raise ValueError(f"group overrides reference unknown groups {sorted(unknown_groups)[:5]}")
    excluded_ids = {
        item["source_group_id"] for item in manifest.get("excluded_groups", [])
    }
    if set(group_overrides) & excluded_ids:
        raise ValueError("embargo-excluded groups cannot be assigned without rebuilding the split")
    for group_id, split in group_overrides.items():
        if split not in MANIFEST_SPLITS:
            raise ValueError(
                f"group override for '{group_id}' must target one of {MANIFEST_SPLITS}"
            )

    updated = json.loads(json.dumps(manifest, ensure_ascii=False))
    assignments = {
        split: set(group_ids) for split, group_ids in updated["assignments"].items()
    }
    for group_id, target_split in group_overrides.items():
        source_splits = [split for split in MANIFEST_SPLITS if group_id in assignments[split]]
        if len(source_splits) != 1:
            raise ValueError(f"source group '{group_id}' must appear in exactly one split")
        assignments[source_splits[0]].remove(group_id)
        assignments[target_split].add(group_id)
    if any(not assignments[split] for split in MANIFEST_SPLITS):
        raise ValueError("group overrides must leave at least one group in every split")

    updated["assignments"] = {
        split: sorted(assignments[split]) for split in MANIFEST_SPLITS
    }
    updated["review_status"] = "draft"
    updated.pop("reviewed_at", None)
    if updated.get("split_config", {}).get("mode") in {
        "contiguous_sections",
        "contiguous_blocks",
    }:
        _validate_contiguous_layout(segments, segment_to_group, updated)
    split_by_group = {
        group_id: split
        for split, group_ids in updated["assignments"].items()
        for group_id in group_ids
    }
    excluded_groups = {
        item["source_group_id"] for item in updated.get("excluded_groups", [])
    }
    if (set(split_by_group) | excluded_groups) != groups:
        raise ValueError("split manifest group coverage does not match the segment index")
    updated["train_segment_ids"] = _train_segment_allowlist(
        segments,
        segment_to_group,
        set(updated["assignments"]["train"]),
    )
    updated["split_method"] += "; manual source-group overrides applied"
    assignment_fingerprint = _stable_json_hash(
        {
            "assignments": updated["assignments"],
            "split_config": updated.get("split_config"),
            "excluded_groups": updated.get("excluded_groups", []),
        }
    )[:10]
    updated["manifest_id"] = (
        f"{updated['dataset_id']}-split-{updated['source_corpus_sha256'][:12]}-"
        f"{assignment_fingerprint}"
    )
    errors, _ = validate_split_manifest(updated)
    if errors:
        raise ValueError("overridden split manifest is invalid: " + "; ".join(errors))
    return updated


def materialize_corpus_records(
    source: Path | DatasetSpec,
    segments: list[Any],
    manifest: dict[str, Any],
    split: str,
    encoding: str = "utf-8-sig",
    grouping_level: int = 2,
) -> list[dict[str, Any]]:
    if split not in {"train", "development", "sealed_test"}:
        raise ValueError("split must be train, development or sealed_test")
    dataset: DatasetSpec | None = source if isinstance(source, DatasetSpec) else None
    if dataset is None:
        source_path = Path(source)
        try:
            if source_path.is_dir() or (
                source_path.suffix.lower() == ".json"
                and source_path.is_file()
                and isinstance(json.loads(source_path.read_text(encoding="utf-8")), dict)
                and isinstance(
                    json.loads(source_path.read_text(encoding="utf-8")).get("documents"), list
                )
            ):
                dataset = resolve_dataset_input(source_path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
            dataset = None
    if dataset is None:
        raw = Path(source).read_bytes()
        source_hash = hashlib.sha256(raw).hexdigest()
        source_text = raw.decode(encoding, errors="strict")
        snapshots: dict[str, Any] = {}
    else:
        source_hash = dataset.fingerprint()
        snapshots = {
            document.document_id: read_document(document)
            for document in dataset.documents
        }
        source_text = ""
    errors, groups_by_split = validate_split_manifest(manifest)
    if errors:
        raise ValueError("invalid split manifest: " + "; ".join(errors))
    review_error = reviewed_manifest_error(manifest)
    if review_error:
        raise ValueError(review_error)
    if manifest.get("source_corpus_sha256") != source_hash:
        raise ValueError("source corpus SHA-256 does not match the split manifest")
    segments_sha256 = manifest.get("segments_sha256")
    if segments_sha256 is not None and segments_sha256 != segment_index_fingerprint(segments):
        raise ValueError("segment index SHA-256 does not match the split manifest")
    split_config = manifest.get("split_config", {})
    manifest_grouping_level = split_config.get("grouping_level", grouping_level)
    if split_config.get("mode") == "contiguous_blocks":
        segment_to_group = _contiguous_block_groups(
            segments,
            source_hash,
            split_config.get("block_size_characters", 16000),
        )
    else:
        segment_to_group = _segment_groups(segments, manifest_grouping_level)
    assigned_group_ids = set.union(*groups_by_split.values())
    excluded_group_ids = {
        item["source_group_id"] for item in manifest.get("excluded_groups", [])
    }
    expected_group_ids = set(segment_to_group.values())
    if expected_group_ids != assigned_group_ids | excluded_group_ids:
        missing = sorted(expected_group_ids - assigned_group_ids - excluded_group_ids)
        unknown = sorted((assigned_group_ids | excluded_group_ids) - expected_group_ids)
        raise ValueError(
            f"split manifest group coverage mismatch, unassigned={missing[:5]}, unknown={unknown[:5]}"
        )

    selected_groups = groups_by_split[split]
    records = []
    for segment in segments:
        if (
            segment.get("segment_type") != "paragraph"
            or segment.get("training_eligible", True) is False
            or segment.get("segment_id") not in segment_to_group
        ):
            continue
        segment_id = segment["segment_id"]
        group_id = segment_to_group[segment_id]
        if group_id not in selected_groups:
            continue
        source_ref = segment.get("source_ref")
        if not isinstance(source_ref, dict):
            raise ValueError(f"segment '{segment_id}' has no source_ref")
        start = source_ref.get("start_offset")
        end = source_ref.get("end_offset")
        document_id = source_ref.get("document_id")
        if dataset is not None:
            snapshot = snapshots.get(document_id)
            if snapshot is None:
                raise ValueError(
                    f"segment '{segment_id}' references unknown document '{document_id}'"
                )
            local_source_text = snapshot.text
            expected_document_hash = segment.get("source_sha256") or source_ref.get("source_sha256")
            if expected_document_hash and expected_document_hash != snapshot.raw_sha256:
                raise ValueError(f"document '{document_id}' SHA-256 does not match segment index")
        else:
            local_source_text = source_text
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or not 0 <= start < end <= len(local_source_text)
        ):
            raise ValueError(f"segment '{segment_id}' has invalid source offsets")
        text = local_source_text[start:end]
        indexed_text = segment.get("text")
        if indexed_text is not None and indexed_text != text:
            raise ValueError(f"segment '{segment_id}' text does not match source offsets")
        if text.strip():
            records.append(
                {
                    "segment_id": segment_id,
                    "source_group_id": group_id,
                    "data_split": split,
                    "text": text,
                }
            )
            if dataset is not None:
                records[-1].update(
                    {
                        "document_id": document_id,
                        "work_id": segment.get("work_id") or source_ref.get("work_id"),
                    }
                )
    if not records:
        raise ValueError(f"no paragraph records were selected for split '{split}'")
    return records


def build_cpt_blocks(
    records: list[dict[str, Any]],
    tokenizer: Tokenizer,
    max_seq_length: int,
    required_split: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if (
        not isinstance(max_seq_length, int)
        or isinstance(max_seq_length, bool)
        or max_seq_length < 2
    ):
        raise ValueError("max_seq_length must be at least 2")
    if tokenizer.eos_token_id is None:
        raise ValueError("tokenizer must define eos_token_id to preserve paragraph boundaries")
    if not records:
        raise ValueError(f"no records were provided for split '{required_split}'")

    tokens_by_group: dict[str, list[int]] = defaultdict(list)
    record_count = 0
    token_count = 0
    for index, record in enumerate(records):
        if record.get("data_split") != required_split:
            raise ValueError(
                f"record {index} belongs to split '{record.get('data_split')}', expected '{required_split}'"
            )
        group_id = record.get("source_group_id")
        text = record.get("text")
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"record {index} has no source_group_id")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"record {index} has empty text")
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if token_ids:
            tokens_by_group[group_id].extend(token_ids)
            tokens_by_group[group_id].append(tokenizer.eos_token_id)
            token_count += len(token_ids) + 1
        record_count += 1

    blocks = []
    discarded_tokens = 0
    for group_id in sorted(tokens_by_group):
        group_tokens = tokens_by_group[group_id]
        block_count = len(group_tokens) // max_seq_length
        for block_index in range(block_count):
            start = block_index * max_seq_length
            input_ids = group_tokens[start : start + max_seq_length]
            blocks.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": [1] * max_seq_length,
                    "labels": list(input_ids),
                    "source_group_id": group_id,
                }
            )
        discarded_tokens += len(group_tokens) - block_count * max_seq_length

    if not blocks:
        raise ValueError("no full token blocks were produced, reduce max_seq_length or add more text")
    stats = {
        "record_count": record_count,
        "source_group_count": len(tokens_by_group),
        "token_count_with_eos": token_count,
        "block_count": len(blocks),
        "max_seq_length": max_seq_length,
        "discarded_tail_tokens": discarded_tokens,
    }
    return blocks, stats


def build_sft_examples(
    examples: list[Any],
    tokenizer: Any,
    manifest: dict[str, Any],
    max_seq_length: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from .training_data import validate_training_examples

    errors, groups_by_split = validate_split_manifest(manifest)
    if errors:
        raise ValueError("invalid split manifest: " + "; ".join(errors))
    review_error = reviewed_manifest_error(manifest)
    if review_error:
        raise ValueError(review_error)
    validation_errors = validate_training_examples(
        examples,
        allowed_source_groups=groups_by_split["train"],
    )
    if validation_errors:
        raise ValueError("invalid SFT training examples: " + "; ".join(validation_errors))
    if (
        not isinstance(max_seq_length, int)
        or isinstance(max_seq_length, bool)
        or max_seq_length < 2
    ):
        raise ValueError("max_seq_length must be at least 2")
    if not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("SFT requires a tokenizer with a chat template")

    records = []
    discarded = 0
    for example in examples:
        if (
            example.get("training_stage") != "SFT"
            or example["quality_control"]["status"] != "accepted"
        ):
            continue
        if example["format"] == "instruction_response":
            messages = [
                {"role": "user", "content": example["payload"]["prompt"]},
                {"role": "assistant", "content": example["payload"]["target"]},
            ]
        elif example["format"] == "multi_turn_dialogue":
            messages = example["payload"]["messages"]
        else:
            raise ValueError(
                f"accepted SFT example '{example['example_id']}' uses unsupported format "
                f"'{example['format']}', supported formats are {sorted(SUPPORTED_SFT_FORMATS)}"
            )

        input_ids = list(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        labels = [-100] * len(input_ids)
        history = []
        for message in messages:
            if message["role"] == "assistant":
                prompt_ids = list(
                    tokenizer.apply_chat_template(
                        history,
                        tokenize=True,
                        add_generation_prompt=True,
                    )
                )
                full_prefix = list(
                    tokenizer.apply_chat_template(
                        history + [message],
                        tokenize=True,
                        add_generation_prompt=False,
                    )
                )
                if full_prefix[: len(prompt_ids)] != prompt_ids:
                    raise ValueError(
                        f"tokenizer chat template is not prefix-stable for example '{example['example_id']}'"
                    )
                if input_ids[: len(full_prefix)] != full_prefix:
                    raise ValueError(
                        f"tokenizer chat template does not compose for example '{example['example_id']}'"
                    )
                labels[len(prompt_ids) : len(full_prefix)] = full_prefix[len(prompt_ids) :]
            history.append(message)

        if not any(label != -100 for label in labels):
            raise ValueError(f"SFT example '{example['example_id']}' has no assistant response")
        if len(input_ids) > max_seq_length:
            supervised_count = sum(label != -100 for label in labels)
            first_supervised_index = next(
                index for index, label in enumerate(labels) if label != -100
            )
            tokens_to_remove = len(input_ids) - max_seq_length
            if supervised_count > max_seq_length or first_supervised_index < tokens_to_remove:
                discarded += 1
                continue
            input_ids = input_ids[tokens_to_remove:]
            labels = labels[tokens_to_remove:]
        records.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
                "example_id": example["example_id"],
                "source_group_ids": example["source_group_ids"],
            }
        )
    if not records:
        raise ValueError("no accepted SFT examples with supervised assistant tokens were produced")
    return records, {
        "record_count": len(records),
        "discarded_without_target_tokens": discarded,
        "max_seq_length": max_seq_length,
        "supervised_token_count": sum(
            sum(label != -100 for label in record["labels"]) for record in records
        ),
    }


def write_jsonl(records: list[dict[str, Any]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def source_corpus_fingerprint(source: Path) -> str:
    source = Path(source)
    if source.is_dir():
        return resolve_dataset_input(source).fingerprint()
    if source.suffix.lower() == ".json" and source.is_file():
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("documents"), list):
            return resolve_dataset_input(source).fingerprint()
    return hashlib.sha256(source.read_bytes()).hexdigest()


def manifest_fingerprint(manifest: dict[str, Any]) -> str:
    return _stable_json_hash(manifest)


def segment_index_fingerprint(segments: list[Any]) -> str:
    """Return the canonical content fingerprint used by split manifests."""
    return _stable_json_hash(segments)


def mark_split_manifest_reviewed(
    manifest: dict[str, Any], reviewed_at: str | None = None
) -> dict[str, Any]:
    errors, _ = validate_split_manifest(manifest)
    if errors:
        raise ValueError("invalid split manifest: " + "; ".join(errors))
    if "split_config" not in manifest:
        raise ValueError("only manifests with a recorded split_config can be frozen")
    if manifest.get("review_status") == "reviewed":
        raise ValueError("this manifest is already reviewed; create a new draft to change its split")
    updated = json.loads(json.dumps(manifest, ensure_ascii=False))
    timestamp = reviewed_at or datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    updated["review_status"] = "reviewed"
    updated["reviewed_at"] = timestamp
    errors, _ = validate_split_manifest(updated)
    if errors:
        raise ValueError("invalid reviewed split manifest: " + "; ".join(errors))
    return updated


def review_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Freeze a reviewed draft split manifest without overwriting it"
    )
    parser.add_argument("draft_manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise FileExistsError(f"Refusing to overwrite existing manifest: {args.output}")
        if args.output.resolve() == args.draft_manifest.resolve():
            raise ValueError("reviewed manifest output must differ from the draft input")
        manifest = json.loads(args.draft_manifest.read_text(encoding="utf-8"))
        errors, _ = validate_split_manifest(manifest)
        if errors:
            raise ValueError("invalid draft manifest: " + "; ".join(errors))
        review_path = args.draft_manifest.with_name(
            args.draft_manifest.stem + ".review.json"
        )
        if not review_path.is_file():
            raise ValueError(f"review inventory is missing: {review_path}")
        review = json.loads(review_path.read_text(encoding="utf-8"))
        if not isinstance(review, dict):
            raise ValueError("review inventory must be a JSON object")
        if review.get("manifest_id") != manifest.get("manifest_id"):
            raise ValueError("review inventory does not match the draft manifest")
        if manifest.get("review_status") != "draft":
            raise ValueError("only a draft manifest can be frozen")
        print(f"Review this inventory before continuing: {review_path}")
        for warning in review.get("review_warnings", []):
            print(f"Review warning: {warning}")
        for split, summary in review.get("split_summary", {}).items():
            print(
                f"{split}: {summary.get('group_count')} groups, "
                f"{summary.get('character_count')} characters"
            )
        excluded = review.get("excluded_summary", {})
        print(
            f"excluded: {excluded.get('group_count', 0)} groups, "
            f"{excluded.get('character_count', 0)} characters"
        )
        confirmation = input("After reviewing the inventory, type REVIEWED to freeze: ")
        if confirmation != "REVIEWED":
            raise ValueError("review confirmation was not provided")
        reviewed = mark_split_manifest_reviewed(manifest)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(reviewed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, EOFError) as error:
        print(f"Could not freeze split manifest: {error}", file=sys.stderr)
        return 2
    print(f"Wrote reviewed split manifest to {args.output}")
    return 0


def _write_manifest_outputs(
    manifest: dict[str, Any], segments: list[Any], segment_to_group: dict[str, str], output: Path
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    split_by_group = {
        group_id: split
        for split, group_ids in manifest["assignments"].items()
        for group_id in group_ids
    }
    excluded_reason_by_group = {
        item["source_group_id"]: item["reason"]
        for item in manifest.get("excluded_groups", [])
    }
    split_by_group.update({group_id: "excluded" for group_id in excluded_reason_by_group})
    segments_by_id = {segment["segment_id"]: segment for segment in segments}
    group_summary: dict[str, dict[str, Any]] = {}
    for segment in segments:
        if (
            segment.get("segment_type") != "paragraph"
            or segment.get("training_eligible", True) is False
            or segment.get("segment_id") not in segment_to_group
        ):
            continue
        segment_id = segment["segment_id"]
        group_id = segment_to_group[segment_id]
        group = group_summary.setdefault(
            group_id,
            {
                "source_group_id": group_id,
                "split": split_by_group[group_id],
                "section_titles": [],
                "paragraph_count": 0,
                "character_count": 0,
                "segment_count": 0,
                "source_start_offset": None,
                "source_end_offset": None,
                "line_start": None,
                "line_end": None,
            },
        )
        group["segment_count"] += 1
        group["paragraph_count"] += 1
        text = segment.get("text")
        if isinstance(text, str):
            group["character_count"] += len(text)
        else:
            source_ref = segment.get("source_ref", {})
            start = source_ref.get("start_offset") if isinstance(source_ref, dict) else None
            end = source_ref.get("end_offset") if isinstance(source_ref, dict) else None
            if (
                isinstance(start, int)
                and not isinstance(start, bool)
                and isinstance(end, int)
                and not isinstance(end, bool)
                and end > start
            ):
                group["character_count"] += end - start
        source_ref = segment.get("source_ref")
        if isinstance(source_ref, dict):
            for field, combine in (
                ("start_offset", min),
                ("end_offset", max),
                ("line_start", min),
                ("line_end", max),
            ):
                value = source_ref.get(field)
                if isinstance(value, int) and not isinstance(value, bool):
                    summary_field = f"source_{field}" if field.endswith("offset") else field
                    old_value = group[summary_field]
                    group[summary_field] = value if old_value is None else combine(old_value, value)
        parent_id = segment.get("parent_id")
        while parent_id:
            parent = segments_by_id.get(parent_id)
            if parent is None:
                break
            if parent_id == group_id and parent.get("segment_type") == "section":
                title = parent.get("title", "")
                if title and title not in group["section_titles"]:
                    group["section_titles"].append(title)
                break
            parent_id = parent.get("parent_id")
    for group_id, reason in excluded_reason_by_group.items():
        group_summary[group_id]["exclusion_reason"] = reason
    preview_path = output.with_name(output.stem + ".review.json")
    total_characters = sum(group["character_count"] for group in group_summary.values())
    excluded_group_summaries = [
        group for group in group_summary.values() if group["split"] == "excluded"
    ]
    excluded_characters = sum(group["character_count"] for group in excluded_group_summaries)
    assigned_characters = total_characters - excluded_characters
    split_summary = {}
    review_warnings = []
    small_group_threshold = total_characters * SMALL_GROUP_FRACTION_THRESHOLD
    small_groups = [
        group
        for group in group_summary.values()
        if group["character_count"] < small_group_threshold
    ]
    if small_groups:
        review_warnings.append(
            f"{len(small_groups)} source group(s) contain less than "
            f"{SMALL_GROUP_FRACTION_THRESHOLD:.1%} of total corpus characters each; "
            "inspect for residual or misgrouped sections"
        )
    for split in MANIFEST_SPLITS:
        split_groups = [group for group in group_summary.values() if group["split"] == split]
        character_count = sum(group["character_count"] for group in split_groups)
        split_summary[split] = {
            "group_count": len(split_groups),
            "paragraph_count": sum(group["paragraph_count"] for group in split_groups),
            "character_count": character_count,
            "minimum_group_characters": min(
                (group["character_count"] for group in split_groups), default=0
            ),
            "maximum_group_characters": max(
                (group["character_count"] for group in split_groups), default=0
            ),
            "character_fraction": character_count / total_characters if total_characters else 0,
            "assigned_character_fraction": (
                character_count / assigned_characters if assigned_characters else 0
            ),
        }
        if len(split_groups) < 3:
            review_warnings.append(
                f"{split} has only {len(split_groups)} independent source group(s), "
                "so its result may not represent the corpus"
            )
    preview = {
        "manifest_id": manifest["manifest_id"],
        "dataset_id": manifest["dataset_id"],
        "source_corpus_sha256": manifest["source_corpus_sha256"],
        "size_balance_basis": "decoded paragraph character count, a proxy for token share",
        "split_summary": split_summary,
        "excluded_summary": {
            "group_count": len(excluded_group_summaries),
            "paragraph_count": sum(
                group["paragraph_count"] for group in excluded_group_summaries
            ),
            "character_count": excluded_characters,
            "character_fraction": excluded_characters / total_characters if total_characters else 0,
        },
        "small_group_review": {
            "fraction_threshold": SMALL_GROUP_FRACTION_THRESHOLD,
            "character_threshold": small_group_threshold,
            "groups": [
                {
                    "source_group_id": group["source_group_id"],
                    "split": group["split"],
                    "character_count": group["character_count"],
                    "line_start": group["line_start"],
                    "line_end": group["line_end"],
                }
                for group in sorted(
                    small_groups,
                    key=lambda group: (
                        group["source_start_offset"]
                        if group["source_start_offset"] is not None
                        else -1,
                        group["source_group_id"],
                    ),
                )
            ],
        },
        "review_warnings": review_warnings,
        "groups": sorted(
            group_summary.values(),
            key=lambda group: (
                group["source_start_offset"]
                if group["source_start_offset"] is not None
                else -1,
                group["source_group_id"],
            ),
        ),
    }
    preview_path.write_text(json.dumps(preview, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote draft split manifest to {output}")
    print(f"Wrote group review inventory to {preview_path}")
    for split, summary in split_summary.items():
        print(
            f"{split}: {summary['group_count']} groups, "
            f"{summary['paragraph_count']} paragraphs, "
            f"{summary['character_count']} characters "
            f"({summary['character_fraction']:.1%})"
        )
    for warning in review_warnings:
        print(f"Review warning: {warning}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create a deterministic, reviewable source-group split manifest."
    )
    parser.add_argument("segments_file", type=Path)
    parser.add_argument("--source-corpus", type=Path, required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--grouping-level", type=int, default=2)
    parser.add_argument(
        "--split-mode",
        choices=(
            "auto",
            "work_holdout",
            "balanced_groups",
            "contiguous_sections",
            "contiguous_blocks",
        ),
        default="auto",
    )
    parser.add_argument("--block-size-characters", type=int, default=16000)
    parser.add_argument("--embargo-groups", type=int)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--development-fraction", type=float, default=0.1)
    parser.add_argument("--sealed-test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--group-overrides",
        type=Path,
        help="Optional JSON object mapping reviewed source_group_id values to split names",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        segments = load_jsonl(args.segments_file)
        manifest, segment_to_group = build_split_manifest(
            segments,
            dataset_id=args.dataset_id,
            source_corpus_sha256=source_corpus_fingerprint(args.source_corpus),
            grouping_level=args.grouping_level,
            split_mode=args.split_mode,
            block_size_characters=args.block_size_characters,
            embargo_groups=args.embargo_groups,
            train_fraction=args.train_fraction,
            development_fraction=args.development_fraction,
            sealed_test_fraction=args.sealed_test_fraction,
            seed=args.seed,
        )
        if args.group_overrides:
            overrides = json.loads(args.group_overrides.read_text(encoding="utf-8"))
            manifest = apply_split_group_overrides(manifest, segments, segment_to_group, overrides)
        _write_manifest_outputs(manifest, segments, segment_to_group, args.output)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        print(f"Could not create split manifest: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
