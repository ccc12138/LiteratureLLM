from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft202012Validator

from literature_llm.dataset_splits import validate_split_manifest
from literature_llm.segment_corpus import segment_corpus
from literature_llm.training_pipeline import (
    _write_manifest_outputs,
    apply_split_group_overrides,
    build_cpt_blocks,
    build_sft_examples,
    build_split_manifest,
    mark_split_manifest_reviewed,
    materialize_corpus_records,
    review_main,
)

ROOT = Path(__file__).parents[1]
TRAINING_EXAMPLES = ROOT / "examples/training-data/training-examples.example.jsonl"


class CharacterTokenizer:
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(character) for character in text]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> list[int]:
        rendered = "".join(
            f"<{message['role']}>{message['content']}</turn>" for message in messages
        )
        if add_generation_prompt:
            rendered += "<assistant>"
        return [ord(character) for character in rendered]


def make_segments() -> tuple[str, list[dict]]:
    texts = ["alpha", "beta", "gamma", "delta"]
    source_parts = []
    paragraphs = []
    sections = []
    offset = 0
    for number, text in enumerate(texts, start=1):
        volume_id = "volume-1" if number <= 2 else "volume-2"
        chapter_id = f"chapter-{number}"
        if volume_id not in {section["segment_id"] for section in sections}:
            sections.append(
                {
                    "segment_id": volume_id,
                    "segment_type": "section",
                    "level": 1,
                    "title": volume_id,
                    "parent_id": None,
                }
            )
        sections.append(
            {
                "segment_id": chapter_id,
                "segment_type": "section",
                "level": 2,
                "title": f"Chapter {number}",
                "parent_id": volume_id,
            }
        )
        paragraphs.append(
            {
                "segment_id": f"paragraph-{number}",
                "segment_type": "paragraph",
                "parent_id": chapter_id,
                "text": text,
                "source_ref": {"start_offset": offset, "end_offset": offset + len(text)},
            }
        )
        paragraphs.append(
            {
                "segment_id": f"sentence-{number}",
                "segment_type": "sentence",
                "parent_id": f"paragraph-{number}",
                "text": text,
                "source_ref": {"start_offset": offset, "end_offset": offset + len(text)},
            }
        )
        source_parts.append(text + "\n")
        offset += len(text) + 1
    return "".join(source_parts), sections + paragraphs


def make_many_segments(
    count: int = 40, paragraph_size: int = 100, section_level: int = 2
) -> tuple[str, list[dict]]:
    source_parts = []
    segments = [
        {
            "segment_id": "volume-1",
            "segment_type": "section",
            "level": 1,
            "title": "Volume 1",
            "parent_id": None,
        }
    ]
    offset = 0
    for number in range(1, count + 1):
        text = f"{number:04d}" + "x" * (paragraph_size - 4)
        chapter_id = f"chapter-{number}"
        paragraph_id = f"paragraph-{number}"
        segments.append(
            {
                "segment_id": chapter_id,
                "segment_type": "section",
                "level": section_level,
                "title": f"Chapter {number}",
                "parent_id": "volume-1",
            }
        )
        reference = {
            "start_offset": offset,
            "end_offset": offset + len(text),
            "line_start": number,
            "line_end": number,
        }
        segments.append(
            {
                "segment_id": paragraph_id,
                "segment_type": "paragraph",
                "parent_id": chapter_id,
                "text": text,
                "source_ref": reference,
            }
        )
        segments.append(
            {
                "segment_id": f"sentence-{number}",
                "segment_type": "sentence",
                "parent_id": paragraph_id,
                "text": text,
                "source_ref": reference,
            }
        )
        source_parts.append(text + "\n")
        offset += len(text) + 1
    return "".join(source_parts), segments


def split_manifest(train: list[str] | None = None) -> dict:
    return {
        "schema_version": "1.0",
        "manifest_id": "fixture-split",
        "dataset_id": "fixture",
        "source_corpus_sha256": "a" * 64,
        "split_method": "fixture assignments",
        "train_segment_ids": ["segment-train"],
        "assignments": {
            "train": train or ["group-train"],
            "development": ["group-development"],
            "sealed_test": ["group-sealed"],
        },
    }


class TrainingPipelineTests(unittest.TestCase):
    def test_split_is_deterministic_and_uses_chapter_groups_not_volume_containers(self) -> None:
        _, segments = make_segments()
        kwargs = {
            "dataset_id": "fixture",
            "source_corpus_sha256": "a" * 64,
            "split_mode": "balanced_groups",
            "train_fraction": 0.5,
            "development_fraction": 0.25,
            "sealed_test_fraction": 0.25,
            "seed": 9,
        }
        first, segment_groups = build_split_manifest(segments, **kwargs)
        second, _ = build_split_manifest(segments, **kwargs)
        alternate, _ = build_split_manifest(
            segments,
            **{
                **kwargs,
                "train_fraction": 0.6,
                "development_fraction": 0.2,
                "sealed_test_fraction": 0.2,
            },
        )

        self.assertEqual(first, second)
        self.assertNotEqual(first["manifest_id"], alternate["manifest_id"])
        assigned = set().union(*map(set, first["assignments"].values()))
        self.assertEqual(assigned, {f"chapter-{number}" for number in range(1, 5)})
        self.assertNotIn("volume-1", assigned)
        self.assertNotIn("volume-2", assigned)
        self.assertEqual(set(segment_groups), {f"paragraph-{number}" for number in range(1, 5)})
        train_group_ids = set(first["assignments"]["train"])
        expected_train_paragraphs = {
            segment_id
            for segment_id, group_id in segment_groups.items()
            if group_id in train_group_ids
        }
        self.assertTrue(expected_train_paragraphs.issubset(first["train_segment_ids"]))
        self.assertTrue(any(item.startswith("sentence-") for item in first["train_segment_ids"]))
        by_id = {segment["segment_id"]: segment for segment in segments}
        for segment_id in first["train_segment_ids"]:
            if by_id[segment_id]["segment_type"] != "section":
                continue
            descendant_groups = set()
            for paragraph_id, group_id in segment_groups.items():
                current = by_id[paragraph_id]
                while current.get("parent_id") is not None:
                    if current["parent_id"] == segment_id:
                        descendant_groups.add(group_id)
                        break
                    current = by_id[current["parent_id"]]
            self.assertTrue(descendant_groups)
            self.assertTrue(descendant_groups.issubset(train_group_ids))

    def test_split_rejects_non_finite_fractions_and_invalid_group_levels(self) -> None:
        _, segments = make_segments()
        with self.assertRaisesRegex(ValueError, "fractions must be positive"):
            build_split_manifest(
                segments,
                "fixture",
                "a" * 64,
                train_fraction=float("nan"),
            )
        with self.assertRaisesRegex(ValueError, "grouping_level"):
            build_split_manifest(segments, "fixture", "a" * 64, grouping_level=True)
        with self.assertRaisesRegex(ValueError, "split_mode"):
            build_split_manifest(segments, "fixture", "a" * 64, split_mode=[])

    def test_auto_split_uses_ordered_sections_and_excludes_boundary_groups(self) -> None:
        source_text, segments = make_many_segments(count=40)
        source_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
        manifest, segment_groups = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256=source_hash,
            train_fraction=0.6,
            development_fraction=0.2,
            sealed_test_fraction=0.2,
        )

        self.assertEqual(manifest["split_config"]["mode"], "contiguous_sections")
        self.assertEqual(manifest["split_config"]["embargo_groups"], 1)
        self.assertEqual(len(manifest["excluded_groups"]), 4)
        self.assertTrue(
            all(item["reason"] in {"embargo_before_development", "embargo_before_sealed_test"}
                for item in manifest["excluded_groups"])
        )
        ordered_group_ids = sorted(
            set(segment_groups.values()),
            key=lambda group_id: min(
                segment["source_ref"]["start_offset"]
                for segment in segments
                if segment.get("segment_type") == "paragraph"
                and segment_groups[segment["segment_id"]] == group_id
            ),
        )
        labels_by_group = {
            group_id: split
            for split, group_ids in manifest["assignments"].items()
            for group_id in group_ids
        }
        labels_by_group.update(
            {item["source_group_id"]: "excluded" for item in manifest["excluded_groups"]}
        )
        labels = [labels_by_group[group_id] for group_id in ordered_group_ids]
        compressed = [label for i, label in enumerate(labels) if i == 0 or label != labels[i - 1]]
        self.assertEqual(compressed, ["train", "excluded", "development", "excluded", "sealed_test"])
        excluded_ids = {item["source_group_id"] for item in manifest["excluded_groups"]}
        self.assertTrue(excluded_ids.isdisjoint(manifest["train_segment_ids"]))
        reviewed = mark_split_manifest_reviewed(manifest)

        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "source.txt"
            source_path.write_text(source_text, encoding="utf-8")
            train_records = materialize_corpus_records(
                source_path, segments, reviewed, "train", encoding="utf-8"
            )
            self.assertTrue(
                {record["source_group_id"] for record in train_records}.isdisjoint(excluded_ids)
            )

    def test_auto_split_falls_back_to_contiguous_blocks_without_chapters(self) -> None:
        source_text, segments = make_many_segments(
            count=40, paragraph_size=100, section_level=3
        )
        source_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
        manifest, segment_groups = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256=source_hash,
            block_size_characters=200,
            train_fraction=0.6,
            development_fraction=0.2,
            sealed_test_fraction=0.2,
        )

        self.assertEqual(manifest["split_config"]["mode"], "contiguous_blocks")
        self.assertEqual(len(set(segment_groups.values())), 20)
        self.assertEqual(manifest["split_config"]["block_size_characters"], 200)
        self.assertEqual(len(manifest["excluded_groups"]), 4)
        reviewed = mark_split_manifest_reviewed(manifest)

        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "source.txt"
            source_path.write_text(source_text, encoding="utf-8")
            development_records = materialize_corpus_records(
                source_path, segments, reviewed, "development", encoding="utf-8"
            )
        self.assertTrue(development_records)
        self.assertFalse(
            {record["source_group_id"] for record in development_records}
            & {item["source_group_id"] for item in manifest["excluded_groups"]}
        )

    def test_auto_split_does_not_treat_unsectioned_paragraphs_as_sections(self) -> None:
        source_text, segments = make_many_segments(count=40)
        orphan_text = "unsectioned ending"
        start = len(source_text)
        source_text += orphan_text + "\n"
        segments.append(
            {
                "segment_id": "orphan-paragraph",
                "segment_type": "paragraph",
                "parent_id": None,
                "text": orphan_text,
                "source_ref": {
                    "start_offset": start,
                    "end_offset": start + len(orphan_text),
                },
            }
        )

        manifest, _ = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256=hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
            block_size_characters=400,
        )

        self.assertEqual(manifest["split_config"]["mode"], "contiguous_blocks")

    def test_contiguous_overrides_must_preserve_split_order(self) -> None:
        _, segments = make_many_segments(count=40)
        manifest, segment_groups = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256="a" * 64,
        )
        first_train_group = manifest["assignments"]["train"][0]
        with self.assertRaisesRegex(ValueError, "preserve contiguous split order"):
            apply_split_group_overrides(
                manifest,
                segments,
                segment_groups,
                {first_train_group: "sealed_test"},
            )

    def test_split_review_reports_purged_group_ranges(self) -> None:
        _, segments = make_many_segments(count=40)
        manifest, segment_groups = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256="a" * 64,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = Path(temp_dir) / "split.json"
            _write_manifest_outputs(manifest, segments, segment_groups, manifest_path)
            review = json.loads(manifest_path.with_name("split.review.json").read_text())

        self.assertEqual(review["excluded_summary"]["group_count"], 4)
        excluded = [group for group in review["groups"] if group["split"] == "excluded"]
        self.assertEqual(len(excluded), 4)
        self.assertTrue(all(group["source_start_offset"] < group["source_end_offset"] for group in excluded))
        self.assertTrue(all(group["line_start"] == group["line_end"] for group in excluded))

    def test_split_review_flags_tiny_source_groups_without_removing_them(self) -> None:
        _, segments = make_segments()
        first_paragraph = next(
            segment for segment in segments if segment.get("segment_type") == "paragraph"
        )
        first_paragraph["text"] = ""
        manifest, segment_groups = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256="a" * 64,
            split_mode="balanced_groups",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = Path(temp_dir) / "split.json"
            _write_manifest_outputs(manifest, segments, segment_groups, manifest_path)
            review = json.loads(manifest_path.with_name("split.review.json").read_text())

        small_ids = {item["source_group_id"] for item in review["small_group_review"]["groups"]}
        self.assertIn(segment_groups[first_paragraph["segment_id"]], small_ids)
        self.assertTrue(any("residual or misgrouped sections" in warning for warning in review["review_warnings"]))
        self.assertIn(
            segment_groups[first_paragraph["segment_id"]],
            set().union(*map(set, manifest["assignments"].values())),
        )

    def test_split_manifest_is_hash_bound_draft_until_reviewed_and_schema_valid(self) -> None:
        source_text, segments = make_many_segments(count=40)
        source_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
        manifest, _ = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256=source_hash,
        )
        self.assertEqual(manifest["review_status"], "draft")
        schema = json.loads((ROOT / "schemas/evaluation-split-manifest.schema.json").read_text())
        Draft202012Validator(schema).validate(manifest)
        errors, _ = validate_split_manifest(manifest)
        self.assertEqual(errors, [])
        malformed_manifest = copy.deepcopy(manifest)
        malformed_manifest["split_config"]["mode"] = []
        errors, _ = validate_split_manifest(malformed_manifest)
        self.assertTrue(any("split_config.mode is unsupported" in error for error in errors))

        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "source.txt"
            source_path.write_text(source_text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "still a draft"):
                materialize_corpus_records(
                    source_path,
                    segments,
                    manifest,
                    "train",
                    encoding="utf-8",
                )

            reviewed = mark_split_manifest_reviewed(
                manifest, reviewed_at="2026-12-18T12:00:00Z"
            )
            self.assertEqual(reviewed["review_status"], "reviewed")
            self.assertEqual(reviewed["reviewed_at"], "2026-12-18T12:00:00Z")
            Draft202012Validator(schema).validate(reviewed)
            train_records = materialize_corpus_records(
                source_path,
                segments,
                reviewed,
                "train",
                encoding="utf-8",
            )
            self.assertTrue(train_records)

            changed_segments = copy.deepcopy(segments)
            next(item for item in changed_segments if item["segment_type"] == "paragraph")["text"] = "changed"
            with self.assertRaisesRegex(ValueError, "segment index SHA-256"):
                materialize_corpus_records(
                    source_path,
                    changed_segments,
                    reviewed,
                    "train",
                    encoding="utf-8",
                )

    def test_review_cli_freezes_only_after_confirmation_and_preserves_the_draft(self) -> None:
        _, segments = make_many_segments(count=40)
        draft, segment_groups = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256="a" * 64,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            draft_path = Path(temp_dir) / "draft.json"
            reviewed_path = Path(temp_dir) / "reviewed.json"
            _write_manifest_outputs(draft, segments, segment_groups, draft_path)
            with patch("builtins.input", return_value="REVIEWED"):
                status = review_main([str(draft_path), "--output", str(reviewed_path)])

            self.assertEqual(status, 0)
            self.assertEqual(json.loads(draft_path.read_text())["review_status"], "draft")
            reviewed = json.loads(reviewed_path.read_text())
            self.assertEqual(reviewed["review_status"], "reviewed")
            self.assertEqual(reviewed["manifest_id"], draft["manifest_id"])

    def test_generic_text_to_reviewed_split_to_materialized_records(self) -> None:
        source_text = "\n".join(
            line
            for number in range(1, 21)
            for line in (f"第{number}章", f"这是第{number}章的正文段落。")
        ) + "\n"
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "literary-work.txt"
            source_path.write_text(source_text, encoding="utf-8")
            audit_report, segments = segment_corpus(
                source_path,
                encoding="utf-8",
                dataset_name="fictional-work",
                paragraph_mode="line",
            )
            self.assertEqual(audit_report["heading_count"], 20)
            manifest, segment_groups = build_split_manifest(
                segments,
                dataset_id="fictional-work",
                source_corpus_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(manifest["review_status"], "draft")
            reviewed = mark_split_manifest_reviewed(manifest)
            outputs = {
                split: materialize_corpus_records(
                    source_path,
                    segments,
                    reviewed,
                    split,
                    encoding="utf-8",
                )
                for split in ("train", "development", "sealed_test")
            }
            group_sets = {
                split: {record["source_group_id"] for record in records}
                for split, records in outputs.items()
            }

        self.assertEqual(
            sum(len(groups) for groups in group_sets.values())
            + len(manifest["excluded_groups"]),
            len(set(segment_groups.values())),
        )
        self.assertFalse(group_sets["train"] & group_sets["development"])
        self.assertFalse(group_sets["train"] & group_sets["sealed_test"])
        self.assertFalse(group_sets["development"] & group_sets["sealed_test"])
        self.assertTrue(all(record["text"].endswith("。") for rows in outputs.values() for record in rows))

    def test_split_balances_by_group_character_weight_without_splitting_groups(self) -> None:
        _, segments = make_segments()
        paragraph_sizes = [100, 40, 35, 25]
        paragraph_index = 0
        for segment in segments:
            if segment.get("segment_type") == "paragraph":
                segment["text"] = "x" * paragraph_sizes[paragraph_index]
                paragraph_index += 1

        manifest, segment_to_group = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256="a" * 64,
            split_mode="balanced_groups",
            train_fraction=0.6,
            development_fraction=0.2,
            sealed_test_fraction=0.2,
            seed=4,
        )

        self.assertIn("chapter-1", manifest["assignments"]["train"])
        self.assertEqual(set(segment_to_group.values()), {f"chapter-{n}" for n in range(1, 5)})
        self.assertEqual(sum(len(groups) for groups in manifest["assignments"].values()), 4)

    def test_split_review_inventory_reports_group_and_character_balance(self) -> None:
        _, segments = make_segments()
        manifest, segment_groups = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256="a" * 64,
            split_mode="balanced_groups",
            train_fraction=0.5,
            development_fraction=0.25,
            sealed_test_fraction=0.25,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = Path(temp_dir) / "split.json"
            _write_manifest_outputs(manifest, segments, segment_groups, manifest_path)
            review = json.loads(manifest_path.with_name("split.review.json").read_text())

        self.assertEqual(set(review["split_summary"]), {"train", "development", "sealed_test"})
        self.assertEqual(
            sum(item["group_count"] for item in review["split_summary"].values()), 4
        )
        self.assertEqual(
            sum(item["character_count"] for item in review["split_summary"].values()),
            sum(len(segment["text"]) for segment in segments if segment["segment_type"] == "paragraph"),
        )
        self.assertEqual(len(review["review_warnings"]), 3)
        self.assertTrue(any("development has only 1" in item for item in review["review_warnings"]))

    def test_split_review_warns_when_a_split_has_too_few_independent_groups(self) -> None:
        _, segments = make_segments()
        manifest, segment_groups = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256="a" * 64,
            split_mode="balanced_groups",
            train_fraction=0.5,
            development_fraction=0.25,
            sealed_test_fraction=0.25,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = Path(temp_dir) / "split.json"
            _write_manifest_outputs(manifest, segments, segment_groups, manifest_path)
            review = json.loads(manifest_path.with_name("split.review.json").read_text())

        self.assertTrue(any("development has only 1" in warning for warning in review["review_warnings"]))

    def test_group_overrides_update_assignments_and_train_segment_allowlist(self) -> None:
        _, segments = make_segments()
        manifest, segment_groups = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256="a" * 64,
            split_mode="balanced_groups",
            train_fraction=0.5,
            development_fraction=0.25,
            sealed_test_fraction=0.25,
        )
        train_group = manifest["assignments"]["train"][0]
        train_segments = {
            segment_id
            for segment_id, group_id in segment_groups.items()
            if group_id == train_group
        }

        reviewed_manifest = mark_split_manifest_reviewed(manifest)
        updated = apply_split_group_overrides(
            reviewed_manifest,
            segments,
            segment_groups,
            {train_group: "development"},
        )

        self.assertIn(train_group, updated["assignments"]["development"])
        self.assertTrue(train_segments.isdisjoint(updated["train_segment_ids"]))
        moved_paragraph = next(
            segment_id for segment_id, group_id in segment_groups.items() if group_id == train_group
        )
        moved_sentence = moved_paragraph.replace("paragraph-", "sentence-", 1)
        self.assertNotIn(moved_sentence, updated["train_segment_ids"])
        self.assertIn("manual source-group overrides applied", updated["split_method"])
        self.assertNotEqual(updated["manifest_id"], manifest["manifest_id"])
        self.assertEqual(updated["review_status"], "draft")
        self.assertNotIn("reviewed_at", updated)
        self.assertEqual(manifest["assignments"]["train"][0], train_group)

    def test_group_overrides_reject_unknown_groups_invalid_splits_and_empty_split(self) -> None:
        _, segments = make_segments()
        manifest, segment_groups = build_split_manifest(
            segments,
            dataset_id="fixture",
            source_corpus_sha256="a" * 64,
            split_mode="balanced_groups",
            train_fraction=0.5,
            development_fraction=0.25,
            sealed_test_fraction=0.25,
        )
        with self.assertRaisesRegex(ValueError, "unknown groups"):
            apply_split_group_overrides(
                manifest,
                segments,
                segment_groups,
                {"missing": "train"},
            )
        with self.assertRaisesRegex(ValueError, "must target"):
            apply_split_group_overrides(
                manifest,
                segments,
                segment_groups,
                {manifest["assignments"]["train"][0]: "validation"},
            )
        with self.assertRaisesRegex(ValueError, "at least one group"):
            apply_split_group_overrides(
                manifest,
                segments,
                segment_groups,
                {group: "development" for group in manifest["assignments"]["train"]},
            )

    def test_materialization_checks_hash_offsets_and_split_membership(self) -> None:
        source_text, segments = make_segments()
        manifest = {
            "schema_version": "1.0",
            "manifest_id": "fixture-split",
            "dataset_id": "fixture",
            "source_corpus_sha256": hashlib.sha256(source_text.encode()).hexdigest(),
            "split_method": "fixture assignments",
            "train_segment_ids": ["paragraph-1", "paragraph-2"],
            "assignments": {
                "train": ["chapter-1", "chapter-2"],
                "development": ["chapter-3"],
                "sealed_test": ["chapter-4"],
            },
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "source.txt"
            source_path.write_text(source_text, encoding="utf-8")
            records = materialize_corpus_records(source_path, segments, manifest, "train")
            self.assertEqual([record["text"] for record in records], ["alpha", "beta"])
            self.assertTrue(all(record["data_split"] == "train" for record in records))
            by_split = {
                split: materialize_corpus_records(source_path, segments, manifest, split)
                for split in ("train", "development", "sealed_test")
            }
            group_sets = {
                split: {record["source_group_id"] for record in split_records}
                for split, split_records in by_split.items()
            }
            self.assertFalse(group_sets["train"] & group_sets["development"])
            self.assertFalse(group_sets["train"] & group_sets["sealed_test"])
            self.assertEqual(
                {record["text"] for record in by_split["development"]}, {"gamma"}
            )
            self.assertEqual(
                {record["text"] for record in by_split["sealed_test"]}, {"delta"}
            )
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                materialize_corpus_records(source_path, segments, {**manifest, "source_corpus_sha256": "b" * 64}, "train")

    def test_cpt_blocks_append_eos_and_never_cross_source_groups(self) -> None:
        blocks, stats = build_cpt_blocks(
            [
                {"text": "abcde", "source_group_id": "chapter-a", "data_split": "train"},
                {"text": "xya", "source_group_id": "chapter-b", "data_split": "train"},
            ],
            CharacterTokenizer(),
            max_seq_length=4,
            required_split="train",
        )
        self.assertEqual([block["source_group_id"] for block in blocks], ["chapter-a", "chapter-b"])
        self.assertEqual(blocks[0]["input_ids"], [ord("a"), ord("b"), ord("c"), ord("d")])
        self.assertEqual(blocks[1]["input_ids"], [ord("x"), ord("y"), ord("a"), 0])
        self.assertEqual(blocks[1]["labels"], blocks[1]["input_ids"])
        self.assertEqual(stats["token_count_with_eos"], 10)
        self.assertEqual(stats["discarded_tail_tokens"], 2)

    def test_cpt_blocks_reject_fractional_sequence_lengths(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_seq_length"):
            build_cpt_blocks(
                [{"text": "text", "source_group_id": "chapter-a", "data_split": "train"}],
                CharacterTokenizer(),
                max_seq_length=2.5,
                required_split="train",
            )

    def _accepted_sft_example(self) -> dict:
        examples = [json.loads(line) for line in TRAINING_EXAMPLES.read_text(encoding="utf-8").splitlines()]
        example = copy.deepcopy(examples[1])
        example["quality_control"]["status"] = "accepted"
        example["quality_control"]["checks"] = [
            {"name": "human_audit", "status": "pass", "reviewer": "reviewer"}
        ]
        example["quality_control"]["decision_reasons"] = ["reviewed for test"]
        example["source_group_ids"] = ["group-train"]
        return example

    def test_sft_masks_user_prompt_and_supervises_multiple_assistant_turns(self) -> None:
        example = self._accepted_sft_example()
        example["format"] = "multi_turn_dialogue"
        example["payload"] = {
            "messages": [
                {"role": "user", "content": "question one"},
                {"role": "assistant", "content": "answer one"},
                {"role": "user", "content": "question two"},
                {"role": "assistant", "content": "answer two"},
            ]
        }
        records, stats = build_sft_examples([example], CharacterTokenizer(), split_manifest(), 1024)
        record = records[0]
        first_target_start = len(
            CharacterTokenizer().apply_chat_template(
                [{"role": "user", "content": "question one"}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        first_target_end = len(
            CharacterTokenizer().apply_chat_template(
                example["payload"]["messages"][:2],
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        second_target_start = len(
            CharacterTokenizer().apply_chat_template(
                example["payload"]["messages"][:3],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        self.assertTrue(all(label == -100 for label in record["labels"][:first_target_start]))
        self.assertTrue(all(label != -100 for label in record["labels"][first_target_start:first_target_end]))
        self.assertTrue(all(label == -100 for label in record["labels"][first_target_end:second_target_start]))
        self.assertTrue(all(label != -100 for label in record["labels"][second_target_start:]))
        self.assertGreater(second_target_start, first_target_start)
        self.assertEqual(stats["supervised_token_count"], sum(label != -100 for label in record["labels"]))

    def test_sft_overlength_trims_masked_context_without_truncating_answer(self) -> None:
        example = self._accepted_sft_example()
        target = example["payload"]["target"]
        example["payload"]["prompt"] = "long context " * 40
        tokenizer = CharacterTokenizer()
        messages = [
            {"role": "user", "content": example["payload"]["prompt"]},
            {"role": "assistant", "content": target},
        ]
        target_prefix = tokenizer.apply_chat_template(
            messages[:1], tokenize=True, add_generation_prompt=True
        )
        full_prefix = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False
        )
        target_tokens = full_prefix[len(target_prefix):]

        records, _ = build_sft_examples([example], tokenizer, split_manifest(), 240)
        record = records[0]
        supervised = [token for token, label in zip(record["input_ids"], record["labels"]) if label != -100]
        self.assertEqual(supervised, target_tokens)
        self.assertEqual(len(record["input_ids"]), 240)
        self.assertEqual(record["labels"][0], -100)
        self.assertLess(sum(label == -100 for label in record["labels"]), len(target_prefix))

    def test_sft_rejects_accepted_formats_without_a_rendering_rule(self) -> None:
        example = self._accepted_sft_example()
        example["format"] = "completion"
        example["payload"] = {"prefix": "A beginning", "continuation": "A continuation"}
        with self.assertRaisesRegex(ValueError, "unsupported format 'completion'"):
            build_sft_examples([example], CharacterTokenizer(), split_manifest(), 1024)


if __name__ == "__main__":
    unittest.main()
