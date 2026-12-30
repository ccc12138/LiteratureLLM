from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from literature_llm.cpt_qlora import (
    CPTConfig,
    SFTConfig,
    TokenBlockDataset,
    _checkpoint_resume_manifest,
    _load_completed_cpt_run,
    directory_sha256,
    discover_lora_target_modules,
    prepare_cpt_datasets,
    prepare_sft_datasets,
)

ROOT = Path(__file__).parents[1]


class CharacterTokenizer:
    eos_token_id = 0
    pad_token_id = 0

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


class CompactChatTokenizer(CharacterTokenizer):
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> list[int]:
        tokens = []
        for message in messages:
            role_id = {"user": 1, "assistant": 2, "system": 3}[message["role"]]
            tokens.extend((role_id, len(message["content"]), 9))
        if add_generation_prompt:
            tokens.append(2)
        return tokens


def create_corpus_files(directory: Path) -> tuple[Path, Path, Path, dict]:
    corpus = directory / "source.txt"
    segments_path = directory / "segments.jsonl"
    manifest_path = directory / "split.json"
    paragraphs = ["train material", "development material", "sealed material"]
    corpus.write_text("\n".join(paragraphs), encoding="utf-8")
    segments = []
    offset = 0
    group_ids = ["chapter-train", "chapter-development", "chapter-sealed"]
    for index, (group_id, paragraph) in enumerate(zip(group_ids, paragraphs, strict=True)):
        segments.append(
            {
                "segment_id": group_id,
                "segment_type": "section",
                "level": 2,
                "title": group_id,
                "parent_id": None,
            }
        )
        segments.append(
            {
                "segment_id": f"paragraph-{index}",
                "segment_type": "paragraph",
                "parent_id": group_id,
                "source_ref": {
                    "start_offset": offset,
                    "end_offset": offset + len(paragraph),
                },
                "text": paragraph,
            }
        )
        offset += len(paragraph) + 1
    segments_path.write_text(
        "".join(json.dumps(segment, ensure_ascii=False) + "\n" for segment in segments),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "1.0",
        "manifest_id": "fixture-split",
        "dataset_id": "fixture",
        "source_corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "split_method": "fixture groups",
        "train_segment_ids": ["paragraph-0"],
        "assignments": {
            "train": [group_ids[0]],
            "development": [group_ids[1]],
            "sealed_test": [group_ids[2]],
        },
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return corpus, segments_path, manifest_path, manifest


def make_config(directory: Path, corpus: Path, segments: Path, manifest: Path) -> CPTConfig:
    return CPTConfig(
        source_corpus=corpus,
        segments_file=segments,
        split_manifest=manifest,
        output_dir=directory / "run",
        dataset_id="fixture",
        model_id="test/model",
        model_license="test-only",
        max_seq_length=4,
    )


def add_review_workflow_fields(manifest: dict, segments: list[dict]) -> dict:
    """Upgrade the legacy fixture manifest to the current reviewed-split contract."""
    updated = copy.deepcopy(manifest)
    canonical = json.dumps(
        segments,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    updated.update(
        {
            "segments_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "review_status": "draft",
            "split_config": {
                "mode": "balanced_groups",
                "grouping_level": 2,
                "embargo_groups": 0,
                "seed": 17,
                "train_fraction": 0.8,
                "development_fraction": 0.1,
                "sealed_test_fraction": 0.1,
            },
        }
    )
    return updated


class CptQloraPreparationTests(unittest.TestCase):
    def test_cpt_materializes_train_and_development_but_not_sealed_test(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            corpus, segments, manifest, _ = create_corpus_files(directory)
            segments_jsonl = segments.read_text(encoding="utf-8").splitlines()
            sealed = json.loads(segments_jsonl[-1])
            sealed["source_ref"]["end_offset"] = 10**6
            segments_jsonl[-1] = json.dumps(sealed)
            segments.write_text("\n".join(segments_jsonl) + "\n", encoding="utf-8")
            config = make_config(directory, corpus, segments, manifest)

            train, development, report = prepare_cpt_datasets(config, CharacterTokenizer())

            self.assertIsInstance(train, TokenBlockDataset)
            self.assertIsInstance(development, TokenBlockDataset)
            self.assertEqual(report["train_source_groups"], ["chapter-train"])
            self.assertEqual(report["development_source_groups"], ["chapter-development"])
            self.assertEqual(len(train), 3)
            self.assertEqual(len(development), 5)

    def test_cpt_rejects_draft_review_workflow_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            corpus, segments_path, manifest_path, manifest = create_corpus_files(directory)
            segments = [json.loads(line) for line in segments_path.read_text().splitlines()]
            draft = add_review_workflow_fields(manifest, segments)
            manifest_path.write_text(json.dumps(draft), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "still a draft"):
                prepare_cpt_datasets(
                    make_config(directory, corpus, segments_path, manifest_path),
                    CharacterTokenizer(),
                )

    def test_cpt_rejects_reviewed_manifest_when_segment_index_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            corpus, segments_path, manifest_path, manifest = create_corpus_files(directory)
            segments = [json.loads(line) for line in segments_path.read_text().splitlines()]
            reviewed = add_review_workflow_fields(manifest, segments)
            reviewed["review_status"] = "reviewed"
            reviewed["reviewed_at"] = "2026-12-18T12:00:00Z"
            manifest_path.write_text(json.dumps(reviewed), encoding="utf-8")
            segments[1]["text"] = "changed after review"
            segments_path.write_text(
                "".join(json.dumps(segment) + "\n" for segment in segments),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "segment index SHA-256"):
                prepare_cpt_datasets(
                    make_config(directory, corpus, segments_path, manifest_path),
                    CharacterTokenizer(),
                )

    def test_sft_rejects_draft_review_workflow_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            corpus, segments_path, manifest_path, manifest = create_corpus_files(directory)
            segments = [json.loads(line) for line in segments_path.read_text().splitlines()]
            draft = add_review_workflow_fields(manifest, segments)
            manifest_path.write_text(json.dumps(draft), encoding="utf-8")
            examples_path = directory / "sft.jsonl"
            examples_path.write_text("", encoding="utf-8")
            config = SFTConfig(
                **{
                    **make_config(directory, corpus, segments_path, manifest_path).__dict__,
                    "sft_examples_file": examples_path,
                    "cpt_adapter_dir": directory / "cpt-adapter",
                }
            )

            with self.assertRaisesRegex(ValueError, "still a draft"):
                prepare_sft_datasets(config, CompactChatTokenizer())

    def test_sft_uses_accepted_train_examples_and_heldout_corpus_only_for_eval(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            corpus, segments, manifest_path, _manifest = create_corpus_files(directory)
            example = json.loads(
                (ROOT / "examples/training-data/training-examples.example.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[1]
            )
            example["quality_control"] = {
                "status": "accepted",
                "checks": [{"name": "human_review", "status": "pass"}],
                "decision_reasons": ["reviewed fixture"],
            }
            example["source_group_ids"] = ["chapter-train"]
            examples_path = directory / "sft.jsonl"
            examples_path.write_text(json.dumps(example) + "\n", encoding="utf-8")
            config = SFTConfig(
                **{
                    **make_config(directory, corpus, segments, manifest_path).__dict__,
                    "sft_examples_file": examples_path,
                    "cpt_adapter_dir": directory / "cpt-adapter",
                }
            )

            tokenizer = CompactChatTokenizer()
            train, development, report = prepare_sft_datasets(config, tokenizer)

            self.assertEqual(len(train), 1)
            expected_ids = tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": example["payload"]["prompt"]},
                    {"role": "assistant", "content": example["payload"]["target"]},
                ],
                tokenize=True,
                add_generation_prompt=False,
            )
            self.assertEqual(train[0]["input_ids"], expected_ids[-4:])
            self.assertEqual(report["accepted_sft_source_groups"], ["chapter-train"])
            self.assertEqual(report["development_source_groups"], ["chapter-development"])
            self.assertEqual(len(development), 5)

    def test_sft_examples_from_development_groups_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            corpus, segments, manifest_path, _manifest = create_corpus_files(directory)
            example = json.loads(
                (ROOT / "examples/training-data/training-examples.example.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[1]
            )
            example["quality_control"]["status"] = "accepted"
            example["quality_control"]["checks"] = [
                {"name": "human_review", "status": "pass"}
            ]
            example["quality_control"]["decision_reasons"] = ["reviewed fixture"]
            example["source_group_ids"] = ["chapter-development"]
            examples_path = directory / "sft.jsonl"
            examples_path.write_text(json.dumps(example) + "\n", encoding="utf-8")
            config = SFTConfig(
                **{
                    **make_config(directory, corpus, segments, manifest_path).__dict__,
                    "sft_examples_file": examples_path,
                    "cpt_adapter_dir": directory / "cpt-adapter",
                }
            )

            with self.assertRaisesRegex(ValueError, "not allowed"):
                prepare_sft_datasets(config, CharacterTokenizer())

    def test_lora_target_detection_returns_only_existing_requested_modules(self) -> None:
        class FakeModel:
            def named_modules(self):
                return [("", object()), ("layer.q_proj", object()), ("layer.v_proj", object())]

        self.assertEqual(
            discover_lora_target_modules(FakeModel(), ("q_proj", "k_proj", "v_proj")),
            ["q_proj", "v_proj"],
        )


class CheckpointResumeTests(unittest.TestCase):
    def test_sft_pins_base_model_revision_from_completed_cpt_run(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            adapter_dir = directory / "cpt" / "adapter"
            adapter_dir.mkdir(parents=True)
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            cpt_manifest = {
                "run_id": "fixture-cpt",
                "status": "completed",
                "training_objective": "causal_lm_continued_pretraining",
                "model": {
                    "model_id": "test/model",
                    "resolved_revision": "abc123",
                },
            }
            (adapter_dir.parent / "run-manifest.json").write_text(
                json.dumps(cpt_manifest), encoding="utf-8"
            )
            config = SFTConfig(
                source_corpus=directory / "source.txt",
                segments_file=directory / "segments.jsonl",
                split_manifest=directory / "split.json",
                output_dir=directory / "sft",
                dataset_id="fixture",
                model_id="test/model",
                model_license="test-only",
                sft_examples_file=directory / "sft.jsonl",
                cpt_adapter_dir=adapter_dir,
            )

            manifest, revision, manifest_path = _load_completed_cpt_run(config)

            self.assertEqual(manifest["run_id"], "fixture-cpt")
            self.assertEqual(revision, "abc123")
            self.assertEqual(manifest_path, adapter_dir.parent / "run-manifest.json")
            with self.assertRaisesRegex(ValueError, "resolved revision"):
                _load_completed_cpt_run(
                    SFTConfig(
                        **{
                            **config.__dict__,
                            "model_revision": "different-revision",
                        }
                    )
                )

    def test_adapter_fingerprint_ignores_resume_checkpoint_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            adapter_dir = Path(temp_dir) / "adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("config", encoding="utf-8")
            initial_digest = directory_sha256(adapter_dir)
            checkpoint_dir = adapter_dir / "checkpoint-100"
            checkpoint_dir.mkdir()
            (checkpoint_dir / "optimizer.pt").write_bytes(b"large training state")

            self.assertEqual(directory_sha256(adapter_dir), initial_digest)

    def test_resume_requires_matching_provenance_and_preserves_run_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "run"
            adapter_dir = output_dir / "adapter"
            checkpoint = adapter_dir / "checkpoint-100"
            checkpoint.mkdir(parents=True)
            (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
            (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
            manifest_path = output_dir / "run-manifest.json"
            previous = {
                "run_id": "fixture-run",
                "status": "training",
                "started_at": "2026-01-01T00:00:00+00:00",
                "training_objective": "causal_lm_continued_pretraining",
                "model": {
                    "model_id": "test/model",
                    "requested_revision": None,
                    "license_declared_by_user": "test-only",
                    "resolved_revision": "abc123",
                },
                "data_provenance": {"source_corpus_sha256": "a" * 64},
                "configuration": {"learning_rate": 0.0002, "resume_from_checkpoint": None},
                "resume_count": 0,
            }
            manifest_path.write_text(json.dumps(previous), encoding="utf-8")
            current = copy.deepcopy(previous)
            current["status"] = "preparing"
            current["configuration"]["resume_from_checkpoint"] = str(checkpoint)

            resumed = _checkpoint_resume_manifest(
                output_dir,
                manifest_path,
                current,
                checkpoint,
            )

            self.assertEqual(resumed["run_id"], "fixture-run")
            self.assertEqual(resumed["resume_count"], 1)
            self.assertEqual(resumed["resume_checkpoint_relative"], "checkpoint-100")

    def test_sft_requires_completed_cpt_and_uses_its_resolved_revision(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            corpus, segments, split_manifest, _ = create_corpus_files(directory)
            adapter_dir = directory / "cpt-run" / "adapter"
            adapter_dir.mkdir(parents=True)
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            run_manifest = {
                "status": "completed",
                "training_objective": "causal_lm_continued_pretraining",
                "model": {
                    "model_id": "test/model",
                    "resolved_revision": "immutable-commit",
                },
            }
            (adapter_dir.parent / "run-manifest.json").write_text(
                json.dumps(run_manifest), encoding="utf-8"
            )
            config = SFTConfig(
                **{
                    **make_config(directory, corpus, segments, split_manifest).__dict__,
                    "sft_examples_file": directory / "sft.jsonl",
                    "cpt_adapter_dir": adapter_dir,
                }
            )

            loaded_manifest, revision, manifest_path = _load_completed_cpt_run(config)

            self.assertEqual(loaded_manifest["status"], "completed")
            self.assertEqual(revision, "immutable-commit")
            self.assertEqual(manifest_path, adapter_dir.parent / "run-manifest.json")

            changed_config = SFTConfig(
                **{
                    **config.__dict__,
                    "model_revision": "different-commit",
                }
            )
            with self.assertRaisesRegex(ValueError, "resolved revision"):
                _load_completed_cpt_run(changed_config)

    def test_resume_rejects_changed_data_provenance_and_outside_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "run"
            checkpoint = output_dir / "adapter" / "checkpoint-10"
            checkpoint.mkdir(parents=True)
            (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
            (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
            manifest_path = output_dir / "run-manifest.json"
            metadata = {
                "run_id": "fixture-run",
                "status": "training",
                "training_objective": "causal_lm_continued_pretraining",
                "model": {"model_id": "test/model"},
                "data_provenance": {"source": "a"},
                "configuration": {"learning_rate": 1},
            }
            manifest_path.write_text(json.dumps(metadata), encoding="utf-8")
            current = copy.deepcopy(metadata)
            current["data_provenance"]["source"] = "b"
            with self.assertRaisesRegex(ValueError, "provenance"):
                _checkpoint_resume_manifest(output_dir, manifest_path, current, checkpoint)

            outside = Path(temp_dir) / "outside-checkpoint"
            outside.mkdir()
            with self.assertRaisesRegex(ValueError, "inside output_dir"):
                _checkpoint_resume_manifest(output_dir, manifest_path, metadata, outside)


if __name__ == "__main__":
    unittest.main()
