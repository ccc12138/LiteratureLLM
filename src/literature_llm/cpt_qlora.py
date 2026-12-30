from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset_splits import reviewed_manifest_error, validate_split_manifest
from .training_pipeline import (
    build_cpt_blocks,
    build_sft_examples,
    load_jsonl,
    manifest_fingerprint,
    materialize_corpus_records,
    segment_index_fingerprint,
    source_corpus_fingerprint,
)

DEFAULT_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class CPTConfig:
    source_corpus: Path
    segments_file: Path
    split_manifest: Path
    output_dir: Path
    dataset_id: str
    model_id: str
    model_license: str
    encoding: str = "utf-8-sig"
    grouping_level: int = 2
    model_revision: str | None = None
    max_seq_length: int = 1024
    train_batch_size: int = 1
    eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_train_epochs: float = 1.0
    max_steps: int = -1
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    seed: int = 17
    logging_steps: int = 10
    save_steps: int = 100
    save_total_limit: int = 2
    resume_from_checkpoint: Path | None = None


@dataclass(frozen=True, kw_only=True)
class SFTConfig(CPTConfig):
    sft_examples_file: Path
    cpt_adapter_dir: Path
    learning_rate: float = 5e-5


class TokenBlockDataset:
    def __init__(self, blocks: list[dict[str, Any]]) -> None:
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, index: int) -> dict[str, Any]:
        block = self.blocks[index]
        return {
            "input_ids": block["input_ids"],
            "attention_mask": block["attention_mask"],
            "labels": block["labels"],
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    files = (
        item
        for item in path.rglob("*")
        if item.is_file()
        and not any(part.startswith("checkpoint-") for part in item.relative_to(path).parts)
    )
    for file_path in sorted(files):
        digest.update(file_path.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256(file_path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def prepare_cpt_datasets(
    config: CPTConfig, tokenizer: Any
) -> tuple[TokenBlockDataset, TokenBlockDataset, dict[str, Any]]:
    segments = load_jsonl(config.segments_file)
    manifest = json.loads(config.split_manifest.read_text(encoding="utf-8"))
    train_records = materialize_corpus_records(
        config.source_corpus,
        segments,
        manifest,
        split="train",
        encoding=config.encoding,
        grouping_level=config.grouping_level,
    )
    development_records = materialize_corpus_records(
        config.source_corpus,
        segments,
        manifest,
        split="development",
        encoding=config.encoding,
        grouping_level=config.grouping_level,
    )
    train_blocks, train_stats = build_cpt_blocks(
        train_records,
        tokenizer,
        max_seq_length=config.max_seq_length,
        required_split="train",
    )
    development_blocks, development_stats = build_cpt_blocks(
        development_records,
        tokenizer,
        max_seq_length=config.max_seq_length,
        required_split="development",
    )
    report = {
        "train": train_stats,
        "development": development_stats,
        "train_source_groups": sorted(
            {record["source_group_id"] for record in train_records}
        ),
        "development_source_groups": sorted(
            {record["source_group_id"] for record in development_records}
        ),
    }
    return TokenBlockDataset(train_blocks), TokenBlockDataset(development_blocks), report


def prepare_sft_datasets(
    config: SFTConfig, tokenizer: Any
) -> tuple[TokenBlockDataset, TokenBlockDataset, dict[str, Any]]:
    manifest = json.loads(config.split_manifest.read_text(encoding="utf-8"))
    examples = load_jsonl(config.sft_examples_file)
    accepted_examples, sft_stats = build_sft_examples(
        examples,
        tokenizer,
        manifest,
        max_seq_length=config.max_seq_length,
    )
    segments = load_jsonl(config.segments_file)
    development_records = materialize_corpus_records(
        config.source_corpus,
        segments,
        manifest,
        split="development",
        encoding=config.encoding,
        grouping_level=config.grouping_level,
    )
    development_blocks, development_stats = build_cpt_blocks(
        development_records,
        tokenizer,
        max_seq_length=config.max_seq_length,
        required_split="development",
    )
    accepted_group_ids = sorted(
        {group_id for record in accepted_examples for group_id in record["source_group_ids"]}
    )
    development_group_ids = sorted(
        {record["source_group_id"] for record in development_records}
    )
    if set(accepted_group_ids) & set(development_group_ids):
        raise ValueError("SFT training source groups overlap with development corpus groups")
    report = {
        "sft": sft_stats,
        "development": development_stats,
        "accepted_sft_source_groups": accepted_group_ids,
        "development_source_groups": development_group_ids,
    }
    return TokenBlockDataset(accepted_examples), TokenBlockDataset(development_blocks), report


def detect_runtime(torch_module: Any) -> dict[str, Any]:
    runtime: dict[str, Any] = {
        "torch_version": torch_module.__version__,
        "cuda_version": torch_module.version.cuda,
        "cuda_available": bool(torch_module.cuda.is_available()),
        "gpu_name": None,
        "gpu_memory_bytes": None,
        "compute_capability": None,
        "bfloat16_supported": False,
    }
    if runtime["cuda_available"]:
        device_index = torch_module.cuda.current_device()
        properties = torch_module.cuda.get_device_properties(device_index)
        runtime.update(
            {
                "gpu_name": properties.name,
                "gpu_memory_bytes": properties.total_memory,
                "compute_capability": [properties.major, properties.minor],
                "bfloat16_supported": bool(torch_module.cuda.is_bf16_supported()),
            }
        )
    for package in ("transformers", "peft", "accelerate", "bitsandbytes"):
        try:
            runtime[f"{package}_version"] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            runtime[f"{package}_version"] = None
    return runtime


def discover_lora_target_modules(model: Any, requested: tuple[str, ...]) -> list[str]:
    available = {
        module_name.rsplit(".", 1)[-1]
        for module_name, _module in model.named_modules()
    }
    selected = [name for name in requested if name in available]
    if not selected:
        raise ValueError(
            "none of the requested LoRA target modules exist in this model. "
            "Pass architecture-specific names with --lora-target-modules."
        )
    return selected


def _safe_perplexity(loss: Any) -> float | None:
    if not isinstance(loss, (int, float)) or isinstance(loss, bool) or not math.isfinite(loss):
        return None
    if loss > 700:
        return None
    return math.exp(loss)


def _write_run_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _validate_config(config: CPTConfig) -> None:
    for field_name in ("segments_file", "split_manifest"):
        path = getattr(config, field_name)
        if not path.is_file():
            raise ValueError(f"{field_name} is not a file: {path}")
    if not config.source_corpus.is_file() and not config.source_corpus.is_dir():
        raise ValueError(f"source_corpus is not a file or directory: {config.source_corpus}")
    if not config.dataset_id.strip():
        raise ValueError("dataset_id must be non-empty")
    if not config.model_id.strip():
        raise ValueError("model_id must be non-empty")
    if not config.model_license.strip():
        raise ValueError("model_license must be non-empty and verified by the user")
    if config.grouping_level < 1:
        raise ValueError("grouping_level must be positive")
    if config.max_seq_length < 2:
        raise ValueError("max_seq_length must be at least 2")
    if config.train_batch_size < 1 or config.eval_batch_size < 1:
        raise ValueError("train and evaluation batch sizes must be positive")
    if config.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    if config.num_train_epochs <= 0 or not math.isfinite(config.num_train_epochs):
        raise ValueError("num_train_epochs must be a finite positive number")
    if config.max_steps == 0 or config.max_steps < -1:
        raise ValueError("max_steps must be -1 or a positive integer")
    if config.learning_rate <= 0 or not math.isfinite(config.learning_rate):
        raise ValueError("learning_rate must be a finite positive number")
    if not 0 <= config.warmup_ratio < 1:
        raise ValueError("warmup_ratio must be between 0 inclusive and 1 exclusive")
    if config.weight_decay < 0 or not math.isfinite(config.weight_decay):
        raise ValueError("weight_decay must be finite and non-negative")
    if config.lora_rank < 1 or config.lora_alpha < 1:
        raise ValueError("LoRA rank and alpha must be positive")
    if not 0 <= config.lora_dropout < 1:
        raise ValueError("lora_dropout must be between 0 inclusive and 1 exclusive")
    if not config.lora_target_modules:
        raise ValueError("at least one LoRA target module must be specified")
    if config.seed < 0:
        raise ValueError("seed must be non-negative")
    if config.logging_steps < 1:
        raise ValueError("logging_steps must be positive")
    if config.save_steps < 1:
        raise ValueError("save_steps must be positive")
    if config.save_total_limit < 1:
        raise ValueError("save_total_limit must be positive")


def _preflight_split_manifest(config: CPTConfig) -> dict[str, Any]:
    try:
        manifest = json.loads(config.split_manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read split manifest: {error}") from error
    errors, _ = validate_split_manifest(manifest)
    if errors:
        raise ValueError("invalid split manifest: " + "; ".join(errors))
    review_error = reviewed_manifest_error(manifest)
    if review_error:
        raise ValueError(review_error)
    if manifest.get("dataset_id") != config.dataset_id:
        raise ValueError("split manifest dataset_id does not match training config")
    source_hash = source_corpus_fingerprint(config.source_corpus)
    if manifest.get("source_corpus_sha256") != source_hash:
        raise ValueError("source corpus SHA-256 does not match the split manifest")
    expected_segments_hash = manifest.get("segments_sha256")
    if expected_segments_hash is not None and expected_segments_hash != segment_index_fingerprint(
        load_jsonl(config.segments_file)
    ):
        raise ValueError("segment index SHA-256 does not match the split manifest")
    return manifest


def _checkpoint_resume_manifest(
    output_dir: Path,
    run_manifest_path: Path,
    run_metadata: dict[str, Any],
    checkpoint: Path | None,
) -> dict[str, Any]:
    if checkpoint is None:
        if any(output_dir.iterdir()):
            raise ValueError(f"output_dir must be empty before training: {output_dir}")
        return run_metadata

    checkpoint = checkpoint.resolve()
    adapter_dir = (output_dir / "adapter").resolve()
    if not checkpoint.is_dir() or not checkpoint.is_relative_to(adapter_dir):
        raise ValueError("resume checkpoint must be an existing directory inside output_dir/adapter")
    has_adapter_weights = any(
        (checkpoint / filename).is_file()
        for filename in ("adapter_model.safetensors", "adapter_model.bin")
    )
    if not (checkpoint / "trainer_state.json").is_file() or not has_adapter_weights:
        raise ValueError("resume checkpoint is incomplete or missing Trainer state/adapter weights")
    if not run_manifest_path.is_file():
        raise ValueError("resuming requires the existing run-manifest.json in output_dir")
    previous = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if previous.get("status") == "completed":
        raise ValueError("the previous run is completed and cannot be resumed")
    new_configuration = json.loads(json.dumps(run_metadata["configuration"]))
    previous_configuration = dict(previous.get("configuration", {}))
    new_configuration.pop("resume_from_checkpoint", None)
    previous_configuration.pop("resume_from_checkpoint", None)
    new_configuration.pop("resolved_lora_target_modules", None)
    previous_configuration.pop("resolved_lora_target_modules", None)
    model_identity_fields = (
        "model_id",
        "requested_revision",
        "resolved_revision",
        "license_declared_by_user",
        "cpt_adapter_sha256",
        "cpt_run_id",
    )
    previous_model = previous.get("model", {})
    new_model = run_metadata.get("model", {})
    if (
        any(previous_model.get(key) != new_model.get(key) for key in model_identity_fields)
        or previous.get("data_provenance") != run_metadata["data_provenance"]
        or previous_configuration != new_configuration
    ):
        raise ValueError("resume provenance does not match the existing run manifest")
    if previous.get("training_objective") != run_metadata.get("training_objective"):
        raise ValueError("resume training objective does not match the existing run")
    resumed = previous
    resumed["status"] = "preparing"
    resumed["resumed_at"] = _utc_now()
    resumed["resume_count"] = int(previous.get("resume_count", 0)) + 1
    resumed["resume_checkpoint_relative"] = checkpoint.relative_to(adapter_dir).as_posix()
    resumed["completed_at"] = None
    return resumed


def run_cpt_qlora(config: CPTConfig) -> dict[str, Any]:
    _validate_config(config)
    manifest = _preflight_split_manifest(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    run_manifest_path = config.output_dir / "run-manifest.json"
    run_metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": f"{config.dataset_id}-cpt-qlora-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "status": "preparing",
        "started_at": _utc_now(),
        "completed_at": None,
        "training_objective": "causal_lm_continued_pretraining",
        "model": {
            "model_id": config.model_id,
            "requested_revision": config.model_revision,
            "license_declared_by_user": config.model_license,
            "hub_push_enabled": False,
        },
        "data_provenance": {
            "dataset_id": config.dataset_id,
            "source_corpus_sha256": source_corpus_fingerprint(config.source_corpus),
            "segments_file_sha256": file_sha256(config.segments_file),
            "segments_content_sha256": segment_index_fingerprint(
                load_jsonl(config.segments_file)
            ),
            "split_segments_sha256": manifest.get("segments_sha256"),
            "split_manifest_id": manifest.get("manifest_id"),
            "split_manifest_sha256": manifest_fingerprint(manifest),
            "encoding": config.encoding,
            "grouping_level": config.grouping_level,
            "training_splits_used": ["train"],
            "evaluation_splits_used": ["development"],
        },
        "configuration": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in asdict(config).items()
            if key not in {
                "source_corpus",
                "segments_file",
                "split_manifest",
                "output_dir",
                "resume_from_checkpoint",
            }
        },
        "runtime": {},
        "dataset": {},
        "results": {},
        "artifacts": {
            "adapter_directory": "adapter",
            "raw_corpus_copied_to_output": False,
            "hub_push_enabled": False,
        },
    }
    if config.resume_from_checkpoint is not None:
        previous_run_path = config.output_dir / "run-manifest.json"
        if previous_run_path.is_file():
            previous_run = json.loads(previous_run_path.read_text(encoding="utf-8"))
            previous_revision = previous_run.get("model", {}).get("resolved_revision")
            if isinstance(previous_revision, str) and previous_revision:
                run_metadata["model"]["resolved_revision"] = previous_revision
                if (
                    config.model_revision is not None
                    and config.model_revision != previous_revision
                ):
                    raise ValueError(
                        "resume model revision does not match the original resolved revision"
                    )
    run_metadata = _checkpoint_resume_manifest(
        config.output_dir,
        run_manifest_path,
        run_metadata,
        config.resume_from_checkpoint,
    )
    _write_run_manifest(run_manifest_path, run_metadata)

    try:
        import bitsandbytes  # noqa: F401
        import torch
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
            default_data_collator,
            set_seed,
        )
    except ImportError as error:
        run_metadata["status"] = "failed"
        run_metadata["failure"] = f"training dependency unavailable: {error}"
        run_metadata["completed_at"] = _utc_now()
        _write_run_manifest(run_manifest_path, run_metadata)
        raise RuntimeError(
            "CPT QLoRA requires the optional training dependencies. "
            "Install requirements/colab-training.txt in a CUDA runtime."
        ) from error

    runtime = detect_runtime(torch)
    run_metadata["runtime"] = runtime
    if not runtime["cuda_available"]:
        run_metadata["status"] = "failed"
        run_metadata["failure"] = "CUDA GPU runtime required for QLoRA training"
        run_metadata["completed_at"] = _utc_now()
        _write_run_manifest(run_manifest_path, run_metadata)
        raise RuntimeError("CUDA GPU runtime required for QLoRA training")

    try:
        set_seed(config.seed)
        effective_revision = run_metadata["model"].get("resolved_revision") or config.model_revision
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id,
            revision=effective_revision,
            trust_remote_code=False,
        )
        if tokenizer.eos_token_id is None:
            raise ValueError("the selected tokenizer must define eos_token_id")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        train_dataset, development_dataset, dataset_report = prepare_cpt_datasets(
            config,
            tokenizer,
        )
        run_metadata["dataset"] = dataset_report
        _write_run_manifest(run_manifest_path, run_metadata)

        compute_dtype = (
            torch.bfloat16 if runtime["bfloat16_supported"] else torch.float16
        )
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            revision=effective_revision,
            quantization_config=quantization_config,
            torch_dtype=compute_dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        model.config.use_cache = False
        resolved_revision = getattr(model.config, "_commit_hash", None)
        run_metadata["model"]["resolved_revision"] = resolved_revision
        run_metadata["runtime"]["training_compute_dtype"] = str(compute_dtype)

        baseline_args = TrainingArguments(
            output_dir=str(config.output_dir / "baseline-evaluation"),
            per_device_eval_batch_size=config.eval_batch_size,
            prediction_loss_only=True,
            report_to="none",
            push_to_hub=False,
            fp16=compute_dtype == torch.float16,
            bf16=compute_dtype == torch.bfloat16,
            dataloader_num_workers=0,
            eval_strategy="no",
            save_strategy="no",
        )
        baseline_trainer = Trainer(
            model=model,
            args=baseline_args,
            eval_dataset=development_dataset,
            data_collator=default_data_collator,
            processing_class=tokenizer,
        )
        baseline_metrics = baseline_trainer.evaluate(
            eval_dataset=development_dataset,
            metric_key_prefix="development_before_training",
        )
        baseline_loss = baseline_metrics.get("development_before_training_loss")
        run_metadata["results"]["baseline_development"] = {
            "loss": baseline_loss,
            "perplexity": _safe_perplexity(baseline_loss),
        }
        del baseline_trainer

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        target_modules = discover_lora_target_modules(
            model,
            config.lora_target_modules,
        )
        run_metadata["configuration"]["resolved_lora_target_modules"] = target_modules
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        model = get_peft_model(model, lora_config)

        adapter_dir = config.output_dir / "adapter"
        training_args = TrainingArguments(
            output_dir=str(adapter_dir),
            per_device_train_batch_size=config.train_batch_size,
            per_device_eval_batch_size=config.eval_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            num_train_epochs=config.num_train_epochs,
            max_steps=config.max_steps,
            learning_rate=config.learning_rate,
            warmup_ratio=config.warmup_ratio,
            weight_decay=config.weight_decay,
            lr_scheduler_type="cosine",
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            fp16=compute_dtype == torch.float16,
            bf16=compute_dtype == torch.bfloat16,
            eval_strategy="epoch",
            save_strategy="steps",
            save_steps=config.save_steps,
            save_total_limit=config.save_total_limit,
            logging_strategy="steps",
            logging_steps=config.logging_steps,
            logging_first_step=True,
            report_to="none",
            push_to_hub=False,
            run_name=run_metadata["run_id"],
            seed=config.seed,
            data_seed=config.seed,
            dataloader_num_workers=0,
            eval_accumulation_steps=1,
            prediction_loss_only=True,
            remove_unused_columns=True,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=development_dataset,
            data_collator=default_data_collator,
            processing_class=tokenizer,
        )

        run_metadata["status"] = "training"
        _write_run_manifest(run_manifest_path, run_metadata)
        training_result = trainer.train(
            resume_from_checkpoint=(
                str(config.resume_from_checkpoint)
                if config.resume_from_checkpoint is not None
                else None
            )
        )
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(adapter_dir)
        final_metrics = trainer.evaluate(
            eval_dataset=development_dataset,
            metric_key_prefix="development_after_training",
        )
        final_loss = final_metrics.get("development_after_training_loss")
        run_metadata["results"]["training"] = training_result.metrics
        run_metadata["results"]["development_after_training"] = {
            "loss": final_loss,
            "perplexity": _safe_perplexity(final_loss),
        }
        run_metadata["status"] = "completed"
        run_metadata["completed_at"] = _utc_now()
        _write_run_manifest(run_manifest_path, run_metadata)
        return run_metadata
    except Exception as error:
        run_metadata["status"] = "failed"
        run_metadata["failure"] = f"{type(error).__name__}: {error}"
        run_metadata["completed_at"] = _utc_now()
        _write_run_manifest(run_manifest_path, run_metadata)
        raise


def _parse_target_modules(value: str) -> tuple[str, ...]:
    names = tuple(name.strip() for name in value.split(",") if name.strip())
    if not names:
        raise argparse.ArgumentTypeError("provide a comma-separated list of target module names")
    return names


def _validate_sft_config(config: SFTConfig) -> None:
    _validate_config(config)
    if not config.sft_examples_file.is_file():
        raise ValueError(f"sft_examples_file is not a file: {config.sft_examples_file}")
    adapter_config = config.cpt_adapter_dir / "adapter_config.json"
    if not adapter_config.is_file():
        raise ValueError(f"cpt_adapter_dir is missing adapter_config.json: {config.cpt_adapter_dir}")
    if config.output_dir.resolve() == config.cpt_adapter_dir.resolve():
        raise ValueError("SFT output_dir must be separate from the CPT adapter directory")


def _load_completed_cpt_run(config: SFTConfig) -> tuple[dict[str, Any], str, Path]:
    run_manifest_path = config.cpt_adapter_dir.parent / "run-manifest.json"
    if not run_manifest_path.is_file():
        raise ValueError(
            "CPT adapter must be accompanied by its run-manifest.json in the parent directory"
        )
    manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "completed"
        or manifest.get("training_objective") != "causal_lm_continued_pretraining"
    ):
        raise ValueError("SFT requires a completed CPT run manifest")
    model = manifest.get("model", {})
    resolved_revision = model.get("resolved_revision")
    if not isinstance(resolved_revision, str) or not resolved_revision.strip():
        raise ValueError("CPT run manifest has no resolved base-model revision")
    if model.get("model_id") != config.model_id:
        raise ValueError("CPT adapter was trained from a different --model-id")
    if config.model_revision is not None and config.model_revision != resolved_revision:
        raise ValueError(
            "--model-revision must match the resolved revision recorded by the CPT run"
        )
    return manifest, resolved_revision, run_manifest_path


def run_sft_qlora(config: SFTConfig) -> dict[str, Any]:
    _validate_sft_config(config)
    split_manifest = _preflight_split_manifest(config)
    cpt_run_manifest, effective_revision, cpt_run_manifest_path = _load_completed_cpt_run(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    run_manifest_path = config.output_dir / "run-manifest.json"
    run_metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": f"{config.dataset_id}-sft-qlora-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "status": "preparing",
        "started_at": _utc_now(),
        "completed_at": None,
        "training_objective": "supervised_finetuning",
        "model": {
            "model_id": config.model_id,
            "requested_revision": config.model_revision,
            "resolved_revision": effective_revision,
            "license_declared_by_user": config.model_license,
            "hub_push_enabled": False,
            "cpt_adapter_sha256": directory_sha256(config.cpt_adapter_dir),
            "cpt_run_id": cpt_run_manifest.get("run_id"),
        },
        "data_provenance": {
            "dataset_id": config.dataset_id,
            "source_corpus_sha256": source_corpus_fingerprint(config.source_corpus),
            "segments_file_sha256": file_sha256(config.segments_file),
            "segments_content_sha256": segment_index_fingerprint(
                load_jsonl(config.segments_file)
            ),
            "split_segments_sha256": split_manifest.get("segments_sha256"),
            "sft_examples_sha256": file_sha256(config.sft_examples_file),
            "cpt_run_manifest_sha256": file_sha256(cpt_run_manifest_path),
            "split_manifest_id": split_manifest.get("manifest_id"),
            "split_manifest_sha256": manifest_fingerprint(split_manifest),
            "encoding": config.encoding,
            "grouping_level": config.grouping_level,
            "training_splits_used": ["train"],
            "evaluation_splits_used": ["development"],
        },
        "configuration": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in asdict(config).items()
            if key not in {
                "source_corpus",
                "segments_file",
                "split_manifest",
                "output_dir",
                "sft_examples_file",
                "cpt_adapter_dir",
                "resume_from_checkpoint",
            }
        },
        "runtime": {},
        "dataset": {},
        "results": {},
        "artifacts": {
            "adapter_directory": "adapter",
            "raw_corpus_copied_to_output": False,
            "sft_examples_copied_to_output": False,
            "hub_push_enabled": False,
        },
    }
    for unused_lora_field in (
        "lora_rank",
        "lora_alpha",
        "lora_dropout",
        "lora_target_modules",
    ):
        run_metadata["configuration"].pop(unused_lora_field, None)
    run_metadata = _checkpoint_resume_manifest(
        config.output_dir,
        run_manifest_path,
        run_metadata,
        config.resume_from_checkpoint,
    )
    _write_run_manifest(run_manifest_path, run_metadata)

    try:
        import bitsandbytes  # noqa: F401
        import torch
        from peft import PeftConfig, PeftModel, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForSeq2Seq,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as error:
        run_metadata["status"] = "failed"
        run_metadata["failure"] = f"training dependency unavailable: {error}"
        run_metadata["completed_at"] = _utc_now()
        _write_run_manifest(run_manifest_path, run_metadata)
        raise RuntimeError(
            "SFT QLoRA requires the optional training dependencies. "
            "Install requirements/colab-training.txt in a CUDA runtime."
        ) from error

    runtime = detect_runtime(torch)
    run_metadata["runtime"] = runtime
    if not runtime["cuda_available"]:
        run_metadata["status"] = "failed"
        run_metadata["failure"] = "CUDA GPU runtime required for QLoRA training"
        run_metadata["completed_at"] = _utc_now()
        _write_run_manifest(run_manifest_path, run_metadata)
        raise RuntimeError("CUDA GPU runtime required for QLoRA training")

    try:
        set_seed(config.seed)
        tokenizer = AutoTokenizer.from_pretrained(
            config.cpt_adapter_dir,
            trust_remote_code=False,
        )
        if tokenizer.eos_token_id is None:
            raise ValueError("the selected tokenizer must define eos_token_id")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        peft_config = PeftConfig.from_pretrained(config.cpt_adapter_dir)
        if peft_config.base_model_name_or_path != config.model_id:
            raise ValueError(
                "CPT adapter base model does not match --model-id. "
                f"Adapter expects {peft_config.base_model_name_or_path!r}."
            )
        run_metadata["model"]["starting_cpt_adapter_config"] = {
            "rank": getattr(peft_config, "r", None),
            "alpha": getattr(peft_config, "lora_alpha", None),
            "dropout": getattr(peft_config, "lora_dropout", None),
            "target_modules": sorted(peft_config.target_modules)
            if isinstance(peft_config.target_modules, (set, list, tuple))
            else peft_config.target_modules,
        }
        for unused_lora_field in (
            "lora_rank",
            "lora_alpha",
            "lora_dropout",
            "lora_target_modules",
        ):
            run_metadata["configuration"].pop(unused_lora_field, None)
        _write_run_manifest(run_manifest_path, run_metadata)
        train_dataset, development_dataset, dataset_report = prepare_sft_datasets(
            config,
            tokenizer,
        )
        run_metadata["dataset"] = dataset_report
        _write_run_manifest(run_manifest_path, run_metadata)

        compute_dtype = torch.bfloat16 if runtime["bfloat16_supported"] else torch.float16
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            revision=effective_revision,
            quantization_config=quantization_config,
            torch_dtype=compute_dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        model = PeftModel.from_pretrained(
            model,
            config.cpt_adapter_dir,
            is_trainable=True,
        )
        model.config.use_cache = False
        run_metadata["runtime"]["training_compute_dtype"] = str(compute_dtype)
        run_metadata["model"]["resolved_revision"] = getattr(
            model.config, "_commit_hash", None
        )

        data_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            label_pad_token_id=-100,
            pad_to_multiple_of=8,
        )
        evaluation_args = TrainingArguments(
            output_dir=str(config.output_dir / "baseline-evaluation"),
            per_device_eval_batch_size=config.eval_batch_size,
            prediction_loss_only=True,
            report_to="none",
            push_to_hub=False,
            fp16=compute_dtype == torch.float16,
            bf16=compute_dtype == torch.bfloat16,
            dataloader_num_workers=0,
            eval_strategy="no",
            save_strategy="no",
        )
        baseline_trainer = Trainer(
            model=model,
            args=evaluation_args,
            eval_dataset=development_dataset,
            data_collator=data_collator,
            processing_class=tokenizer,
        )
        baseline_metrics = baseline_trainer.evaluate(
            eval_dataset=development_dataset,
            metric_key_prefix="development_after_cpt_before_sft",
        )
        baseline_loss = baseline_metrics.get("development_after_cpt_before_sft_loss")
        run_metadata["results"]["development_after_cpt_before_sft"] = {
            "loss": baseline_loss,
            "perplexity": _safe_perplexity(baseline_loss),
        }
        del baseline_trainer

        adapter_dir = config.output_dir / "adapter"
        training_args = TrainingArguments(
            output_dir=str(adapter_dir),
            per_device_train_batch_size=config.train_batch_size,
            per_device_eval_batch_size=config.eval_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            num_train_epochs=config.num_train_epochs,
            max_steps=config.max_steps,
            learning_rate=config.learning_rate,
            warmup_ratio=config.warmup_ratio,
            weight_decay=config.weight_decay,
            lr_scheduler_type="cosine",
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            fp16=compute_dtype == torch.float16,
            bf16=compute_dtype == torch.bfloat16,
            eval_strategy="steps",
            eval_steps=config.save_steps,
            save_strategy="steps",
            save_steps=config.save_steps,
            save_total_limit=config.save_total_limit,
            logging_strategy="steps",
            logging_steps=config.logging_steps,
            logging_first_step=True,
            report_to="none",
            push_to_hub=False,
            run_name=run_metadata["run_id"],
            seed=config.seed,
            data_seed=config.seed,
            dataloader_num_workers=0,
            eval_accumulation_steps=1,
            prediction_loss_only=True,
            remove_unused_columns=True,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=development_dataset,
            data_collator=data_collator,
            processing_class=tokenizer,
        )
        run_metadata["status"] = "training"
        _write_run_manifest(run_manifest_path, run_metadata)
        training_result = trainer.train(
            resume_from_checkpoint=(
                str(config.resume_from_checkpoint)
                if config.resume_from_checkpoint is not None
                else None
            )
        )
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(adapter_dir)
        final_metrics = trainer.evaluate(
            eval_dataset=development_dataset,
            metric_key_prefix="development_after_sft",
        )
        final_loss = final_metrics.get("development_after_sft_loss")
        run_metadata["results"]["training"] = training_result.metrics
        run_metadata["results"]["development_after_sft"] = {
            "loss": final_loss,
            "perplexity": _safe_perplexity(final_loss),
        }
        run_metadata["status"] = "completed"
        run_metadata["completed_at"] = _utc_now()
        _write_run_manifest(run_manifest_path, run_metadata)
        return run_metadata
    except Exception as error:
        run_metadata["status"] = "failed"
        run_metadata["failure"] = f"{type(error).__name__}: {error}"
        run_metadata["completed_at"] = _utc_now()
        _write_run_manifest(run_manifest_path, run_metadata)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Continue pretraining a causal language model on a private corpus with QLoRA."
    )
    parser.add_argument("source_corpus", type=Path)
    parser.add_argument("segments_file", type=Path)
    parser.add_argument("split_manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-license", required=True)
    parser.add_argument("--model-revision")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--grouping-level", type=int, default=2)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        type=_parse_target_modules,
        default=DEFAULT_LORA_TARGET_MODULES,
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args(argv)

    config = CPTConfig(
        source_corpus=args.source_corpus,
        segments_file=args.segments_file,
        split_manifest=args.split_manifest,
        output_dir=args.output_dir,
        dataset_id=args.dataset_id,
        model_id=args.model_id,
        model_license=args.model_license,
        encoding=args.encoding,
        grouping_level=args.grouping_level,
        model_revision=args.model_revision,
        max_seq_length=args.max_seq_length,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
        seed=args.seed,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )

    try:
        result = run_cpt_qlora(config)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, RuntimeError) as error:
        print(f"CPT QLoRA run failed: {error}", file=sys.stderr)
        return 1
    print(
        f"Completed {result['run_id']} with development loss "
        f"{result['results']['development_after_training']['loss']}"
    )
    print(f"Run manifest: {config.output_dir / 'run-manifest.json'}")
    print(f"Adapter: {config.output_dir / 'adapter'}")
    return 0


def sft_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Continue a completed CPT adapter with accepted, reviewed train-split SFT examples."
        )
    )
    parser.add_argument("source_corpus", type=Path)
    parser.add_argument("segments_file", type=Path)
    parser.add_argument("split_manifest", type=Path)
    parser.add_argument("sft_examples_file", type=Path)
    parser.add_argument("--cpt-adapter-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-license", required=True)
    parser.add_argument("--model-revision")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--grouping-level", type=int, default=2)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args(argv)

    config = SFTConfig(
        source_corpus=args.source_corpus,
        segments_file=args.segments_file,
        split_manifest=args.split_manifest,
        sft_examples_file=args.sft_examples_file,
        cpt_adapter_dir=args.cpt_adapter_dir,
        output_dir=args.output_dir,
        dataset_id=args.dataset_id,
        model_id=args.model_id,
        model_license=args.model_license,
        encoding=args.encoding,
        grouping_level=args.grouping_level,
        model_revision=args.model_revision,
        max_seq_length=args.max_seq_length,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        seed=args.seed,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    try:
        result = run_sft_qlora(config)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, RuntimeError) as error:
        print(f"SFT QLoRA run failed: {error}", file=sys.stderr)
        return 1
    print(
        f"Completed {result['run_id']} with development loss "
        f"{result['results']['development_after_sft']['loss']}"
    )
    print(f"Run manifest: {config.output_dir / 'run-manifest.json'}")
    print(f"Adapter: {config.output_dir / 'adapter'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
