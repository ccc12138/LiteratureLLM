from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from .corpus_audit import inspect_corpus
from .corpus_input import DatasetSpec, resolve_dataset_input
from .segment_corpus import segment_dataset
from .training_pipeline import _write_manifest_outputs, build_split_manifest


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _is_explicit_dataset(source: Path, dataset: DatasetSpec) -> bool:
    return len(dataset.documents) > 1 or source.is_dir() or source.suffix.lower() == ".json"


def _audit_resolved_dataset(
    dataset: DatasetSpec,
    dataset_level: bool,
    *,
    heading_pattern: str | None = None,
) -> dict[str, Any]:
    reports = []
    errors = []
    for document in dataset.documents:
        try:
            report = inspect_corpus(
                document.path,
                encoding=document.encoding,
                dataset_name=document.title or document.document_id,
                heading_pattern=document.heading_pattern or heading_pattern,
            )
            report.update(
                {
                    "document_id": document.document_id,
                    "work_id": document.work_id,
                    "role": document.role,
                    "order": document.order,
                    "training_eligible": not document.exclude_from_training
                    and document.role == "primary_text",
                }
            )
        except (OSError, UnicodeError, LookupError, ValueError, re.error) as error:  # type: ignore[name-defined]
            report = {
                "document_id": document.document_id,
                "work_id": document.work_id,
                "source": str(document.path.resolve()),
                "errors": [str(error)],
            }
            errors.append(f"{document.document_id}: {error}")
        reports.append(report)
    if not dataset_level and len(reports) == 1:
        return reports[0]
    return {
        "schema_version": "1.0",
        "dataset_id": dataset.dataset_id,
        "input_fingerprint": dataset.fingerprint(),
        "document_count": len(reports),
        "documents": reports,
        "errors": errors,
    }


def _add_work_groups(segments: list[dict[str, Any]], dataset: DatasetSpec) -> None:
    work_count = len(
        {document.work_id for document in dataset.documents if not document.exclude_from_training}
    )
    if work_count <= 1:
        return
    for segment in segments:
        if (
            segment.get("segment_type") == "paragraph"
            and segment.get("training_eligible", True) is not False
        ):
            work_id = segment.get("work_id")
            if isinstance(work_id, str) and work_id:
                explicit_group = segment.get("split_group") or segment.get("group_id")
                segment["source_group_id"] = explicit_group or f"work:{work_id}"
                segment["source_group_kind"] = "work"


def prepare_corpus(
    source: Path,
    output_dir: Path,
    dataset_id: str | None = None,
    *,
    dataset_manifest: Path | None = None,
    encoding: str = "utf-8-sig",
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    recursive: bool = True,
    paragraph_mode: str = "blank",
    max_paragraph_characters: int | None = 4096,
    heading_pattern: str | None = None,
    heading_level: int = 1,
    overrides_path: Path | None = None,
    include_sentences: bool = False,
    split_mode: str = "auto",
    grouping_level: int = 2,
    block_size_characters: int = 16000,
    embargo_groups: int | None = None,
    train_fraction: float = 0.8,
    development_fraction: float = 0.1,
    sealed_test_fraction: float = 0.1,
    seed: int = 17,
    refuse_overwrite: bool = True,
) -> dict[str, Any]:
    """Prepare a file, directory, or explicit dataset manifest.

    Source files are never concatenated. Each document is decoded and
    segmented in its own offset space, and every segment retains dataset,
    work, and document provenance.
    """
    dataset_source = Path(dataset_manifest) if dataset_manifest is not None else Path(source)
    dataset = resolve_dataset_input(
        dataset_source,
        dataset_id=dataset_id,
        encoding=encoding,
        include=include,
        exclude=exclude,
        recursive=recursive,
    )
    if heading_pattern is not None or overrides_path is not None:
        dataset = DatasetSpec(
            dataset_id=dataset.dataset_id,
            root=dataset.root,
            documents=tuple(
                replace(
                    document,
                    heading_pattern=(
                        heading_pattern if heading_pattern is not None else document.heading_pattern
                    ),
                    heading_level=heading_level if heading_pattern is not None else document.heading_level,
                    overrides=overrides_path if overrides_path is not None else document.overrides,
                )
                for document in dataset.documents
            ),
            works=dataset.works,
            metadata=dataset.metadata,
            schema_version=dataset.schema_version,
            input_manifest_path=dataset.input_manifest_path,
        )
    if dataset_id and dataset.dataset_id != dataset_id:
        raise ValueError(
            f"dataset_id {dataset_id!r} does not match resolved dataset {dataset.dataset_id!r}"
        )
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "input_manifest": output_dir / "input-manifest.json",
        "audit": output_dir / "audit.json",
        "segments": output_dir / "segments.jsonl",
        "segmentation_report": output_dir / "segmentation-report.json",
        "split_manifest": output_dir / "split-manifest.json",
        "split_review": output_dir / "split-manifest.review.json",
    }
    if refuse_overwrite:
        existing = [str(path) for path in paths.values() if path.exists()]
        if existing:
            raise FileExistsError(
                "refusing to overwrite existing preparation artifacts: " + ", ".join(existing)
            )

    dataset_level = _is_explicit_dataset(dataset_source, dataset)
    dataset.write_manifest(paths["input_manifest"])
    audit = _audit_resolved_dataset(
        dataset, dataset_level, heading_pattern=heading_pattern
    )
    _write_json(paths["audit"], audit)

    segmentation_report, segments = segment_dataset(
        dataset,
        paragraph_mode=paragraph_mode,
        max_paragraph_characters=max_paragraph_characters,
        custom_heading_pattern=heading_pattern,
        custom_heading_level=heading_level,
        overrides_path=overrides_path,
        include_sentences=include_sentences,
    )
    _add_work_groups(segments, dataset)
    with paths["segments"].open("w", encoding="utf-8", newline="\n") as output:
        for segment in segments:
            output.write(json.dumps(segment, ensure_ascii=False) + "\n")
    _write_json(paths["segmentation_report"], segmentation_report)

    source_hash = (
        dataset.fingerprint()
        if dataset_level
        else hashlib.sha256(dataset.documents[0].path.read_bytes()).hexdigest()
    )
    effective_split_mode = split_mode
    work_count = len(
        {document.work_id for document in dataset.documents if not document.exclude_from_training}
    )
    if (
        len(dataset.documents) > 1
        and work_count == 1
        and split_mode in {"auto", "work_holdout", "balanced_groups"}
    ):
        raise ValueError(
            "the dataset contains multiple documents for one work_id. Use a manifest with "
            "separate independent work_id values for work holdout, or explicitly choose "
            "contiguous_sections/contiguous_blocks when an intra-work evaluation is intended"
        )
    if split_mode == "work_holdout" and work_count < 2:
        raise ValueError("work_holdout requires at least two independent work_id values")
    if work_count > 1 and split_mode in {"auto", "work_holdout"}:
        effective_split_mode = "work_holdout"
    manifest, segment_to_group = build_split_manifest(
        segments,
        dataset_id=dataset.dataset_id,
        source_corpus_sha256=source_hash,
        grouping_level=grouping_level,
        split_mode=effective_split_mode,
        block_size_characters=block_size_characters,
        embargo_groups=embargo_groups,
        train_fraction=train_fraction,
        development_fraction=development_fraction,
        sealed_test_fraction=sealed_test_fraction,
        seed=seed,
    )
    manifest["input_fingerprint"] = dataset.fingerprint()
    manifest["document_count"] = len(dataset.documents)
    manifest["work_count"] = len({document.work_id for document in dataset.documents})
    if any(segment.get("source_group_kind") == "work" for segment in segments):
        manifest["source_group_strategy"] = "explicit_work_id"
    _write_manifest_outputs(manifest, segments, segment_to_group, paths["split_manifest"])
    return {
        "paths": {key: str(path) for key, path in paths.items()},
        "audit": audit,
        "segmentation_report": segmentation_report,
        "manifest": manifest,
        "dataset": dataset,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare a private dataset audit, structural index, and draft split manifest."
    )
    parser.add_argument("source", type=Path, nargs="?", help="text file, directory, or dataset manifest")
    parser.add_argument("--dataset-manifest", type=Path, help="explicit JSON dataset manifest")
    parser.add_argument("--dataset-id")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--include", action="append", help="directory glob to include, repeatable")
    parser.add_argument("--exclude", action="append", help="directory glob to exclude, repeatable")
    parser.add_argument("--non-recursive", action="store_true")
    parser.add_argument("--paragraph-mode", choices=("blank", "line"), default="blank")
    parser.add_argument(
        "--max-paragraph-characters",
        type=int,
        default=4096,
        help="split oversized blank-line paragraphs at physical line boundaries",
    )
    parser.add_argument("--heading-pattern")
    parser.add_argument("--heading-level", type=int, default=1)
    parser.add_argument("--overrides", type=Path)
    parser.add_argument("--include-sentences", action="store_true")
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
    parser.add_argument("--grouping-level", type=int, default=2)
    parser.add_argument("--block-size-characters", type=int, default=16000)
    parser.add_argument("--embargo-groups", type=int)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--development-fraction", type=float, default=0.1)
    parser.add_argument("--sealed-test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.source is None and args.dataset_manifest is None:
        parser.error("provide a source path or --dataset-manifest")
    source = args.source or args.dataset_manifest
    try:
        result = prepare_corpus(
            source,
            args.output_dir,
            args.dataset_id,
            dataset_manifest=args.dataset_manifest,
            encoding=args.encoding,
            include=args.include,
            exclude=args.exclude,
            recursive=not args.non_recursive,
            paragraph_mode=args.paragraph_mode,
            max_paragraph_characters=args.max_paragraph_characters,
            heading_pattern=args.heading_pattern,
            heading_level=args.heading_level,
            overrides_path=args.overrides,
            include_sentences=args.include_sentences,
            split_mode=args.split_mode,
            grouping_level=args.grouping_level,
            block_size_characters=args.block_size_characters,
            embargo_groups=args.embargo_groups,
            train_fraction=args.train_fraction,
            development_fraction=args.development_fraction,
            sealed_test_fraction=args.sealed_test_fraction,
            seed=args.seed,
            refuse_overwrite=not args.overwrite,
        )
    except (OSError, UnicodeError, LookupError, ValueError, json.JSONDecodeError) as error:
        print(f"Could not prepare dataset: {error}", file=sys.stderr)
        return 2
    manifest = result["manifest"]
    print(f"Wrote draft preparation artifacts to {args.output_dir}")
    print(f"Documents: {result['dataset'].document_ids}")
    print(f"Split mode: {manifest['split_config']['mode']}")
    print(
        "Review split-manifest.review.json, then freeze split-manifest.json with "
        "literature-corpus-split-review."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
