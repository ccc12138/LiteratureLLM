from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

HEADING_PATTERNS = (
    (
        "chinese_section",
        re.compile(
            r"^第[一二三四五六七八九十百零〇两0-9]+"
            r"(?:章|节|回|幕|卷|部|篇)(?:[：:、.． \u3000].*)?$"
        ),
    ),
    (
        "chinese_special_section",
        re.compile(r"^(?:序\s*[章幕]|楔子|引子|尾声|后记)(?:[：:、.． \u3000].*)?$"),
    ),
    (
        "english_section",
        re.compile(
            r"^(?:chapter|part|volume|book|section)\s+"
            r"(?:[0-9]+|[ivxlcdm]+)(?:\b.*)?$",
            re.IGNORECASE,
        ),
    ),
    ("markdown_heading", re.compile(r"^#{1,6}\s+.+$")),
)


def _line_marker(lines: list[str], marker: str | None) -> int | None:
    if marker is None:
        return None
    for line_number, line in enumerate(lines, start=1):
        if marker in line:
            return line_number
    return None


def inspect_corpus(
    source: Path,
    encoding: str = "utf-8-sig",
    dataset_name: str | None = None,
    heading_pattern: str | None = None,
    start_marker: str | None = None,
    end_marker: str | None = None,
) -> dict[str, Any]:
    raw = source.read_bytes()
    text = raw.decode(encoding, errors="strict")
    lines = text.splitlines()

    heading_candidates = []
    custom_heading_candidates = []
    custom_pattern = re.compile(heading_pattern) if heading_pattern else None

    for line_number, line in enumerate(lines, start=1):
        candidate = line.strip()
        if not candidate:
            continue

        for rule_name, pattern in HEADING_PATTERNS:
            if pattern.fullmatch(candidate):
                heading_candidates.append(
                    {"line": line_number, "rule": rule_name, "text": candidate}
                )

        if custom_pattern and custom_pattern.fullmatch(candidate):
            custom_heading_candidates.append(
                {"line": line_number, "text": candidate}
            )

    crlf_count = raw.count(b"\r\n")
    lf_count = raw.count(b"\n") - crlf_count
    cr_count = raw.count(b"\r") - crlf_count

    return {
        "dataset_name": dataset_name,
        "source": str(source.resolve()),
        "encoding": encoding,
        "byte_count": len(raw),
        "character_count": len(text),
        "line_count": len(lines),
        "line_endings": {
            "crlf": crlf_count,
            "lf_only": lf_count,
            "cr_only": cr_count,
        },
        "markers": {
            "start": {
                "text": start_marker,
                "line": _line_marker(lines, start_marker),
            },
            "end": {
                "text": end_marker,
                "line": _line_marker(lines, end_marker),
            },
        },
        "heading_candidates": heading_candidates,
        "custom_heading_pattern": heading_pattern,
        "custom_heading_candidates": custom_heading_candidates,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect a literary text corpus without changing its contents."
    )
    parser.add_argument("source", type=Path, nargs="?", help="text file, directory, or dataset manifest")
    parser.add_argument("--dataset-manifest", type=Path, help="explicit JSON dataset manifest")
    parser.add_argument("--dataset-id", help="dataset ID for file or directory discovery")
    parser.add_argument("--include", action="append", help="directory glob to include, repeatable")
    parser.add_argument("--exclude", action="append", help="directory glob to exclude, repeatable")
    parser.add_argument("--non-recursive", action="store_true")
    parser.add_argument(
        "--encoding",
        default="utf-8-sig",
        help="Text encoding used to decode the source (default: utf-8-sig)",
    )
    parser.add_argument("--dataset-name", help="Optional dataset label for the report")
    parser.add_argument(
        "--heading-pattern",
        help="Optional regular expression for dataset-specific structural headings",
    )
    parser.add_argument(
        "--start-marker",
        help="Optional known start marker to locate in the source",
    )
    parser.add_argument(
        "--end-marker",
        help="Optional known end marker to locate in the source",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for a UTF-8 JSON report",
    )
    args = parser.parse_args(argv)

    if args.source is None and args.dataset_manifest is None:
        parser.error("provide a source path or --dataset-manifest")

    try:
        source = args.source or args.dataset_manifest
        dataset_mode = (
            args.dataset_manifest is not None
            or source.is_dir()
            or source.suffix.lower() == ".json"
        )
        if dataset_mode:
            from .corpus_input import resolve_dataset_input

            dataset = resolve_dataset_input(
                args.dataset_manifest or source,
                dataset_id=args.dataset_id or args.dataset_name,
                encoding=args.encoding,
                include=args.include,
                exclude=args.exclude,
                recursive=not args.non_recursive,
            )
            reports = []
            for document in dataset.documents:
                item = inspect_corpus(
                    document.path,
                    encoding=document.encoding,
                    dataset_name=document.title or document.document_id,
                    heading_pattern=document.heading_pattern or args.heading_pattern,
                    start_marker=args.start_marker,
                    end_marker=args.end_marker,
                )
                item.update(
                    {
                        "document_id": document.document_id,
                        "work_id": document.work_id,
                        "role": document.role,
                        "training_eligible": not document.exclude_from_training
                        and document.role == "primary_text",
                    }
                )
                reports.append(item)
            report = {
                "schema_version": "1.0",
                "dataset_id": dataset.dataset_id,
                "input_fingerprint": dataset.fingerprint(),
                "document_count": len(reports),
                "documents": reports,
            }
        else:
            report = inspect_corpus(
                source,
                encoding=args.encoding,
                dataset_name=args.dataset_name,
                heading_pattern=args.heading_pattern,
                start_marker=args.start_marker,
                end_marker=args.end_marker,
            )
    except (OSError, UnicodeError, LookupError, re.error) as error:
        print(f"Could not inspect corpus: {error}", file=sys.stderr)
        return 2

    rendered_report = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered_report, encoding="utf-8")
        print(f"Wrote report to {args.output}")
    else:
        print(rendered_report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
