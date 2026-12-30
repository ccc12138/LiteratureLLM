from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

KNOWN_WRAPPER_LINES = {1, 2, 26899, 26900}
AD_LINE = 14440
EXPECTED_SOURCE_SHA256 = "c85ccc6bc0d9ff43d4d3089b54b51255003ff5ccca11c70f6964154ae14e7db1"
REVIEW_LINES = {
    13: "possible stray right single quotation mark in Chinese prose",
    719: "possible missing 'o' in English phrase Lve",
    1922: "possible title inconsistency: 不尘之地 versus other 无尘之地 occurrences",
    2096: "English title spells Gragon, likely needs human check",
    11293: "English title spells Gragon, likely needs human check",
    11905: "three question marks appear in a Cyrillic name",
    13702: "ASCII question mark appears inside Chinese quotation",
    20091: "duplicate/mislabelled volume title appears at the start of the 下 volume",
}


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _line_stats(lines: list[str]) -> dict[str, Any]:
    nonempty = [line for line in lines if line.strip()]
    lengths = sorted(len(line) for line in nonempty)
    return {
        "line_count": len(lines),
        "nonempty_line_count": len(nonempty),
        "blank_line_count": len(lines) - len(nonempty),
        "character_count": sum(lengths),
        "line_length": {
            "minimum": min(lengths) if lengths else 0,
            "maximum": max(lengths) if lengths else 0,
            "mean": sum(lengths) / len(lengths) if lengths else 0,
            "median": lengths[len(lengths) // 2] if lengths else 0,
            "over_300": sum(length > 300 for length in lengths),
        },
    }


def build_corpus_findings(source: Path, encoding: str = "gb18030") -> dict[str, Any]:
    raw = source.read_bytes()
    text = raw.decode(encoding, errors="strict")
    lines = text.splitlines()
    wrapper_lines = [
        {
            "line": line_number,
            "character_count": len(lines[line_number - 1]),
            "sha256": _digest(lines[line_number - 1]),
        }
        for line_number in sorted(KNOWN_WRAPPER_LINES)
        if line_number <= len(lines)
    ]
    findings = [
        {
            "line": line_number,
            "kind": "manual_review",
            "reason": reason,
            "sha256": _digest(lines[line_number - 1]),
        }
        for line_number, reason in REVIEW_LINES.items()
        if line_number <= len(lines)
    ]
    duplicate_candidates: dict[str, list[int]] = {}
    for line_number, line in enumerate(lines, start=1):
        normalized = re.sub(r"\s+", "", line.strip())
        if normalized and normalized != "***":
            duplicate_candidates.setdefault(_digest(normalized), []).append(line_number)
    repeated = [
        {"sha256": digest, "lines": locations, "count": len(locations)}
        for digest, locations in duplicate_candidates.items()
        if len(locations) >= 2
    ]
    repeated.sort(key=lambda item: (-item["count"], item["lines"][0]))
    return {
        "schema_version": "1.0",
        "report_scope": "dragon-raja-example-specific",
        "dataset_id": "dragon-raja-example",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "encoding": encoding,
        "raw_bytes": len(raw),
        "decoded_character_count": len(text),
        "raw_text": _line_stats(lines),
        "line_endings": {
            "crlf": raw.count(b"\r\n"),
            "lf_only": raw.count(b"\n") - raw.count(b"\r\n"),
            "cr_only": raw.count(b"\r") - raw.count(b"\r\n"),
        },
        "wrapper_lines": wrapper_lines,
        "advertisement_line": {
            "line": AD_LINE,
            "action": "remove only the parenthesized advertisement after human confirmation",
            "sha256": _digest(lines[AD_LINE - 1]) if AD_LINE <= len(lines) else None,
            "character_count": len(lines[AD_LINE - 1]) if AD_LINE <= len(lines) else None,
        },
        "manual_review_findings": findings,
        "duplicate_line_candidates": repeated[:100],
        "recommendations": [
            "decode with GB18030 and preserve a source hash before any cleaning",
            "remove wrapper metadata and the confirmed advertisement in a derived copy only",
            "do not globally deduplicate repeated lines or replace question marks",
            "review title boundaries and the listed anomalies before training",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write a private, text-free Dragon Raja example findings report"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("--encoding", default="gb18030")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise FileExistsError(f"Refusing to overwrite existing report: {args.output}")
        source_sha256 = hashlib.sha256(args.source.read_bytes()).hexdigest()
        if source_sha256 != EXPECTED_SOURCE_SHA256:
            raise ValueError(
                "This report uses line references for the reviewed Dragon Raja example source"
            )
        report = build_corpus_findings(args.source, args.encoding)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, UnicodeError, LookupError, ValueError) as error:
        print(f"Could not analyze corpus: {error}", file=sys.stderr)
        return 2
    print(f"Wrote corpus findings report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
