from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .corpus_audit import HEADING_PATTERNS
from .corpus_input import DatasetSpec, DocumentSpec

CHINESE_LEVEL_PATTERN = re.compile(
    r"^第[一二三四五六七八九十百零〇两0-9]+(?P<unit>章|节|回|幕|卷|部|篇)"
)
CHINESE_SPECIAL_SECTION_PATTERN = re.compile(
    r"^(?:序\s*[章幕]|楔子|引子|尾声|后记)(?:[：:、.． \u3000].*)?$"
)
ENGLISH_LEVEL_PATTERN = re.compile(
    r"^(?P<unit>chapter|part|volume|book|section)\s+"
    r"(?:[0-9]+|[ivxlcdm]+)",
    re.IGNORECASE,
)
SENTENCE_END_PATTERN = re.compile(r"[。！？!?]+[”’」』】）》]*")


@dataclass(frozen=True)
class SourceLine:
    number: int
    start: int
    content_end: int
    end: int
    text: str


@dataclass(frozen=True)
class Heading:
    line: int
    start: int
    content_end: int
    level: int
    title: str
    source: str


def _physical_lines(text: str) -> list[SourceLine]:
    result: list[SourceLine] = []
    offset = 0
    for number, line in enumerate(text.splitlines(keepends=True), start=1):
        content = line.rstrip("\r\n")
        content_end = offset + len(content)
        end = offset + len(line)
        result.append(SourceLine(number, offset, content_end, end, content))
        offset = end
    if not text or text.endswith(("\n", "\r")):
        result.append(SourceLine(len(result) + 1, offset, offset, offset, ""))
    return result


def _generic_heading_level(line: str) -> tuple[int, str] | None:
    candidate = line.strip()
    if CHINESE_SPECIAL_SECTION_PATTERN.fullmatch(candidate):
        return 2, "chinese_special_section"
    chinese = CHINESE_LEVEL_PATTERN.match(candidate)
    if chinese:
        unit = chinese.group("unit")
        return (1 if unit in {"卷", "部", "篇"} else 2, "generic_chinese")

    english = ENGLISH_LEVEL_PATTERN.match(candidate)
    if english:
        unit = english.group("unit").lower()
        return (1 if unit in {"part", "volume", "book"} else 2, "generic_english")

    if candidate.startswith("#"):
        level = len(candidate) - len(candidate.lstrip("#"))
        return level, "markdown"

    for rule_name, pattern in HEADING_PATTERNS:
        if rule_name == "chinese_section" and pattern.fullmatch(candidate):
            return 2, rule_name
        if rule_name == "english_section" and pattern.fullmatch(candidate):
            unit = candidate.split(maxsplit=1)[0].lower()
            return (1 if unit in {"part", "volume", "book"} else 2, rule_name)
        if rule_name == "markdown_heading" and pattern.fullmatch(candidate):
            return len(candidate) - len(candidate.lstrip("#")), rule_name
    return None


def _load_overrides(path: Path | None) -> tuple[dict[int, Heading], set[int]]:
    if path is None:
        return {}, set()
    data = json.loads(path.read_text(encoding="utf-8"))
    headings = {}
    for item in data.get("headings", []):
        line = int(item["line"])
        level = int(item["level"])
        if line < 1 or level < 1:
            raise ValueError("Override line and level must be positive integers")
        headings[line] = Heading(
            line=line,
            start=-1,
            content_end=-1,
            level=level,
            title=str(item["title"]),
            source="manual_override",
        )
    ignored = {int(line) for line in data.get("ignore_lines", [])}
    for first, last in data.get("ignore_ranges", []):
        first = int(first)
        last = int(last)
        if first < 1 or last < first:
            raise ValueError("Ignored line ranges must be positive and ordered")
        ignored.update(range(first, last + 1))
    if any(line < 1 for line in ignored):
        raise ValueError("Ignored line numbers must be positive integers")
    return headings, ignored


def _find_headings(
    lines: list[SourceLine],
    custom_pattern: str | None,
    custom_level: int,
    override_path: Path | None,
) -> tuple[list[Heading], list[int]]:
    overrides, ignored = _load_overrides(override_path)
    pattern = re.compile(custom_pattern) if custom_pattern else None
    headings: list[Heading] = []
    unresolved_overrides = []

    for line in lines:
        if line.number in ignored:
            continue

        override = overrides.get(line.number)
        if override:
            headings.append(
                Heading(
                    line=line.number,
                    start=line.start,
                    content_end=line.content_end,
                    level=override.level,
                    title=override.title,
                    source=override.source,
                )
            )
            continue

        candidate = line.text.strip()
        if not candidate:
            continue

        generic = _generic_heading_level(line.text)
        if generic:
            headings.append(
                Heading(
                    line=line.number,
                    start=line.start,
                    content_end=line.content_end,
                    level=generic[0],
                    title=candidate,
                    source=generic[1],
                )
            )
        elif pattern and pattern.fullmatch(candidate):
            headings.append(
                Heading(
                    line=line.number,
                    start=line.start,
                    content_end=line.content_end,
                    level=custom_level,
                    title=candidate,
                    source="custom_pattern",
                )
            )

    found_lines = {heading.line for heading in headings}
    unresolved_overrides = sorted(set(overrides) - found_lines)
    return headings, unresolved_overrides


def _stable_id(corpus_hash: str, kind: str, start: int, end: int) -> str:
    value = f"{corpus_hash}:{kind}:{start}:{end}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()[:24]


def _paragraph_spans(
    lines: list[SourceLine],
    mode: str,
    excluded_lines: set[int],
    max_characters: int | None = None,
) -> Iterable[tuple[int, int, int, int]]:
    if mode == "line":
        for line in lines:
            if line.number in excluded_lines or not line.text.strip():
                continue
            yield line.start, line.content_end, line.number, line.number
        return

    def emit_chunks(
        start: int, end: int, first_line: int, last_line: int
    ) -> Iterable[tuple[int, int, int, int]]:
        if max_characters is None or end - start <= max_characters:
            yield start, end, first_line, last_line
            return
        chunk_start = start
        chunk_first_line = first_line
        chunk_end = end
        chunk_last_line = last_line
        for line_number in range(first_line, last_line + 1):
            line = lines[line_number - 1]
            if line.content_end <= chunk_start:
                continue
            if line.content_end - chunk_start > max_characters and line.start > chunk_start:
                yield chunk_start, lines[line_number - 2].content_end, chunk_first_line, line_number - 1
                chunk_start = line.start
                chunk_first_line = line_number
            chunk_end = line.content_end
            chunk_last_line = line_number
        if chunk_start < chunk_end:
            yield chunk_start, chunk_end, chunk_first_line, chunk_last_line

    paragraph_start: int | None = None
    paragraph_end = 0
    first_line = 0
    last_line = 0
    for line in lines:
        is_body_line = line.number not in excluded_lines and bool(line.text.strip())
        if is_body_line:
            if paragraph_start is None:
                paragraph_start = line.start
                first_line = line.number
            paragraph_end = line.content_end
            last_line = line.number
        elif paragraph_start is not None:
            yield from emit_chunks(paragraph_start, paragraph_end, first_line, last_line)
            paragraph_start = None
    if paragraph_start is not None:
        yield from emit_chunks(paragraph_start, paragraph_end, first_line, last_line)


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans = []
    cursor = 0
    for match in SENTENCE_END_PATTERN.finditer(text):
        sentence_end = match.end()
        if sentence_end > cursor:
            spans.append((start + cursor, start + sentence_end))
            cursor = sentence_end
    if cursor < len(text):
        spans.append((start + cursor, end))
    return spans


def segment_corpus(
    source: Path,
    encoding: str = "utf-8-sig",
    dataset_name: str | None = None,
    paragraph_mode: str = "blank",
    custom_heading_pattern: str | None = None,
    custom_heading_level: int = 1,
    overrides_path: Path | None = None,
    include_sentences: bool = False,
    max_paragraph_characters: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw = source.read_bytes()
    text = raw.decode(encoding, errors="strict")
    lines = _physical_lines(text)
    corpus_hash = hashlib.sha256(raw).hexdigest()
    headings, unresolved_overrides = _find_headings(
        lines, custom_heading_pattern, custom_heading_level, overrides_path
    )

    document_id = _stable_id(corpus_hash, "document", 0, len(text))
    segments: list[dict[str, Any]] = [
        {
            "segment_id": document_id,
            "parent_id": None,
            "segment_type": "document",
            "title": dataset_name or source.name,
            "source_ref": {
                "document_id": document_id,
                "start_offset": 0,
                "end_offset": len(text),
                "offset_unit": "unicode_code_point",
                "line_start": 1,
                "line_end": max(1, len(lines)),
            },
        }
    ]

    heading_records: list[tuple[Heading, str, int]] = []
    active_sections: list[tuple[int, str, int]] = []
    for index, heading in enumerate(headings):
        while active_sections and active_sections[-1][0] >= heading.level:
            old_level, old_id, old_index = active_sections.pop()
            old_heading, _, _ = heading_records[old_index]
            record = segments[1 + old_index]
            record["source_ref"]["end_offset"] = heading.start
            record["source_ref"]["line_end"] = heading.line - 1

        parent_id = active_sections[-1][1] if active_sections else document_id
        section_id = _stable_id(corpus_hash, "section", heading.start, heading.content_end)
        heading_records.append((heading, parent_id, heading.level))
        active_sections.append((heading.level, section_id, index))
        segments.append(
            {
                "segment_id": section_id,
                "parent_id": parent_id,
                "segment_type": "section",
                "level": heading.level,
                "title": heading.title,
                "heading_source": heading.source,
                "source_ref": {
                    "document_id": document_id,
                    "start_offset": heading.start,
                    "end_offset": len(text),
                    "title_start_offset": heading.start,
                    "title_end_offset": heading.content_end,
                    "offset_unit": "unicode_code_point",
                    "line_start": heading.line,
                    "line_end": max(heading.line, len(lines)),
                },
            }
        )

    for _, _, old_index in active_sections:
        record = segments[1 + old_index]
        record["source_ref"]["end_offset"] = len(text)
        record["source_ref"]["line_end"] = max(1, len(lines))

    excluded_lines = {heading.line for heading in headings}
    excluded_lines.update(_load_overrides(overrides_path)[1])
    paragraph_count = 0
    sentence_count = 0
    section_by_start = {
        segment["source_ref"]["start_offset"]: segment
        for segment in segments
        if segment["segment_type"] == "section"
    }

    for start, end, line_start, line_end in _paragraph_spans(
        lines, paragraph_mode, excluded_lines, max_paragraph_characters
    ):
        paragraph_id = _stable_id(corpus_hash, "paragraph", start, end)
        containing_section = document_id
        for heading, _, _ in reversed(heading_records):
            section_record = section_by_start[heading.start]
            if heading.start <= start < section_record["source_ref"]["end_offset"]:
                containing_section = section_record["segment_id"]
                break

        paragraph_text = text[start:end]
        segments.append(
            {
                "segment_id": paragraph_id,
                "parent_id": containing_section,
                "segment_type": "paragraph",
                "text": paragraph_text,
                "source_ref": {
                    "document_id": document_id,
                    "start_offset": start,
                    "end_offset": end,
                    "offset_unit": "unicode_code_point",
                    "line_start": line_start,
                    "line_end": line_end,
                },
            }
        )
        paragraph_count += 1

        if include_sentences:
            for sentence_start, sentence_end in _sentence_spans(
                paragraph_text, start, end
            ):
                sentence_id = _stable_id(
                    corpus_hash, "sentence", sentence_start, sentence_end
                )
                segments.append(
                    {
                        "segment_id": sentence_id,
                        "parent_id": paragraph_id,
                        "segment_type": "sentence",
                        "text": text[sentence_start:sentence_end],
                        "source_ref": {
                            "document_id": document_id,
                            "start_offset": sentence_start,
                            "end_offset": sentence_end,
                            "offset_unit": "unicode_code_point",
                            "line_start": line_start,
                            "line_end": line_end,
                        },
                    }
                )
                sentence_count += 1

    _, ignored_lines = _load_overrides(overrides_path)
    unresolved_ignored = sorted(
        line for line in ignored_lines if line > len(lines)
    )
    report = {
        "dataset_name": dataset_name,
        "source": str(source.resolve()),
        "source_sha256": corpus_hash,
        "encoding": encoding,
        "offset_unit": "unicode_code_point",
        "byte_count": len(raw),
        "character_count": len(text),
        "line_count": len(lines),
        "paragraph_mode": paragraph_mode,
        "max_paragraph_characters": max_paragraph_characters,
        "heading_count": len(headings),
        "paragraph_count": paragraph_count,
        "sentence_count": sentence_count,
        "sentences_included": include_sentences,
        "unresolved_override_lines": unresolved_overrides,
        "out_of_range_ignored_lines": unresolved_ignored,
        "heading_boundaries": [
            {
                "line": heading.line,
                "level": heading.level,
                "title": heading.title,
                "source": heading.source,
            }
            for heading in headings
        ],
    }
    return report, segments


def _namespace_dataset_segments(
    segments: list[dict[str, Any]],
    *,
    dataset_id: str,
    document: DocumentSpec,
    source_sha256: str,
) -> list[dict[str, Any]]:
    """Attach dataset provenance and make IDs unique across documents.

    ``segment_corpus`` deliberately uses offsets local to one decoded file.
    A dataset index must keep those offsets local instead of pretending that
    several files form one byte or character address space.  Parent links and
    IDs are rewritten into a deterministic document namespace while the local
    offsets remain unchanged.
    """
    id_map = {
        segment["segment_id"]: hashlib.sha256(
            f"{dataset_id}:{document.document_id}:{segment['segment_id']}".encode("utf-8")
        ).hexdigest()[:24]
        for segment in segments
    }
    result: list[dict[str, Any]] = []
    for segment in segments:
        item = json.loads(json.dumps(segment, ensure_ascii=False))
        old_id = item["segment_id"]
        item["segment_id"] = id_map[old_id]
        parent_id = item.get("parent_id")
        item["parent_id"] = id_map.get(parent_id) if parent_id is not None else None
        item["dataset_id"] = dataset_id
        item["document_id"] = document.document_id
        item["work_id"] = document.work_id
        item["source_path"] = document.path.as_posix()
        item["source_sha256"] = source_sha256
        item["training_eligible"] = not document.exclude_from_training and document.role == "primary_text"
        for key in ("group_id", "split_group", "parent_document_id"):
            value = getattr(document, key)
            if value is not None:
                item[key] = value
        source_ref = item.get("source_ref")
        if isinstance(source_ref, dict):
            source_ref["document_id"] = document.document_id
            source_ref["work_id"] = document.work_id
            source_ref["document_order"] = document.order
            source_ref["source_sha256"] = source_sha256
        result.append(item)
    return result


def segment_dataset(
    dataset: DatasetSpec,
    *,
    paragraph_mode: str = "blank",
    custom_heading_pattern: str | None = None,
    custom_heading_level: int = 1,
    overrides_path: Path | None = None,
    include_sentences: bool = False,
    max_paragraph_characters: int | None = 4096,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Segment every document in a resolved dataset independently.

    The returned index contains all documents for auditability.  Documents
    with a non-primary role or ``exclude_from_training`` remain visible but
    carry ``training_eligible=false`` so preparation can exclude them without
    deleting provenance.
    """
    if paragraph_mode not in {"blank", "line"}:
        raise ValueError("paragraph_mode must be 'blank' or 'line'")
    if max_paragraph_characters is not None and (
        not isinstance(max_paragraph_characters, int)
        or isinstance(max_paragraph_characters, bool)
        or max_paragraph_characters < 1
    ):
        raise ValueError("max_paragraph_characters must be a positive integer or null")
    if (
        not isinstance(custom_heading_level, int)
        or isinstance(custom_heading_level, bool)
        or custom_heading_level < 1
    ):
        raise ValueError("custom_heading_level must be a positive integer")
    all_segments: list[dict[str, Any]] = []
    document_reports: list[dict[str, Any]] = []
    for document in sorted(dataset.documents, key=lambda item: (item.order, item.document_id)):
        effective_mode = document.paragraph_mode or paragraph_mode
        effective_heading_pattern = document.heading_pattern or custom_heading_pattern
        effective_heading_level = (
            document.heading_level if document.heading_pattern else custom_heading_level
        )
        effective_overrides = document.overrides or overrides_path
        report, segments = segment_corpus(
            document.path,
            encoding=document.encoding,
            dataset_name=document.title or document.document_id,
            paragraph_mode=effective_mode,
            custom_heading_pattern=effective_heading_pattern,
            custom_heading_level=effective_heading_level,
            overrides_path=effective_overrides,
            include_sentences=include_sentences,
            max_paragraph_characters=max_paragraph_characters,
        )
        source_sha256 = report["source_sha256"]
        namespaced = _namespace_dataset_segments(
            segments,
            dataset_id=dataset.dataset_id,
            document=document,
            source_sha256=source_sha256,
        )
        all_segments.extend(namespaced)
        report = dict(report)
        report.update(
            {
                "dataset_id": dataset.dataset_id,
                "document_id": document.document_id,
                "work_id": document.work_id,
                "role": document.role,
                "training_eligible": not document.exclude_from_training
                and document.role == "primary_text",
                "document_order": document.order,
            }
        )
        document_reports.append(report)
    report = {
        "schema_version": "1.0",
        "dataset_id": dataset.dataset_id,
        "input_fingerprint": dataset.fingerprint(),
        "document_count": len(document_reports),
        "documents": document_reports,
        "segment_count": len(all_segments),
        "training_document_count": sum(
            bool(item["training_eligible"]) for item in document_reports
        ),
        "training_segment_count": sum(
            bool(item.get("training_eligible")) for item in all_segments
        ),
    }
    return report, all_segments


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a source-linked structural index for a literary corpus."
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
    parser.add_argument("--dataset-name", help="Optional dataset label")
    parser.add_argument(
        "--paragraph-mode",
        choices=("blank", "line"),
        default="blank",
        help="Group paragraphs by blank lines or treat each physical line as a paragraph",
    )
    parser.add_argument(
        "--heading-pattern",
        help="Optional regex for additional structural headings",
    )
    parser.add_argument(
        "--heading-level",
        type=int,
        default=1,
        help="Hierarchy level assigned to custom heading matches (default: 1)",
    )
    parser.add_argument(
        "--overrides",
        type=Path,
        help="Optional JSON file with manually confirmed headings and ignored lines",
    )
    parser.add_argument(
        "--include-sentences",
        action="store_true",
        help="Add heuristic sentence spans beneath each paragraph",
    )
    parser.add_argument(
        "--max-paragraph-characters",
        type=int,
        default=None,
        help="Split blank-line paragraphs at physical line boundaries above this size",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for segments.jsonl and segmentation-report.json",
    )
    args = parser.parse_args(argv)

    if args.source is None and args.dataset_manifest is None:
        parser.error("provide a source path or --dataset-manifest")

    if args.heading_level < 1:
        parser.error("--heading-level must be positive")

    try:
        source = args.source or args.dataset_manifest
        dataset_mode = args.dataset_manifest is not None or source.is_dir() or source.suffix.lower() == ".json"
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
            report, segments = segment_dataset(
                dataset,
                paragraph_mode=args.paragraph_mode,
                custom_heading_pattern=args.heading_pattern,
                custom_heading_level=args.heading_level,
                overrides_path=args.overrides,
                include_sentences=args.include_sentences,
                max_paragraph_characters=args.max_paragraph_characters,
            )
        else:
            report, segments = segment_corpus(
                source,
                encoding=args.encoding,
                dataset_name=args.dataset_name,
                paragraph_mode=args.paragraph_mode,
                custom_heading_pattern=args.heading_pattern,
                custom_heading_level=args.heading_level,
                overrides_path=args.overrides,
                include_sentences=args.include_sentences,
                max_paragraph_characters=args.max_paragraph_characters,
            )
    except (OSError, UnicodeError, LookupError, ValueError, re.error, json.JSONDecodeError) as error:
        print(f"Could not segment corpus: {error}", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    segment_path = args.output_dir / "segments.jsonl"
    with segment_path.open("w", encoding="utf-8", newline="\n") as output:
        for segment in segments:
            output.write(json.dumps(segment, ensure_ascii=False) + "\n")
    report_path = args.output_dir / "segmentation-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {len(segments)} segments to {segment_path} "
        f"and report to {report_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
