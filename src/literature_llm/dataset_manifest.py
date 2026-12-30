"""Compatibility audit helpers for literature dataset manifests.

The canonical input resolver used by preparation, segmentation, and training is
``literature_llm.corpus_input``.  This module remains a dependency-free audit
API for the provenance-oriented ``dataset-manifest`` schema and for existing
users of ``literature-corpus-dataset-audit``.  It deliberately avoids
interpreting literary structure and only validates provenance, resolves files,
and computes content-bound fingerprints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = "1.0"
DEFAULT_FORMAT = "plain_text"
ROLE_VALUES = frozenset(
    {
        "primary_text",
        "preface",
        "front_matter",
        "afterword",
        "back_matter",
        "appendix",
        "metadata",
        "notes",
        "reference",
        "other",
    }
)
FORMAT_VALUES = frozenset(
    {"text", "plain_text", "markdown", "html", "json", "jsonl", "csv", "other"}
)


@dataclass(frozen=True)
class ResolvedDocument:
    """A manifest document with a resolved file and source provenance."""

    document_id: str
    path: Path
    relative_path: str
    work_id: str
    role: str
    encoding: str
    order: int
    metadata: dict[str, Any]
    source_sha256: str
    byte_count: int
    format: str = DEFAULT_FORMAT
    group_id: str | None = None
    split_group: str | None = None
    parent_document_id: str | None = None
    exclude_from_training: bool = False

    def to_record(self) -> dict[str, Any]:
        """Return a JSON-compatible provenance record."""

        record: dict[str, Any] = {
            "document_id": self.document_id,
            "path": self.relative_path,
            "work_id": self.work_id,
            "role": self.role,
            "encoding": self.encoding,
            "format": self.format,
            "order": self.order,
            "metadata": self.metadata,
            "source_sha256": self.source_sha256,
            "byte_count": self.byte_count,
        }
        for key, value in (
            ("group_id", self.group_id),
            ("split_group", self.split_group),
            ("parent_document_id", self.parent_document_id),
        ):
            if value is not None:
                record[key] = value
        if self.exclude_from_training:
            record["exclude_from_training"] = True
        return record


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _field_error(prefix: str, message: str) -> str:
    return f"{prefix}: {message}"


def validate_dataset_manifest(manifest: Any) -> list[str]:
    """Return human-readable validation errors for a dataset manifest.

    Validation is intentionally dependency-free so the ingestion boundary can
    be used in the base installation.  The public JSON Schema mirrors these
    checks for editor and CI integrations.
    """

    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest: must be a JSON object"]

    schema_version = manifest.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        errors.append(_field_error("schema_version", f"must be {SCHEMA_VERSION!r}"))

    if not _is_non_empty_string(manifest.get("dataset_id")):
        errors.append(_field_error("dataset_id", "must be a non-empty string"))

    documents = manifest.get("documents")
    if not isinstance(documents, list) or not documents:
        errors.append(_field_error("documents", "must be a non-empty array"))
        return errors

    if "metadata" in manifest and not isinstance(manifest["metadata"], dict):
        errors.append(_field_error("metadata", "must be an object"))

    seen_document_ids: set[str] = set()
    for index, document in enumerate(documents):
        prefix = f"documents[{index}]"
        if not isinstance(document, dict):
            errors.append(_field_error(prefix, "must be an object"))
            continue

        document_id = document.get("document_id")
        if not _is_non_empty_string(document_id):
            errors.append(_field_error(f"{prefix}.document_id", "must be a non-empty string"))
        elif document_id in seen_document_ids:
            errors.append(_field_error(f"{prefix}.document_id", f"duplicate value {document_id!r}"))
        else:
            seen_document_ids.add(document_id)

        path = document.get("path")
        if not _is_non_empty_string(path):
            errors.append(_field_error(f"{prefix}.path", "must be a non-empty relative path"))
        else:
            path_value = Path(path)
            windows_absolute = bool(re.match(r"^[A-Za-z]:[\\/]", path))
            if path_value.is_absolute() or windows_absolute:
                errors.append(_field_error(f"{prefix}.path", "must be relative to the manifest"))
            normalized_parts = path.replace("\\", "/").split("/")
            depth = 0
            for part in normalized_parts:
                if part in ("", "."):
                    continue
                if part == "..":
                    depth -= 1
                    if depth < 0:
                        errors.append(
                            _field_error(f"{prefix}.path", "must not escape the manifest directory")
                        )
                        break
                else:
                    depth += 1
            if "\x00" in path:
                errors.append(_field_error(f"{prefix}.path", "must not contain a NUL byte"))

        if not _is_non_empty_string(document.get("work_id")):
            errors.append(_field_error(f"{prefix}.work_id", "must be a non-empty string"))

        role = document.get("role")
        if role not in ROLE_VALUES:
            errors.append(
                _field_error(
                    f"{prefix}.role",
                    f"must be one of {', '.join(sorted(ROLE_VALUES))}",
                )
            )

        if not _is_non_empty_string(document.get("encoding")):
            errors.append(_field_error(f"{prefix}.encoding", "must be a non-empty string"))

        order = document.get("order")
        if isinstance(order, bool) or not isinstance(order, int) or order < 0:
            errors.append(_field_error(f"{prefix}.order", "must be a non-negative integer"))

        document_format = document.get("format", DEFAULT_FORMAT)
        if document_format not in FORMAT_VALUES:
            errors.append(
                _field_error(
                    f"{prefix}.format",
                    f"must be one of {', '.join(sorted(FORMAT_VALUES))}",
                )
            )

        for field_name in ("group_id", "split_group", "parent_document_id"):
            if field_name in document and not _is_non_empty_string(document[field_name]):
                errors.append(_field_error(f"{prefix}.{field_name}", "must be a non-empty string"))

        if "exclude_from_training" in document and not isinstance(
            document["exclude_from_training"], bool
        ):
            errors.append(_field_error(f"{prefix}.exclude_from_training", "must be a boolean"))

        if "metadata" in document and not isinstance(document["metadata"], dict):
            errors.append(_field_error(f"{prefix}.metadata", "must be an object"))

    return errors


def load_dataset_manifest(path: Path) -> dict[str, Any]:
    """Load and structurally validate a UTF-8 JSON dataset manifest."""

    manifest_path = Path(path)
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in dataset manifest {manifest_path}: {error}") from error
    except OSError as error:
        raise OSError(f"could not read dataset manifest {manifest_path}: {error}") from error

    errors = validate_dataset_manifest(value)
    if errors:
        raise ValueError("invalid dataset manifest:\n- " + "\n- ".join(errors))
    return value


def _manifest_root(manifest_path: Path, manifest: Mapping[str, Any] | None = None) -> Path:
    if manifest is not None and isinstance(manifest.get("root"), str):
        root = Path(manifest["root"])
        if not root.is_absolute():
            root = Path(manifest_path).resolve().parent / root
        return root.resolve()
    return Path(manifest_path).resolve().parent


def _resolve_relative_path(
    manifest_path: Path, path_value: str, manifest: Mapping[str, Any] | None = None
) -> tuple[Path, str]:
    relative = Path(path_value)
    if relative.is_absolute():
        raise ValueError(f"document path must be relative to the manifest: {path_value!r}")
    root = _manifest_root(manifest_path, manifest)
    try:
        resolved = (root / relative).resolve(strict=True)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"document file does not exist: {path_value}") from error
    try:
        canonical_relative = resolved.relative_to(root).as_posix()
    except ValueError as error:
        raise ValueError(f"document path escapes the manifest directory: {path_value!r}") from error
    if not resolved.is_file():
        raise ValueError(f"document path is not a regular file: {path_value!r}")
    return resolved, canonical_relative


def resolve_dataset_documents(
    manifest_path: Path,
    manifest: Mapping[str, Any],
) -> list[ResolvedDocument]:
    """Resolve all document paths and attach byte-level provenance.

    Paths are resolved relative to the directory containing ``manifest_path``.
    Symlinks are followed only when their final target remains inside that
    directory.  The returned documents are deterministic by work, order, and
    document ID, regardless of the order used in the JSON array.
    """

    errors = validate_dataset_manifest(manifest)
    if errors:
        raise ValueError("invalid dataset manifest:\n- " + "\n- ".join(errors))

    resolved_documents: list[ResolvedDocument] = []
    for document in manifest["documents"]:
        path, relative_path = _resolve_relative_path(manifest_path, document["path"], manifest)
        raw = path.read_bytes()
        metadata = dict(document.get("metadata", {}))
        resolved_documents.append(
            ResolvedDocument(
                document_id=document["document_id"],
                path=path,
                relative_path=relative_path,
                work_id=document["work_id"],
                role=document["role"],
                encoding=document["encoding"],
                order=document["order"],
                metadata=metadata,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                byte_count=len(raw),
                format=document.get("format", DEFAULT_FORMAT),
                group_id=document.get("group_id"),
                split_group=document.get("split_group"),
                parent_document_id=document.get("parent_document_id"),
                exclude_from_training=document.get("exclude_from_training", False),
            )
        )
    return sorted(
        resolved_documents,
        key=lambda document: (document.work_id, document.order, document.document_id),
    )


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def dataset_manifest_fingerprint(
    manifest_path: Path,
    manifest: Mapping[str, Any],
) -> str:
    """Return a SHA-256 fingerprint for manifest metadata and source bytes."""

    documents = resolve_dataset_documents(manifest_path, manifest)
    dataset_metadata = {
        key: value
        for key, value in manifest.items()
        if key != "documents"
    }
    canonical = {
        "dataset": dataset_metadata,
        "documents": [
            document.to_record()
            for document in sorted(
                documents,
                key=lambda item: (item.document_id, item.relative_path),
            )
        ],
    }
    return hashlib.sha256(_canonical_json_bytes(canonical)).hexdigest()


def _audit_document(
    document: Mapping[str, Any], manifest_path: Path, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """Audit one document while retaining a useful record on decode failure."""

    record: dict[str, Any] = {
        "document_id": document.get("document_id"),
        "path": document.get("path"),
        "work_id": document.get("work_id"),
        "role": document.get("role"),
        "encoding": document.get("encoding"),
        "format": document.get("format", DEFAULT_FORMAT),
        "order": document.get("order"),
        "errors": [],
        "warnings": [],
    }
    try:
        path, relative_path = _resolve_relative_path(manifest_path, document["path"], manifest)
    except (FileNotFoundError, OSError, ValueError) as error:
        record["errors"].append(str(error))
        return record

    raw = path.read_bytes()
    record["path"] = relative_path
    record["byte_count"] = len(raw)
    record["source_sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode(document["encoding"], errors="strict")
    except (LookupError, UnicodeError) as error:
        record["errors"].append(f"could not decode document: {error}")
        return record

    lines = text.splitlines()
    record["character_count"] = len(text)
    record["line_count"] = len(lines)
    if not text:
        record["warnings"].append("document is empty")
    return record


def audit_dataset(manifest_path: Path) -> dict[str, Any]:
    """Audit every document in a manifest without changing source files."""

    manifest_path = Path(manifest_path)
    manifest = load_dataset_manifest(manifest_path)
    document_reports = [
        _audit_document(document, manifest_path, manifest) for document in manifest["documents"]
    ]
    errors = [
        f"documents[{index}]: {error}"
        for index, report in enumerate(document_reports)
        for error in report["errors"]
    ]
    warnings = [
        f"documents[{index}]: {warning}"
        for index, report in enumerate(document_reports)
        for warning in report["warnings"]
    ]
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": manifest["dataset_id"],
        "manifest": str(manifest_path.resolve()),
        "document_count": len(document_reports),
        "documents": document_reports,
        "errors": errors,
        "warnings": warnings,
    }
    if not errors:
        result["dataset_fingerprint"] = dataset_manifest_fingerprint(manifest_path, manifest)
    else:
        result["dataset_fingerprint"] = None
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit a literary dataset manifest and its source documents."
    )
    parser.add_argument("manifest", type=Path, help="Path to a dataset manifest JSON file")
    parser.add_argument("--output", type=Path, help="Optional path for a UTF-8 JSON report")
    args = parser.parse_args(argv)

    try:
        report = audit_dataset(args.manifest)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Could not audit dataset: {error}", file=sys.stderr)
        return 2

    rendered_report = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered_report, encoding="utf-8")
        print(f"Wrote dataset audit to {args.output}")
    else:
        print(rendered_report, end="")
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
