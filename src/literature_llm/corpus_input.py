"""Resolve heterogeneous literary corpus inputs into one dataset manifest.

The segmentation and splitters operate on one decoded document at a time.  This
module deliberately keeps input discovery and metadata separate from those
stages.  A dataset can therefore be a single text file, a directory of files,
or an explicit JSON manifest that maps several files to works.

No source text is copied into a :class:`DatasetSpec`.  The spec is an auditable
inventory and can be serialized to ``input-manifest.json``.  Readers use the
``DocumentSpec`` path and encoding to decode bytes strictly when processing a
document.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = "1.0"
DEFAULT_TEXT_EXTENSIONS = (".txt", ".text", ".md", ".markdown")
DEFAULT_IGNORED_BASENAMES = frozenset(
    {"readme", "readme.md", "license", "license.md", "notice", "contributing.md", "cover.md"}
)
_MANIFEST_KEYS = {
    "schema_version",
    "dataset_id",
    "root",
    "defaults",
    "documents",
    "works",
    "metadata",
    "collection_id",
    "language",
    "title",
    "source_license",
}
_DOCUMENT_KEYS = {
    "document_id",
    "id",
    "path",
    "work_id",
    "title",
    "encoding",
    "format",
    "paragraph_mode",
    "overrides",
    "metadata",
    # Compatibility fields used by the provenance-oriented dataset manifest.
    # They are kept in the resolved input inventory so downstream stages can
    # exclude non-training material without guessing from file names.
    "role",
    "order",
    "exclude_from_training",
    "heading_pattern",
    "heading_level",
    "sha256",
    "byte_count",
    "group_id",
    "split_group",
    "parent_document_id",
}
_WORK_KEYS = {"work_id", "id", "title", "order", "metadata"}
_ALLOWED_FORMATS = {"text", "plain_text", "markdown"}
ROLE_VALUES = {
    "primary_text", "preface", "front_matter", "afterword", "back_matter",
    "appendix", "metadata", "notes", "reference", "other",
}
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")


def _non_empty(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _safe_id(value: str, field_name: str) -> str:
    value = _non_empty(value, field_name)
    if not _ID_RE.fullmatch(value):
        raise ValueError(
            f"{field_name} must contain only letters, numbers, '.', '_', '/', or '-' "
            "and begin with a letter or number"
        )
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"document path must be inside dataset root: {path}") from error


def _default_document_id(path: Path, root: Path) -> str:
    relative = _relative_path(path, root)
    # A path-derived ID remains stable while a directory is reorganized only
    # when its relative path stays the same.  This is preferable to a numeric
    # discovery order, which changes whenever another file is added.
    stem = re.sub(r"[^A-Za-z0-9._/-]+", "-", relative)
    stem = stem.strip("-/.") or "document"
    return stem[:128]


def _default_dataset_id(path: Path) -> str:
    candidate = path.stem if path.is_file() else path.name
    candidate = re.sub(r"[^A-Za-z0-9._/-]+", "-", candidate).strip("-/.")
    return candidate or "literary-dataset"


@dataclass(frozen=True)
class WorkSpec:
    """A logical literary work that may contain one or more documents."""

    work_id: str
    title: str | None = None
    order: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"work_id": self.work_id}
        if self.title is not None:
            result["title"] = self.title
        if self.order is not None:
            result["order"] = self.order
        if self.metadata:
            result["metadata"] = self.metadata
        return result


@dataclass(frozen=True)
class DocumentSpec:
    """One source file and the metadata needed to decode and group it."""

    document_id: str
    path: Path
    work_id: str
    title: str | None = None
    encoding: str = "utf-8-sig"
    format: str = "text"
    paragraph_mode: str | None = None
    overrides: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    role: str = "primary_text"
    order: int = 0
    exclude_from_training: bool = False
    heading_pattern: str | None = None
    heading_level: int = 1
    group_id: str | None = None
    split_group: str | None = None
    parent_document_id: str | None = None

    def to_dict(self, root: Path | None = None) -> dict[str, Any]:
        path = self.path
        if root is not None:
            try:
                path_value = path.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                path_value = str(path)
        else:
            path_value = str(path)
        result: dict[str, Any] = {
            "document_id": self.document_id,
            "path": path_value,
            "work_id": self.work_id,
            "encoding": self.encoding,
            "format": self.format,
            "role": self.role,
            "order": self.order,
        }
        if self.exclude_from_training:
            result["exclude_from_training"] = True
        if self.title is not None:
            result["title"] = self.title
        if self.paragraph_mode is not None:
            result["paragraph_mode"] = self.paragraph_mode
        if self.heading_pattern is not None:
            result["heading_pattern"] = self.heading_pattern
        if self.heading_level != 1:
            result["heading_level"] = self.heading_level
        for key, value in (
            ("group_id", self.group_id),
            ("split_group", self.split_group),
            ("parent_document_id", self.parent_document_id),
        ):
            if value is not None:
                result[key] = value
        if self.overrides is not None:
            if root is not None:
                try:
                    result["overrides"] = (
                        self.overrides.resolve().relative_to(root.resolve()).as_posix()
                    )
                except ValueError:
                    result["overrides"] = str(self.overrides)
            else:
                result["overrides"] = str(self.overrides)
        if self.metadata:
            result["metadata"] = self.metadata
        return result


@dataclass(frozen=True)
class DocumentSnapshot:
    """A strict decoding result used by audit and segmentation adapters."""

    document_id: str
    work_id: str
    path: Path
    encoding: str
    format: str
    raw_sha256: str
    raw_byte_count: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    role: str = "primary_text"
    order: int = 0
    exclude_from_training: bool = False
    heading_pattern: str | None = None
    heading_level: int = 1

    @property
    def character_count(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "work_id": self.work_id,
            "path": str(self.path),
            "encoding": self.encoding,
            "format": self.format,
            "raw_sha256": self.raw_sha256,
            "raw_byte_count": self.raw_byte_count,
            "character_count": self.character_count,
            "metadata": self.metadata,
            "role": self.role,
            "order": self.order,
            "exclude_from_training": self.exclude_from_training,
        }


@dataclass(frozen=True)
class DatasetSpec:
    """Resolved dataset inventory independent of any segmentation strategy."""

    dataset_id: str
    root: Path
    documents: tuple[DocumentSpec, ...]
    works: tuple[WorkSpec, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    input_manifest_path: Path | None = None

    def __post_init__(self) -> None:
        _safe_id(self.dataset_id, "dataset_id")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported dataset input schema_version: {self.schema_version}")
        if not self.documents:
            raise ValueError("dataset must contain at least one document")
        document_ids = [document.document_id for document in self.documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("document_id values must be unique")
        work_ids = [work.work_id for work in self.works]
        if len(work_ids) != len(set(work_ids)):
            raise ValueError("work_id values must be unique")
        known_works = set(work_ids)
        for document in self.documents:
            _safe_id(document.document_id, "document_id")
            _safe_id(document.work_id, "work_id")
            if known_works and document.work_id not in known_works:
                raise ValueError(
                    f"document '{document.document_id}' refers to unknown work '{document.work_id}'"
                )
            if not document.path.is_file():
                raise ValueError(f"document path is not a file: {document.path}")
            if document.format not in _ALLOWED_FORMATS:
                raise ValueError(f"unsupported document format: {document.format}")
            if not document.encoding.strip():
                raise ValueError(f"document '{document.document_id}' has empty encoding")

    @property
    def document_ids(self) -> tuple[str, ...]:
        return tuple(document.document_id for document in self.documents)

    @property
    def work_ids(self) -> tuple[str, ...]:
        return tuple(work.work_id for work in self.works)

    def to_dict(self, *, include_file_fingerprints: bool = True) -> dict[str, Any]:
        documents = []
        for document in self.documents:
            item = document.to_dict(self.root)
            if include_file_fingerprints:
                raw = document.path.read_bytes()
                item["sha256"] = _hash_bytes(raw)
                item["byte_count"] = len(raw)
            documents.append(item)
        result: dict[str, Any] = {
            "schema_version": self.schema_version,
            "dataset_id": self.dataset_id,
            "root": str(self.root),
            "documents": documents,
            "works": [work.to_dict() for work in self.works],
        }
        if self.metadata:
            result["metadata"] = self.metadata
        return result

    def fingerprint(self) -> str:
        """Hash paths, metadata and source bytes into one input identity."""
        inventory = self.to_dict(include_file_fingerprints=True)
        inventory.pop("root", None)
        inventory["documents"] = sorted(
            inventory["documents"], key=lambda item: (item["document_id"], item["path"])
        )
        inventory["works"] = sorted(inventory["works"], key=lambda item: item["work_id"])
        # Absolute machine-specific roots must not change the identity of the
        # same manifest copied to another machine.
        return _hash_text(_canonical_json(inventory))

    def snapshots(self) -> tuple[DocumentSnapshot, ...]:
        return tuple(read_document(document) for document in self.documents)

    def write_manifest(self, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(include_file_fingerprints=True), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )


def read_document(document: DocumentSpec) -> DocumentSnapshot:
    """Read one document with strict decoding and no replacement characters."""
    raw = document.path.read_bytes()
    try:
        text = raw.decode(document.encoding, errors="strict")
    except (LookupError, UnicodeError) as error:
        raise ValueError(
            f"could not decode document '{document.document_id}' using {document.encoding}"
        ) from error
    return DocumentSnapshot(
        document_id=document.document_id,
        work_id=document.work_id,
        path=document.path,
        encoding=document.encoding,
        format=document.format,
        raw_sha256=_hash_bytes(raw),
        raw_byte_count=len(raw),
        text=text,
        metadata=document.metadata,
        role=document.role,
        order=document.order,
        exclude_from_training=document.exclude_from_training,
        heading_pattern=document.heading_pattern,
        heading_level=document.heading_level,
    )


def _validate_object(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be an object")
    return value


def _validate_metadata(value: Any, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be an object")
    return dict(value)


def _resolve_path(raw_path: str, base: Path) -> Path:
    path = Path(_non_empty(raw_path, "document.path"))
    if path.is_absolute():
        raise ValueError("manifest paths must be relative to root")
    resolved = (base / path).expanduser().resolve()
    try:
        resolved.relative_to(base.resolve())
    except ValueError as error:
        raise ValueError(f"manifest path escapes root: {raw_path}") from error
    return resolved


def _document_from_mapping(
    item: Mapping[str, Any],
    *,
    base: Path,
    defaults: Mapping[str, Any],
    seen_ids: set[str],
) -> DocumentSpec:
    unknown = set(item) - _DOCUMENT_KEYS
    if unknown:
        raise ValueError(f"document has unknown fields: {sorted(unknown)}")
    path_value = item.get("path")
    if path_value is None:
        raise ValueError("document.path is required")
    path = _resolve_path(path_value, base)
    if not path.is_file():
        raise ValueError(f"document path does not exist or is not a file: {path}")
    if "sha256" in item:
        expected_sha256 = item["sha256"]
        if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            raise ValueError(f"document '{item.get('document_id', item.get('id', path))}'.sha256 must be lowercase SHA-256 hex")
        actual_sha256 = _hash_bytes(path.read_bytes())
        if actual_sha256 != expected_sha256:
            raise ValueError(f"document '{item.get('document_id', item.get('id', path))}' SHA-256 does not match the manifest")
    if "byte_count" in item:
        byte_count = item["byte_count"]
        if not isinstance(byte_count, int) or isinstance(byte_count, bool) or byte_count < 0:
            raise ValueError("document.byte_count must be a non-negative integer")
        if path.stat().st_size != byte_count:
            raise ValueError(f"document '{item.get('document_id', item.get('id', path))}' byte_count does not match the manifest")
    document_id = item.get("document_id", item.get("id"))
    if document_id is None:
        document_id = _default_document_id(path, base)
    document_id = _safe_id(str(document_id), "document_id")
    if document_id in seen_ids:
        raise ValueError(f"duplicate document_id: {document_id}")
    seen_ids.add(document_id)
    work_id = item.get("work_id")
    # A manifest must opt into work merging explicitly.  A discovered file is
    # its own work by default, which avoids treating volume files as unrelated
    # works or accidentally leaking the same work across evaluation splits.
    if work_id is None:
        work_id = document_id
    work_id = _safe_id(str(work_id), "work_id")
    encoding = item.get("encoding", defaults.get("encoding", "utf-8-sig"))
    encoding = _non_empty(encoding, "document.encoding")
    document_format = item.get("format", defaults.get("format", "text"))
    document_format = _non_empty(document_format, "document.format").lower()
    if document_format not in _ALLOWED_FORMATS:
        raise ValueError(
            f"document '{document_id}' has unsupported format '{document_format}', "
            f"supported formats are {sorted(_ALLOWED_FORMATS)}"
        )
    paragraph_mode = item.get("paragraph_mode", defaults.get("paragraph_mode"))
    if paragraph_mode is not None:
        paragraph_mode = _non_empty(paragraph_mode, "document.paragraph_mode")
        if paragraph_mode not in {"blank", "line"}:
            raise ValueError("document.paragraph_mode must be 'blank' or 'line'")
    overrides = item.get("overrides", defaults.get("overrides"))
    overrides_path = None
    if overrides is not None:
        overrides_path = _resolve_path(overrides, base)
        if not overrides_path.is_file():
            raise ValueError(f"document overrides path does not exist: {overrides_path}")
    title = item.get("title")
    if title is not None:
        title = _non_empty(title, "document.title")
    metadata = _validate_metadata(item.get("metadata"), f"document '{document_id}'.metadata")
    role = item.get("role", defaults.get("role", "primary_text"))
    role = _non_empty(role, f"document '{document_id}'.role")
    if role not in ROLE_VALUES:
        raise ValueError(
            f"document '{document_id}' has unsupported role '{role}', "
            f"supported roles are {sorted(ROLE_VALUES)}"
        )
    order = item.get("order", defaults.get("order", 0))
    if not isinstance(order, int) or isinstance(order, bool) or order < 0:
        raise ValueError(f"document '{document_id}'.order must be a non-negative integer")
    exclude_from_training = item.get(
        "exclude_from_training", defaults.get("exclude_from_training", False)
    )
    if not isinstance(exclude_from_training, bool):
        raise ValueError(f"document '{document_id}'.exclude_from_training must be a boolean")
    heading_pattern = item.get("heading_pattern", defaults.get("heading_pattern"))
    if heading_pattern is not None:
        heading_pattern = _non_empty(heading_pattern, f"document '{document_id}'.heading_pattern")
    heading_level = item.get("heading_level", defaults.get("heading_level", 1))
    if not isinstance(heading_level, int) or isinstance(heading_level, bool) or heading_level < 1:
        raise ValueError(f"document '{document_id}'.heading_level must be a positive integer")
    optional_ids: dict[str, str | None] = {}
    for field_name in ("group_id", "split_group", "parent_document_id"):
        value = item.get(field_name)
        if value is not None:
            optional_ids[field_name] = _safe_id(str(value), f"document '{document_id}'.{field_name}")
        else:
            optional_ids[field_name] = None
    return DocumentSpec(
        document_id=document_id,
        path=path,
        work_id=work_id,
        title=title,
        encoding=encoding,
        format=document_format,
        paragraph_mode=paragraph_mode,
        overrides=overrides_path,
        metadata=metadata,
        role=role,
        order=order,
        exclude_from_training=exclude_from_training,
        heading_pattern=heading_pattern,
        heading_level=heading_level,
        group_id=optional_ids["group_id"],
        split_group=optional_ids["split_group"],
        parent_document_id=optional_ids["parent_document_id"],
    )


def _works_from_manifest(
    raw_works: Any,
    documents: tuple[DocumentSpec, ...],
) -> tuple[WorkSpec, ...]:
    if raw_works is None:
        # Explicit work_id values in the documents are sufficient.  Keep a
        # stable inventory for every logical work in first-document order.
        seen: dict[str, WorkSpec] = {}
        for document in documents:
            seen.setdefault(document.work_id, WorkSpec(document.work_id))
        return tuple(seen.values())
    if isinstance(raw_works, dict):
        # A compact mapping form is accepted as a convenience:
        # {"work-id": {"title": "...", "order": 1}}.
        iterable = []
        for work_id, value in raw_works.items():
            item = _validate_object(value, f"works.{work_id}")
            iterable.append({"work_id": work_id, **item})
    elif isinstance(raw_works, list):
        iterable = raw_works
    else:
        raise ValueError("works must be an array or object")
    result: list[WorkSpec] = []
    ids: set[str] = set()
    for index, value in enumerate(iterable):
        item = _validate_object(value, f"works[{index}]")
        unknown = set(item) - _WORK_KEYS
        if unknown:
            raise ValueError(f"work has unknown fields: {sorted(unknown)}")
        work_id = item.get("work_id", item.get("id"))
        work_id = _safe_id(str(work_id), f"works[{index}].work_id")
        if work_id in ids:
            raise ValueError(f"duplicate work_id: {work_id}")
        ids.add(work_id)
        title = item.get("title")
        if title is not None:
            title = _non_empty(title, f"works[{index}].title")
        order = item.get("order")
        if order is not None and (
            not isinstance(order, int) or isinstance(order, bool)
        ):
            raise ValueError(f"works[{index}].order must be an integer")
        metadata = _validate_metadata(item.get("metadata"), f"works[{index}].metadata")
        result.append(WorkSpec(work_id, title, order, metadata))
    expected = {document.work_id for document in documents}
    unknown_documents = expected - ids
    if unknown_documents:
        raise ValueError(
            "works is missing work_id values used by documents: "
            + ", ".join(sorted(unknown_documents))
        )
    return tuple(result)


def load_dataset_manifest(path: Path) -> DatasetSpec:
    """Load an explicit UTF-8 JSON dataset manifest."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"dataset manifest does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read dataset manifest '{path}': {error}") from error
    payload = _validate_object(payload, "dataset manifest")
    unknown = set(payload) - _MANIFEST_KEYS
    if unknown:
        raise ValueError(f"dataset manifest has unknown fields: {sorted(unknown)}")
    schema_version = payload.get("schema_version", SCHEMA_VERSION)
    if schema_version != SCHEMA_VERSION:
        raise ValueError(f"unsupported dataset input schema_version: {schema_version}")
    dataset_id = _safe_id(str(payload.get("dataset_id", path.stem)), "dataset_id")
    root_value = payload.get("root", ".")
    root = Path(_non_empty(root_value, "root"))
    if not root.is_absolute():
        root = path.parent / root
    root = root.expanduser().resolve()
    defaults = _validate_object(payload.get("defaults", {}), "defaults")
    if set(defaults) - {
        "encoding",
        "format",
        "paragraph_mode",
        "overrides",
        "role",
        "order",
        "exclude_from_training",
        "heading_pattern",
        "heading_level",
    }:
        raise ValueError("dataset manifest.defaults has unknown fields")
    raw_documents = payload.get("documents")
    if not isinstance(raw_documents, list) or not raw_documents:
        raise ValueError("dataset manifest.documents must be a non-empty array")
    seen_ids: set[str] = set()
    document_items: list[DocumentSpec] = []
    for index, item in enumerate(raw_documents):
        document_items.append(
            _document_from_mapping(
                _validate_object(item, f"documents[{index}]"),
                base=root,
                defaults=defaults,
                seen_ids=seen_ids,
            )
        )
    documents = tuple(document_items)
    works = _works_from_manifest(payload.get("works"), documents)
    metadata = _validate_metadata(payload.get("metadata"), "dataset manifest.metadata")
    for key in ("collection_id", "language", "title", "source_license"):
        if key in payload:
            metadata[key] = payload[key]
    return DatasetSpec(
        dataset_id=dataset_id,
        root=root,
        documents=documents,
        works=works,
        metadata=metadata,
        schema_version=schema_version,
        input_manifest_path=path,
    )


def _matches_any(path: Path, root: Path, patterns: Iterable[str]) -> bool:
    relative = _relative_path(path, root)
    return any(fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(path.name, pattern) for pattern in patterns)


def discover_directory(
    root: Path,
    *,
    dataset_id: str | None = None,
    encoding: str = "utf-8-sig",
    extensions: Iterable[str] = DEFAULT_TEXT_EXTENSIONS,
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    recursive: bool = True,
) -> DatasetSpec:
    """Discover text files without guessing that sibling files share a work.

    Every discovered file receives its own ``work_id``.  A manifest should be
    used when files are volumes, chapters, translations, or alternate versions
    of one work.
    """
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"dataset directory does not exist: {root}")
    normalized_extensions = set()
    for extension in extensions:
        extension = _non_empty(extension, "extensions item").lower()
        normalized_extensions.add(extension if extension.startswith(".") else "." + extension)
    include_patterns = tuple(include or ())
    exclude_patterns = tuple(exclude or ())
    iterator = root.rglob("*") if recursive else root.glob("*")
    paths = []
    for path in iterator:
        if not path.is_file() or path.name.startswith("."):
            continue
        if not include_patterns and path.name.lower() in DEFAULT_IGNORED_BASENAMES:
            continue
        if path.suffix.lower() not in normalized_extensions:
            continue
        relative = _relative_path(path, root)
        if include_patterns and not _matches_any(path, root, include_patterns):
            continue
        if exclude_patterns and _matches_any(path, root, exclude_patterns):
            continue
        if any(part.startswith(".") for part in Path(relative).parts):
            continue
        paths.append(path.resolve())
    paths.sort(key=lambda item: _relative_path(item, root))
    if not paths:
        raise ValueError(f"no supported text files found in dataset directory: {root}")
    documents: list[DocumentSpec] = []
    used_ids: set[str] = set()
    for index, path in enumerate(paths):
        document_id = _default_document_id(path, root)
        if document_id in used_ids:
            suffix = 2
            candidate = document_id
            while candidate in used_ids:
                suffix += 1
                candidate = f"{document_id}-{suffix}"
            document_id = candidate
        used_ids.add(document_id)
        documents.append(
            DocumentSpec(
                document_id=document_id,
                path=path,
                work_id=document_id,
                title=path.stem,
                encoding=encoding,
                format="text",
                order=index,
            )
        )
    dataset_id = _safe_id(dataset_id or _default_dataset_id(root), "dataset_id")
    works = tuple(WorkSpec(document.work_id, document.title) for document in documents)
    return DatasetSpec(dataset_id, root, tuple(documents), works)


def resolve_dataset_input(
    source: Path,
    *,
    dataset_id: str | None = None,
    manifest_path: Path | None = None,
    encoding: str = "utf-8-sig",
    extensions: Iterable[str] = DEFAULT_TEXT_EXTENSIONS,
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    recursive: bool = True,
) -> DatasetSpec:
    """Resolve a file, directory, or explicit JSON dataset manifest.

    ``manifest_path`` is preferred for a directory when logical works contain
    multiple files.  A JSON source is treated as a manifest only when it has a
    top-level ``documents`` array.  Other JSON files are rejected rather than
    silently interpreted as text.
    """
    source = source.expanduser().resolve()
    if manifest_path is not None:
        return load_dataset_manifest(manifest_path)
    if source.is_dir():
        return discover_directory(
            source,
            dataset_id=dataset_id,
            encoding=encoding,
            extensions=extensions,
            include=include,
            exclude=exclude,
            recursive=recursive,
        )
    if not source.is_file():
        raise ValueError(f"dataset source does not exist: {source}")
    if source.suffix.lower() == ".json":
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("documents"), list):
            return load_dataset_manifest(source)
    document_id = _default_document_id(source, source.parent)
    document = DocumentSpec(
        document_id=document_id,
        path=source,
        work_id=document_id,
        title=source.stem,
        encoding=encoding,
        format="text",
        order=0,
    )
    return DatasetSpec(
        dataset_id=_safe_id(dataset_id or _default_dataset_id(source), "dataset_id"),
        root=source.parent,
        documents=(document,),
        works=(WorkSpec(document.work_id, document.title),),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve a literary dataset into an auditable input manifest.")
    parser.add_argument("source", type=Path, help="text file, directory, or JSON dataset manifest")
    parser.add_argument("--dataset-id")
    parser.add_argument("--manifest", type=Path, help="explicit JSON dataset manifest")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--include", action="append", help="directory glob, repeatable")
    parser.add_argument("--exclude", action="append", help="directory glob, repeatable")
    parser.add_argument("--non-recursive", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        dataset = resolve_dataset_input(
            args.source,
            dataset_id=args.dataset_id,
            manifest_path=args.manifest,
            encoding=args.encoding,
            include=args.include,
            exclude=args.exclude,
            recursive=not args.non_recursive,
        )
        dataset.write_manifest(args.output)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        print(f"Could not resolve dataset input: {error}", file=sys.stderr)
        return 2
    print(f"Resolved {len(dataset.documents)} documents and {len(dataset.works)} works")
    print(f"Input fingerprint: {dataset.fingerprint()}")
    print(f"Wrote manifest to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
