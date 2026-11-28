from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


CANONICAL_FIELDS = (
    "video_id",
    "frame",
    "bb_left",
    "bb_top",
    "bb_width",
    "bb_height",
    "class",
)
INTEGER_FIELDS = {"video_id", "frame", "class", "track_id"}
FLOAT_FIELDS = {"bb_left", "bb_top", "bb_width", "bb_height"}


class DataValidationError(ValueError):
    """Raised when input data cannot be trusted."""


class AnnotationParseError(DataValidationError):
    def __init__(self, path: Path, line_number: int, reason: str, values: Sequence[str] | None = None):
        self.path = Path(path)
        self.line_number = line_number
        self.reason = reason
        self.values = list(values or [])
        super().__init__(f"{self.path}:{line_number}: {reason}; values={self.values!r}")


@dataclass(frozen=True, slots=True)
class Annotation:
    video_id: int
    frame: int
    bb_left: float
    bb_top: float
    bb_width: float
    bb_height: float
    class_id: int
    track_id: int | None = None
    source_file: str = ""
    source_line: int = 0

    def identity(self) -> tuple[Any, ...]:
        return (
            self.video_id,
            self.frame,
            self.bb_left,
            self.bb_top,
            self.bb_width,
            self.bb_height,
            self.class_id,
            self.track_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ClassProfile:
    name: str
    names: dict[int, str]
    source_ids: tuple[int, ...]
    source_to_yolo_map: dict[int, int]
    violation_classes: tuple[str, ...]

    @property
    def original_to_yolo(self) -> dict[int, int]:
        """Backward-compatible alias used by the legacy AI City converter."""
        return dict(self.source_to_yolo_map)

    @property
    def declared_original_ids(self) -> tuple[int, ...]:
        """Backward-compatible alias for existing audit code and tests."""
        return self.source_ids

    def yolo_id(self, original_id: int) -> int:
        try:
            return self.source_to_yolo_map[original_id]
        except KeyError as exc:
            raise DataValidationError(
                f"Original class id {original_id} is not declared by profile {self.name!r}"
            ) from exc


def natural_sort_key(value: str | Path) -> tuple[tuple[int, Any], ...]:
    """Return a deterministic, case-insensitive alphanumeric sort key."""
    text = Path(value).name if isinstance(value, Path) else str(value)
    return tuple((0, int(part)) if part.isdigit() else (1, part.casefold()) for part in re.split(r"(\d+)", text))


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_class_profile(config_path: str | Path, profile_name: str | None = None) -> ClassProfile:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    selected = profile_name or config.get("active_profile")
    if not selected:
        raise DataValidationError(
            f"No active class profile in {path}. Verify the licensed dataset, then set "
            "active_profile to aicity_2023_7 or aicity_2024_9, or pass --profile."
        )
    profiles = config.get("profiles") or {}
    if selected not in profiles:
        raise DataValidationError(f"Unknown class profile {selected!r} in {path}")
    raw = profiles[selected]
    if raw.get("enabled", True) is not True:
        reason = raw.get("blocking_reason", "profile has not been approved")
        raise DataValidationError(f"Class profile {selected!r} is disabled: {reason}")
    names = {int(key): str(value) for key, value in (raw.get("names") or {}).items()}
    expected = list(range(len(names)))
    if sorted(names) != expected:
        raise DataValidationError(f"YOLO ids must be contiguous from 0; got {sorted(names)}")
    if len(set(names.values())) != len(names):
        raise DataValidationError("Class names must be unique")
    source_ids = tuple(
        int(item) for item in raw.get("source_ids", raw.get("declared_original_ids", []))
    )
    raw_mapping = raw.get("source_to_yolo")
    if raw_mapping is None:
        if source_ids != tuple(range(1, len(names) + 1)):
            raise DataValidationError(
                "Profiles without source_to_yolo must use contiguous one-based source ids; "
                f"got {source_ids}"
            )
        source_to_yolo = {source_id: source_id - 1 for source_id in source_ids}
    else:
        source_to_yolo = {int(key): int(value) for key, value in raw_mapping.items()}
        if set(source_to_yolo) != set(source_ids):
            raise DataValidationError("source_to_yolo keys must exactly match source_ids")
        if sorted(source_to_yolo.values()) != expected:
            raise DataValidationError("source_to_yolo values must be a one-to-one mapping onto YOLO ids")
    violations = tuple(str(item) for item in raw.get("violation_classes", []))
    unknown_violations = sorted(set(violations) - set(names.values()))
    if unknown_violations:
        raise DataValidationError(f"Unknown violation classes: {unknown_violations}")
    return ClassProfile(selected, names, source_ids, source_to_yolo, violations)


def parse_schema(schema: str | Sequence[str] | None, column_count: int) -> tuple[str, ...]:
    if schema is None:
        if column_count == 7:
            return CANONICAL_FIELDS
        raise DataValidationError(
            f"A {column_count}-column annotation without a header is ambiguous. "
            "Pass an explicit comma-separated --schema, for example "
            "video_id,frame,bb_left,bb_top,bb_width,bb_height,class,track_id."
        )
    fields = tuple(part.strip() for part in (schema.split(",") if isinstance(schema, str) else schema))
    if len(fields) != column_count:
        raise DataValidationError(f"Schema has {len(fields)} fields but row has {column_count} columns")
    if len(set(fields)) != len(fields):
        raise DataValidationError("Schema contains duplicate field names")
    missing = [field for field in CANONICAL_FIELDS if field not in fields]
    if missing:
        raise DataValidationError(f"Schema is missing required fields: {missing}")
    unknown = sorted(set(fields) - set(CANONICAL_FIELDS) - {"track_id"})
    if unknown:
        raise DataValidationError(f"Unsupported annotation fields: {unknown}")
    return fields


def _looks_like_header(row: Sequence[str]) -> bool:
    normalized = {value.strip().lower() for value in row}
    return set(CANONICAL_FIELDS).issubset(normalized)


def _parse_int(value: str, field: str) -> int:
    try:
        number = float(value)
    except ValueError as exc:
        raise DataValidationError(f"{field} must be an integer, got {value!r}") from exc
    if not math.isfinite(number) or not number.is_integer():
        raise DataValidationError(f"{field} must be a finite integer, got {value!r}")
    return int(number)


def _parse_float(value: str, field: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise DataValidationError(f"{field} must be numeric, got {value!r}") from exc
    if not math.isfinite(number):
        raise DataValidationError(f"{field} must be finite, got {value!r}")
    return number


def parse_annotation_file(
    path: str | Path,
    *,
    schema: str | Sequence[str] | None = None,
    strict: bool = True,
) -> tuple[list[Annotation], list[dict[str, Any]]]:
    """Parse AI City annotations; never guesses an eight-column schema."""
    source = Path(path)
    annotations: list[Annotation] = []
    errors: list[dict[str, Any]] = []
    resolved_schema: tuple[str, ...] | None = None
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for line_number, raw_row in enumerate(reader, start=1):
            row = [value.strip() for value in raw_row]
            if not row or all(not value for value in row):
                continue
            if resolved_schema is None:
                if _looks_like_header(row):
                    resolved_schema = parse_schema(tuple(value.lower() for value in row), len(row))
                    continue
                try:
                    resolved_schema = parse_schema(schema, len(row))
                except DataValidationError as exc:
                    raise AnnotationParseError(source, line_number, str(exc), row) from exc
            if len(row) != len(resolved_schema):
                error = AnnotationParseError(
                    source, line_number, f"Expected {len(resolved_schema)} columns, got {len(row)}", row
                )
                if strict:
                    raise error
                errors.append({"file": str(source), "line": line_number, "reason": error.reason, "values": row})
                continue
            values = dict(zip(resolved_schema, row, strict=True))
            try:
                parsed_ints = {field: _parse_int(values[field], field) for field in INTEGER_FIELDS if field in values}
                parsed_floats = {field: _parse_float(values[field], field) for field in FLOAT_FIELDS}
                if parsed_ints["video_id"] < 1:
                    raise DataValidationError("video_id must start at 1")
                if parsed_ints["frame"] < 1:
                    raise DataValidationError("frame must start at 1")
                annotation = Annotation(
                    video_id=parsed_ints["video_id"],
                    frame=parsed_ints["frame"],
                    bb_left=parsed_floats["bb_left"],
                    bb_top=parsed_floats["bb_top"],
                    bb_width=parsed_floats["bb_width"],
                    bb_height=parsed_floats["bb_height"],
                    class_id=parsed_ints["class"],
                    track_id=parsed_ints.get("track_id"),
                    source_file=str(source),
                    source_line=line_number,
                )
            except DataValidationError as exc:
                error = AnnotationParseError(source, line_number, str(exc), row)
                if strict:
                    raise error from exc
                errors.append({"file": str(source), "line": line_number, "reason": str(exc), "values": row})
                continue
            annotations.append(annotation)
    if resolved_schema is None:
        raise DataValidationError(f"Annotation file is empty: {source}")
    return annotations, errors


def build_video_manifest(video_dir: str | Path, extensions: Iterable[str] = (".mp4", ".avi", ".mov", ".mkv")) -> list[dict[str, Any]]:
    root = Path(video_dir)
    allowed = {extension.casefold() for extension in extensions}
    videos = sorted(
        (path for path in root.iterdir() if path.is_file() and path.suffix.casefold() in allowed),
        key=natural_sort_key,
    )
    return [
        {
            "video_id": index,
            "filename": path.name,
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
        }
        for index, path in enumerate(videos, start=1)
    ]


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

