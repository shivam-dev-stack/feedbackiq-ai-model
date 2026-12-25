"""Strict validator for FeedbackIQ JSONL annotation files.

Uses ``schemas/annotation_v1.json`` as the single source of truth for schema
version, required fields, enums, and patterns, and validates every record
against the authoritative cleaned Parquet dataset without silent coercion.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any

import pandas as pd

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "schemas" / "annotation_v1.json"
DEFAULT_SOURCE_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "app_reviews_clean.parquet"
)
DEFAULT_ANNOTATIONS_PATH = PROJECT_ROOT / "datasets" / "annotated" / "pilot_20.jsonl"

_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NON_SPECIFIC_EMOTIONS = frozenset({"none", "unclear"})
_NON_SPECIFIC_ASPECTS = frozenset({"not_applicable"})
_NON_SPECIFIC_INTENTS = frozenset({"unclear"})
_DIMENSION_TO_FIELD = {
    "sentiment": "sentiment",
    "emotion": "emotions",
    "aspect": "aspects",
    "topic": "topics",
    "feedback_intent": "feedback_intents",
}


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation failure tied to a line/record and field."""

    line_number: int | None
    record_id: str | None
    field: str
    message: str

    def format(self) -> str:
        loc = f"line {self.line_number}" if self.line_number is not None else "record"
        rid = f" [{self.record_id[:12]}]" if self.record_id else ""
        return f"{loc}{rid} {self.field}: {self.message}"


@dataclass(frozen=True)
class SourceRecord:
    """Authoritative source record loaded from app_reviews_clean.parquet."""

    record_id: str
    package_name: str
    review: str
    date: str
    star: int


@dataclass(frozen=True)
class SchemaSpec:
    """Parsed constraints extracted from schemas/annotation_v1.json."""

    version: str
    required_fields: frozenset[str]
    allowed_fields: frozenset[str]
    record_id_pattern: re.Pattern[str]
    sentiment_values: frozenset[str]
    emotion_values: frozenset[str]
    aspect_values: frozenset[str]
    intent_values: frozenset[str]
    topic_pattern: re.Pattern[str]
    topic_min_len: int
    topic_max_len: int
    confidence_values: frozenset[str]
    status_values: frozenset[str]
    evidence_required: frozenset[str]
    evidence_allowed: frozenset[str]
    evidence_dimensions: frozenset[str]
    metadata_required: frozenset[str]
    metadata_allowed: frozenset[str]
    source_required: frozenset[str]
    source_allowed: frozenset[str]
    sample_meta_required: frozenset[str]
    sample_meta_allowed: frozenset[str]
    sample_type_const: str


def load_schema_spec(schema_path: Path = DEFAULT_SCHEMA_PATH) -> SchemaSpec:
    """Load and parse validation rules directly from annotation_v1.json."""
    if not schema_path.exists():
        raise FileNotFoundError(f"Annotation schema not found: {schema_path}")
    raw = json.loads(schema_path.read_text(encoding="utf-8"))
    props = raw["properties"]
    defs = raw["$defs"]
    ev_def = defs["evidence_span"]
    meta_def = defs["annotator_metadata"]
    src_def = defs["source_context"]
    sample_def = src_def["properties"]["sample_metadata"]
    topic_items = props["topics"]["items"]

    return SchemaSpec(
        version=str(props["schema_version"]["const"]),
        required_fields=frozenset(raw["required"]),
        allowed_fields=frozenset(props.keys()),
        record_id_pattern=re.compile(props["record_id"]["pattern"]),
        sentiment_values=frozenset(v for v in props["sentiment"]["enum"] if v is not None),
        emotion_values=frozenset(props["emotions"]["items"]["enum"]),
        aspect_values=frozenset(props["aspects"]["items"]["enum"]),
        intent_values=frozenset(props["feedback_intents"]["items"]["enum"]),
        topic_pattern=re.compile(topic_items["pattern"]),
        topic_min_len=int(topic_items["minLength"]),
        topic_max_len=int(topic_items["maxLength"]),
        confidence_values=frozenset(v for v in props["confidence"]["enum"] if v is not None),
        status_values=frozenset(props["annotation_status"]["enum"]),
        evidence_required=frozenset(ev_def["required"]),
        evidence_allowed=frozenset(ev_def["properties"].keys()),
        evidence_dimensions=frozenset(ev_def["properties"]["dimension"]["enum"]),
        metadata_required=frozenset(meta_def["required"]),
        metadata_allowed=frozenset(meta_def["properties"].keys()),
        source_required=frozenset(src_def["required"]),
        source_allowed=frozenset(src_def["properties"].keys()),
        sample_meta_required=frozenset(sample_def["required"]),
        sample_meta_allowed=frozenset(sample_def["properties"].keys()),
        sample_type_const=str(sample_def["properties"]["sample_type"]["const"]),
    )


def load_source_index(source_path: Path = DEFAULT_SOURCE_PATH) -> dict[str, SourceRecord]:
    """Load authoritative cleaned records keyed by record_id."""
    if not source_path.exists():
        raise FileNotFoundError(f"Source dataset not found: {source_path}")
    required = ("record_id", "package_name", "review", "date", "star")
    df = pd.read_parquet(source_path, columns=list(required))
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Source dataset missing required column(s): {missing}")

    index: dict[str, SourceRecord] = {}
    for row in df.itertuples(index=False):
        date_val = row.date
        if isinstance(date_val, pd.Timestamp):
            date_iso = date_val.strftime("%Y-%m-%d")
        elif hasattr(date_val, "strftime"):
            date_iso = date_val.strftime("%Y-%m-%d")
        else:
            date_iso = str(date_val)
        rid = str(row.record_id)
        index[rid] = SourceRecord(
            record_id=rid,
            package_name=str(row.package_name),
            review=str(row.review),
            date=date_iso,
            star=int(row.star),
        )
    return index


def _is_strict_int(value: object) -> bool:
    """Return True only for ints, explicitly rejecting booleans."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_iso_datetime(value: str) -> bool:
    """Validate an ISO-8601 date-time string (accepting trailing 'Z')."""
    if "T" not in value and " " not in value:
        return False
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        datetime.fromisoformat(normalized)
        return True
    except ValueError:
        return False


def _validate_multilabel_enum(
    value: object,
    *,
    field: str,
    allowed: frozenset[str],
    issues: list[ValidationIssue],
    line_number: int | None,
    record_id: str | None,
) -> list[str]:
    """Validate a unique list of strictly matching enum strings."""
    if not isinstance(value, list):
        issues.append(
            ValidationIssue(
                line_number, record_id, field, f"must be an array, got {type(value).__name__}"
            )
        )
        return []

    seen: set[str] = set()
    valid_items: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    f"{field}[{idx}]",
                    f"must be a string, got {type(item).__name__}",
                )
            )
            continue
        if item not in allowed:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    f"{field}[{idx}]",
                    f"invalid label {item!r}; allowed values: {sorted(allowed)}",
                )
            )
            continue
        if item in seen:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    f"{field}[{idx}]",
                    f"duplicate label {item!r} in multi-label array",
                )
            )
            continue
        seen.add(item)
        valid_items.append(item)
    return valid_items


def _validate_topics(
    value: object,
    *,
    spec: SchemaSpec,
    issues: list[ValidationIssue],
    line_number: int | None,
    record_id: str | None,
) -> list[str]:
    """Validate normalized unique snake_case topic identifiers."""
    if not isinstance(value, list):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "topics",
                f"must be an array, got {type(value).__name__}",
            )
        )
        return []

    seen: set[str] = set()
    valid_items: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    f"topics[{idx}]",
                    f"must be a string, got {type(item).__name__}",
                )
            )
            continue
        if not (spec.topic_min_len <= len(item) <= spec.topic_max_len):
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    f"topics[{idx}]",
                    f"topic {item!r} length must be between {spec.topic_min_len} and {spec.topic_max_len}",
                )
            )
            continue
        if not spec.topic_pattern.fullmatch(item):
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    f"topics[{idx}]",
                    f"topic {item!r} must match normalized snake_case pattern {spec.topic_pattern.pattern!r}",
                )
            )
            continue
        if item in seen:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    f"topics[{idx}]",
                    f"duplicate topic {item!r}",
                )
            )
            continue
        seen.add(item)
        valid_items.append(item)
    return valid_items


def _validate_metadata(
    metadata: object,
    *,
    spec: SchemaSpec,
    issues: list[ValidationIssue],
    line_number: int | None,
    record_id: str | None,
) -> None:
    if not isinstance(metadata, dict):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "annotator_metadata",
                f"must be an object, got {type(metadata).__name__}",
            )
        )
        return

    missing = sorted(spec.metadata_required - set(metadata.keys()))
    if missing:
        issues.append(
            ValidationIssue(
                line_number, record_id, "annotator_metadata", f"missing field(s): {missing}"
            )
        )
    extra = sorted(set(metadata.keys()) - spec.metadata_allowed)
    if extra:
        issues.append(
            ValidationIssue(
                line_number, record_id, "annotator_metadata", f"unexpected field(s): {extra}"
            )
        )

    for id_field in ("annotator_id", "reviewed_by", "adjudicated_by"):
        val = metadata.get(id_field)
        if val is not None and (not isinstance(val, str) or not val.strip()):
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    f"annotator_metadata.{id_field}",
                    "must be null or a non-empty string",
                )
            )
    for ts_field in ("annotated_at", "reviewed_at", "adjudicated_at"):
        val = metadata.get(ts_field)
        if val is None:
            continue
        if not isinstance(val, str) or not _is_valid_iso_datetime(val):
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    f"annotator_metadata.{ts_field}",
                    f"invalid ISO-8601 date-time: {val!r}",
                )
            )


def _validate_source_context(
    source_obj: object,
    *,
    source_record: SourceRecord | None,
    spec: SchemaSpec,
    issues: list[ValidationIssue],
    line_number: int | None,
    record_id: str | None,
) -> None:
    if not isinstance(source_obj, dict):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "source",
                f"must be an object, got {type(source_obj).__name__}",
            )
        )
        return

    missing = sorted(spec.source_required - set(source_obj.keys()))
    if missing:
        issues.append(
            ValidationIssue(line_number, record_id, "source", f"missing field(s): {missing}")
        )
    extra = sorted(set(source_obj.keys()) - spec.source_allowed)
    if extra:
        issues.append(
            ValidationIssue(line_number, record_id, "source", f"unexpected field(s): {extra}")
        )

    if "date" in source_obj and (
        not isinstance(source_obj["date"], str) or not _DATE_PATTERN.fullmatch(source_obj["date"])
    ):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "source.date",
                f"must match YYYY-MM-DD, got {source_obj['date']!r}",
            )
        )
    if "star" in source_obj and (
        not _is_strict_int(source_obj["star"]) or not (1 <= source_obj["star"] <= 5)
    ):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "source.star",
                f"must be an integer in 1..5, got {source_obj['star']!r}",
            )
        )

    if source_record is not None:
        if source_obj.get("review") != source_record.review:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "source.review",
                    "does not match authoritative original review text in source dataset",
                )
            )
        if source_obj.get("package_name") != source_record.package_name:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "source.package_name",
                    f"expected {source_record.package_name!r}, got {source_obj.get('package_name')!r}",
                )
            )
        if source_obj.get("date") != source_record.date:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "source.date",
                    f"expected {source_record.date!r}, got {source_obj.get('date')!r}",
                )
            )
        if source_obj.get("star") != source_record.star:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "source.star",
                    f"expected {source_record.star!r}, got {source_obj.get('star')!r}",
                )
            )

    if "sample_metadata" in source_obj:
        sample_meta = source_obj["sample_metadata"]
        if not isinstance(sample_meta, dict):
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "source.sample_metadata",
                    f"must be an object, got {type(sample_meta).__name__}",
                )
            )
            return
        sm_missing = sorted(spec.sample_meta_required - set(sample_meta.keys()))
        if sm_missing:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "source.sample_metadata",
                    f"missing field(s): {sm_missing}",
                )
            )
        sm_extra = sorted(set(sample_meta.keys()) - spec.sample_meta_allowed)
        if sm_extra:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "source.sample_metadata",
                    f"unexpected field(s): {sm_extra}",
                )
            )
        if sample_meta.get("sample_type") != spec.sample_type_const:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "source.sample_metadata.sample_type",
                    f"expected {spec.sample_type_const!r}, got {sample_meta.get('sample_type')!r}",
                )
            )
        if sample_meta.get("statistically_representative") is not False:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "source.sample_metadata.statistically_representative",
                    "pilot sample must explicitly set statistically_representative=false",
                )
            )
        sel_idx = sample_meta.get("selection_index")
        if not _is_strict_int(sel_idx) or sel_idx < 1:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "source.sample_metadata.selection_index",
                    f"must be a positive integer, got {sel_idx!r}",
                )
            )
        sel_bucket = sample_meta.get("selection_bucket")
        if not isinstance(sel_bucket, str) or not sel_bucket.strip():
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "source.sample_metadata.selection_bucket",
                    "must be a non-empty string",
                )
            )


def _validate_evidence(
    evidence: object,
    *,
    record: Mapping[str, Any],
    source_record: SourceRecord | None,
    spec: SchemaSpec,
    issues: list[ValidationIssue],
    line_number: int | None,
    record_id: str | None,
) -> list[dict[str, Any]]:
    if not isinstance(evidence, list):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "evidence",
                f"must be an array, got {type(evidence).__name__}",
            )
        )
        return []

    valid_spans: list[dict[str, Any]] = []
    for idx, span in enumerate(evidence):
        prefix = f"evidence[{idx}]"
        if not isinstance(span, dict):
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    prefix,
                    f"must be an object, got {type(span).__name__}",
                )
            )
            continue

        missing = sorted(spec.evidence_required - set(span.keys()))
        if missing:
            issues.append(
                ValidationIssue(line_number, record_id, prefix, f"missing field(s): {missing}")
            )
        extra = sorted(set(span.keys()) - spec.evidence_allowed)
        if extra:
            issues.append(
                ValidationIssue(line_number, record_id, prefix, f"unexpected field(s): {extra}")
            )

        dimension = span.get("dimension")
        if not isinstance(dimension, str) or dimension not in spec.evidence_dimensions:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    f"{prefix}.dimension",
                    f"invalid dimension {dimension!r}; allowed: {sorted(spec.evidence_dimensions)}",
                )
            )
            dimension = None

        label = span.get("label")
        if label is not None:
            if not isinstance(label, str) or not label.strip():
                issues.append(
                    ValidationIssue(
                        line_number,
                        record_id,
                        f"{prefix}.label",
                        "must be null or a non-empty string",
                    )
                )
            elif dimension is not None:
                target_field = _DIMENSION_TO_FIELD[dimension]
                assigned = record.get(target_field)
                if dimension == "sentiment":
                    if assigned != label:
                        issues.append(
                            ValidationIssue(
                                line_number,
                                record_id,
                                f"{prefix}.label",
                                f"label {label!r} does not match assigned sentiment {assigned!r}",
                            )
                        )
                elif isinstance(assigned, list) and label not in assigned:
                    issues.append(
                        ValidationIssue(
                            line_number,
                            record_id,
                            f"{prefix}.label",
                            f"label {label!r} not present in assigned {target_field}: {assigned}",
                        )
                    )

        text = span.get("text")
        if not isinstance(text, str) or len(text) == 0:
            issues.append(
                ValidationIssue(
                    line_number, record_id, f"{prefix}.text", "must be a non-empty string"
                )
            )

        start = span.get("start_char")
        end = span.get("end_char")
        offsets_ok = True
        if not _is_strict_int(start) or start < 0:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    f"{prefix}.start_char",
                    f"must be an integer >= 0, got {start!r}",
                )
            )
            offsets_ok = False
        if not _is_strict_int(end) or end < 1:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    f"{prefix}.end_char",
                    f"must be an integer >= 1, got {end!r}",
                )
            )
            offsets_ok = False
        if offsets_ok and start >= end:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    prefix,
                    f"start_char ({start}) must be strictly less than end_char ({end})",
                )
            )
            offsets_ok = False

        if offsets_ok and source_record is not None:
            review_text = source_record.review
            if end > len(review_text):
                issues.append(
                    ValidationIssue(
                        line_number,
                        record_id,
                        f"{prefix}.end_char",
                        f"end_char ({end}) exceeds original review length ({len(review_text)})",
                    )
                )
            elif isinstance(text, str) and len(text) > 0:
                actual_slice = review_text[start:end]
                if actual_slice != text:
                    issues.append(
                        ValidationIssue(
                            line_number,
                            record_id,
                            f"{prefix}.text",
                            f"evidence text {text!r} does not match original review[{start}:{end}] = {actual_slice!r}",
                        )
                    )
                else:
                    valid_spans.append(span)
    return valid_spans


def validate_record(
    record: object,
    *,
    source_index: Mapping[str, SourceRecord],
    spec: SchemaSpec,
    line_number: int | None = None,
) -> list[ValidationIssue]:
    """Validate a single annotation dictionary against schema and source dataset."""
    issues: list[ValidationIssue] = []
    if not isinstance(record, dict):
        issues.append(
            ValidationIssue(
                line_number, None, "record", f"must be a JSON object, got {type(record).__name__}"
            )
        )
        return issues

    raw_rid = record.get("record_id")
    record_id = raw_rid if isinstance(raw_rid, str) else None

    missing_fields = sorted(spec.required_fields - set(record.keys()))
    if missing_fields:
        issues.append(
            ValidationIssue(
                line_number, record_id, "record", f"missing required field(s): {missing_fields}"
            )
        )
    extra_fields = sorted(set(record.keys()) - spec.allowed_fields)
    if extra_fields:
        issues.append(
            ValidationIssue(
                line_number, record_id, "record", f"unexpected field(s): {extra_fields}"
            )
        )

    source_record: SourceRecord | None = None
    if record_id is None or not spec.record_id_pattern.fullmatch(record_id):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "record_id",
                f"must be a 64-char lowercase hex SHA-256 string, got {raw_rid!r}",
            )
        )
    else:
        source_record = source_index.get(record_id)
        if source_record is None:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "record_id",
                    f"unknown record_id {record_id!r}; not found in source dataset",
                )
            )

    schema_version = record.get("schema_version")
    if schema_version != spec.version:
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "schema_version",
                f"expected {spec.version!r}, got {schema_version!r}",
            )
        )

    status = record.get("annotation_status")
    if not isinstance(status, str) or status not in spec.status_values:
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "annotation_status",
                f"invalid status {status!r}; allowed: {sorted(spec.status_values)}",
            )
        )
        status = None

    sentiment = record.get("sentiment")
    if sentiment is not None and (
        not isinstance(sentiment, str) or sentiment not in spec.sentiment_values
    ):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "sentiment",
                f"invalid sentiment {sentiment!r}; allowed: {sorted(spec.sentiment_values)}",
            )
        )

    emotions = _validate_multilabel_enum(
        record.get("emotions"),
        field="emotions",
        allowed=spec.emotion_values,
        issues=issues,
        line_number=line_number,
        record_id=record_id,
    )
    if len(emotions) > 1 and any(item in _NON_SPECIFIC_EMOTIONS for item in emotions):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "emotions",
                f"'none' or 'unclear' cannot be combined with other emotions: {emotions}",
            )
        )

    aspects = _validate_multilabel_enum(
        record.get("aspects"),
        field="aspects",
        allowed=spec.aspect_values,
        issues=issues,
        line_number=line_number,
        record_id=record_id,
    )
    if len(aspects) > 1 and any(item in _NON_SPECIFIC_ASPECTS for item in aspects):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "aspects",
                f"'not_applicable' cannot be combined with other aspects: {aspects}",
            )
        )

    topics = _validate_topics(
        record.get("topics"),
        spec=spec,
        issues=issues,
        line_number=line_number,
        record_id=record_id,
    )

    intents = _validate_multilabel_enum(
        record.get("feedback_intents"),
        field="feedback_intents",
        allowed=spec.intent_values,
        issues=issues,
        line_number=line_number,
        record_id=record_id,
    )
    if len(intents) > 1 and any(item in _NON_SPECIFIC_INTENTS for item in intents):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "feedback_intents",
                f"'unclear' cannot be combined with other feedback_intents: {intents}",
            )
        )

    confidence = record.get("confidence")
    if confidence is not None and (
        not isinstance(confidence, str) or confidence not in spec.confidence_values
    ):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "confidence",
                f"invalid confidence {confidence!r}; allowed: {sorted(spec.confidence_values)}",
            )
        )

    uncertainty_reason = record.get("uncertainty_reason")
    if uncertainty_reason is not None and (
        not isinstance(uncertainty_reason, str) or not uncertainty_reason.strip()
    ):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "uncertainty_reason",
                "must be null or a non-empty string",
            )
        )

    annotator_notes = record.get("annotator_notes")
    if not isinstance(annotator_notes, str):
        issues.append(
            ValidationIssue(
                line_number,
                record_id,
                "annotator_notes",
                f"must be a string, got {type(annotator_notes).__name__}",
            )
        )

    if "annotator_metadata" in record:
        _validate_metadata(
            record["annotator_metadata"],
            spec=spec,
            issues=issues,
            line_number=line_number,
            record_id=record_id,
        )

    if "source" in record:
        _validate_source_context(
            record["source"],
            source_record=source_record,
            spec=spec,
            issues=issues,
            line_number=line_number,
            record_id=record_id,
        )

    valid_spans = _validate_evidence(
        record.get("evidence"),
        record=record,
        source_record=source_record,
        spec=spec,
        issues=issues,
        line_number=line_number,
        record_id=record_id,
    )

    if status in ("reviewed", "adjudicated"):
        if sentiment is None:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "sentiment",
                    f"sentiment must be non-null when annotation_status is {status!r}",
                )
            )
        if not emotions:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "emotions",
                    f"emotions must be non-empty when annotation_status is {status!r}",
                )
            )
        if not aspects:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "aspects",
                    f"aspects must be non-empty when annotation_status is {status!r}",
                )
            )
        if not intents:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "feedback_intents",
                    f"feedback_intents must be non-empty when annotation_status is {status!r}",
                )
            )
        if confidence is None:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "confidence",
                    f"confidence must be non-null when annotation_status is {status!r}",
                )
            )

        has_specific_label = (
            (sentiment is not None and sentiment != "unclear")
            or any(item not in _NON_SPECIFIC_EMOTIONS for item in emotions)
            or any(item not in _NON_SPECIFIC_ASPECTS for item in aspects)
            or bool(topics)
            or any(item not in _NON_SPECIFIC_INTENTS for item in intents)
        )
        has_uncertainty_reason = (
            isinstance(uncertainty_reason, str) and bool(uncertainty_reason.strip())
        )
        if has_specific_label and not valid_spans and not has_uncertainty_reason:
            issues.append(
                ValidationIssue(
                    line_number,
                    record_id,
                    "evidence",
                    "completed annotations with assigned labels must include valid "
                    "evidence spans or an explicit non-empty uncertainty_reason",
                )
            )

    return issues


def validate_jsonl_file(
    annotations_path: Path,
    *,
    source_index: Mapping[str, SourceRecord],
    spec: SchemaSpec,
    allow_multiple_annotators: bool = False,
) -> tuple[int, list[ValidationIssue]]:
    """Validate an entire JSONL annotation file including duplicate detection."""
    if not annotations_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotations_path}")

    issues: list[ValidationIssue] = []
    seen_keys: dict[tuple[str, str | None], int] = {}
    record_count = 0

    with annotations_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            record_count += 1
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                issues.append(
                    ValidationIssue(
                        line_number, None, "json", f"invalid JSON: {exc.msg}"
                    )
                )
                continue

            record_issues = validate_record(
                record,
                source_index=source_index,
                spec=spec,
                line_number=line_number,
            )
            issues.extend(record_issues)

            if isinstance(record, dict) and isinstance(record.get("record_id"), str):
                rid = record["record_id"]
                annotator_id: str | None = None
                if allow_multiple_annotators and isinstance(
                    record.get("annotator_metadata"), dict
                ):
                    raw_ann = record["annotator_metadata"].get("annotator_id")
                    if isinstance(raw_ann, str):
                        annotator_id = raw_ann
                dup_key = (rid, annotator_id if allow_multiple_annotators else None)
                if dup_key in seen_keys:
                    first_line = seen_keys[dup_key]
                    if allow_multiple_annotators:
                        msg = (
                            f"duplicate annotation for record_id {rid!r} and "
                            f"annotator_id {annotator_id!r} (first seen on line {first_line})"
                        )
                    else:
                        msg = (
                            f"duplicate annotation for record_id {rid!r} "
                            f"(first seen on line {first_line})"
                        )
                    issues.append(ValidationIssue(line_number, rid, "record_id", msg))
                else:
                    seen_keys[dup_key] = line_number

    return record_count, issues


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate FeedbackIQ JSONL annotations against annotation_v1.json and source Parquet."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_ANNOTATIONS_PATH,
        help=f"Path to JSONL annotation file (default: {DEFAULT_ANNOTATIONS_PATH})",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE_PATH,
        help=f"Path to authoritative cleaned Parquet dataset (default: {DEFAULT_SOURCE_PATH})",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help=f"Path to JSON Schema file (default: {DEFAULT_SCHEMA_PATH})",
    )
    parser.add_argument(
        "--allow-multiple-annotators",
        action="store_true",
        help="Allow duplicate record_ids only when annotator_id differs.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity level (default: INFO).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        spec = load_schema_spec(args.schema)
        source_index = load_source_index(args.source)
        count, issues = validate_jsonl_file(
            args.input,
            source_index=source_index,
            spec=spec,
            allow_multiple_annotators=args.allow_multiple_annotators,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        LOGGER.error("Validation setup failed: %s", exc)
        return 1

    if issues:
        LOGGER.error(
            "Validation FAILED: %d issue(s) across %d record(s) in %s",
            len(issues),
            count,
            args.input,
        )
        for issue in issues:
            LOGGER.error("  %s", issue.format())
        return 1

    LOGGER.info(
        "Validation PASSED: %d record(s) in %s conform to schema v%s",
        count,
        args.input,
        spec.version,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
