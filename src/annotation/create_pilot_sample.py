"""Create a deterministic 20-record pilot sample for Annotation Schema v1.0.

This produces a schema-validation pilot packet containing PENDING records only.
No annotation labels are populated automatically. Star ratings and lexical
heuristics are used strictly for sampling diversity (never as labels).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.annotation.validate_annotation import (
    DEFAULT_SCHEMA_PATH,
    DEFAULT_SOURCE_PATH,
    load_schema_spec,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "datasets" / "annotated" / "pilot_20.jsonl"
PILOT_SIZE = 20
STAR_LEVELS: tuple[int, ...] = (1, 2, 3, 4, 5)
BUCKETS: tuple[str, ...] = (
    "short_ambiguous",
    "mixed_sentiment",
    "feature_request_suggestion",
    "complaint_bug_report",
    "praise_or_long_detailed",
)

# Sampling-only lexical patterns to stress-test annotation schema edge cases.
# These MUST NEVER be used to assign annotation labels.
_MIXED_RE = re.compile(
    r"\b(but|however|although|except|unfortunately|only issue|only problem|would be 5|4 stars)\b",
    re.IGNORECASE,
)
_FEATURE_RE = re.compile(
    r"\b(please add|would be nice|feature|option to|should add|needs a|suggestion|would love|ability to|wish)\b",
    re.IGNORECASE,
)
_BUG_COMPLAINT_RE = re.compile(
    r"\b(crash|crashes|crashing|bug|bugs|freeze|freezes|broken|error|doesn't work|won't open|not working|stopped working|drain|ads)\b",
    re.IGNORECASE,
)
_PRAISE_RE = re.compile(
    r"\b(great|love|best|awesome|excellent|perfect|useful|recommend|better than|compared)\b",
    re.IGNORECASE,
)


def _matches_bucket(review_text: str, bucket: str) -> bool:
    """Return True if review_text matches the sampling-only heuristic bucket."""
    char_len = len(review_text)
    word_len = len(review_text.split())

    if bucket == "short_ambiguous":
        return 1 <= char_len <= 20 and word_len <= 3
    if bucket == "mixed_sentiment":
        return char_len >= 60 and bool(_MIXED_RE.search(review_text))
    if bucket == "feature_request_suggestion":
        return char_len >= 50 and bool(_FEATURE_RE.search(review_text))
    if bucket == "complaint_bug_report":
        return char_len >= 50 and bool(_BUG_COMPLAINT_RE.search(review_text))
    if bucket == "praise_or_long_detailed":
        return char_len >= 200 and bool(_PRAISE_RE.search(review_text))
    raise ValueError(f"Unknown sampling bucket: {bucket!r}")


def _build_pending_record(
    row: Any,
    *,
    schema_version: str,
    selection_bucket: str,
    selection_index: int,
) -> dict[str, Any]:
    """Create an unannotated, schema-valid pending annotation record."""
    date_val = row.date
    if isinstance(date_val, pd.Timestamp):
        date_iso = date_val.strftime("%Y-%m-%d")
    elif hasattr(date_val, "strftime"):
        date_iso = date_val.strftime("%Y-%m-%d")
    else:
        date_iso = str(date_val)

    return {
        "record_id": str(row.record_id),
        "schema_version": schema_version,
        "sentiment": None,
        "emotions": [],
        "aspects": [],
        "topics": [],
        "feedback_intents": [],
        "evidence": [],
        "confidence": None,
        "uncertainty_reason": None,
        "annotator_notes": "",
        "annotation_status": "pending",
        "annotator_metadata": {
            "annotator_id": None,
            "annotated_at": None,
            "reviewed_by": None,
            "reviewed_at": None,
            "adjudicated_by": None,
            "adjudicated_at": None,
        },
        "source": {
            "package_name": str(row.package_name),
            "review": str(row.review),
            "date": date_iso,
            "star": int(row.star),
            "sample_metadata": {
                "sample_type": "schema_validation_pilot",
                "statistically_representative": False,
                "selection_bucket": selection_bucket,
                "selection_index": selection_index,
            },
        },
    }


def select_pilot_records(
    df: pd.DataFrame,
    *,
    schema_version: str,
    sample_size: int = PILOT_SIZE,
) -> list[dict[str, Any]]:
    """Deterministically select a diverse schema-validation pilot sample.

    Strategy:
    - Target 4 records per star rating (1..5) and 4 records per stress-test bucket
      for a 20-record sample.
    - Enforce distinct ``package_name`` values across all selected records where
      possible to maximize application diversity.
    - Order candidates by deterministic SHA-256 ``record_id`` ascending.
    - Populate pending records ONLY — never assign labels automatically.
    """
    required_cols = ("record_id", "package_name", "review", "date", "star")
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Source dataset missing required column(s): {missing}")
    if len(df) < sample_size:
        raise ValueError(
            f"Source dataset has only {len(df)} rows; cannot sample {sample_size} records."
        )

    ordered = df[list(required_cols)].sort_values("record_id", kind="mergesort")
    used_record_ids: set[str] = set()
    used_packages: set[str] = set()
    selected: list[dict[str, Any]] = []

    # Build deterministic (star, bucket) slot schedule:
    # 5 buckets x 4 stars each = 20 slots, exactly 4 per star rating & 4 per bucket.
    slots: list[tuple[int, str]] = []
    if sample_size == 20:
        for bucket_idx, bucket in enumerate(BUCKETS):
            for offset in range(4):
                star = STAR_LEVELS[(bucket_idx + offset) % len(STAR_LEVELS)]
                slots.append((star, bucket))
    else:
        for idx in range(sample_size):
            star = STAR_LEVELS[idx % len(STAR_LEVELS)]
            bucket = BUCKETS[idx % len(BUCKETS)]
            slots.append((star, bucket))

    for slot_idx, (star, bucket) in enumerate(slots, start=1):
        star_df = ordered.loc[ordered["star"] == star]
        chosen_row = None

        # Pass 1: strict match on (star, bucket) with unused package_name.
        for row in star_df.itertuples(index=False):
            rid = str(row.record_id)
            pkg = str(row.package_name)
            if rid in used_record_ids or pkg in used_packages:
                continue
            if _matches_bucket(str(row.review), bucket):
                chosen_row = row
                chosen_bucket = bucket
                break

        # Pass 2: fallback within same star, unused package_name.
        if chosen_row is None:
            for row in star_df.itertuples(index=False):
                rid = str(row.record_id)
                pkg = str(row.package_name)
                if rid in used_record_ids or pkg in used_packages:
                    continue
                chosen_row = row
                chosen_bucket = f"{bucket}_fallback_star"
                break

        # Pass 3: fallback across entire dataset, unused package_name.
        if chosen_row is None:
            for row in ordered.itertuples(index=False):
                rid = str(row.record_id)
                pkg = str(row.package_name)
                if rid in used_record_ids or pkg in used_packages:
                    continue
                chosen_row = row
                chosen_bucket = f"{bucket}_fallback_any"
                break

        # Pass 4: last resort (allow repeated package_name only if dataset has < sample_size apps).
        if chosen_row is None:
            for row in ordered.itertuples(index=False):
                rid = str(row.record_id)
                if rid not in used_record_ids:
                    chosen_row = row
                    chosen_bucket = f"{bucket}_fallback_repeat_app"
                    break

        if chosen_row is None:
            raise RuntimeError(f"Unable to select record for pilot slot {slot_idx}.")

        used_record_ids.add(str(chosen_row.record_id))
        used_packages.add(str(chosen_row.package_name))
        selected.append(
            _build_pending_record(
                chosen_row,
                schema_version=schema_version,
                selection_bucket=chosen_bucket,
                selection_index=slot_idx,
            )
        )

    return selected


def create_pilot_sample(
    source_path: Path = DEFAULT_SOURCE_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    sample_size: int = PILOT_SIZE,
) -> list[dict[str, Any]]:
    """Load source Parquet, sample pilot records, and write pending JSONL."""
    spec = load_schema_spec(schema_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Source dataset not found: {source_path}")
    if output_path.resolve() == source_path.resolve():
        raise ValueError(f"Refusing to overwrite source dataset: {source_path}")

    LOGGER.info("Loading source dataset from %s", source_path)
    df = pd.read_parquet(
        source_path, columns=["record_id", "package_name", "review", "date", "star"]
    )
    records = select_pilot_records(
        df,
        schema_version=spec.version,
        sample_size=sample_size,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    LOGGER.info(
        "Wrote %d pending pilot records (%d unique apps) to %s",
        len(records),
        len({r["source"]["package_name"] for r in records}),
        output_path,
    )
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Deterministically create a pending schema-validation pilot sample "
            "JSONL file from datasets/processed/app_reviews_clean.parquet."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE_PATH,
        help=f"Path to cleaned Parquet dataset (default: {DEFAULT_SOURCE_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Path to output JSONL file (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help=f"Path to JSON Schema file (default: {DEFAULT_SCHEMA_PATH})",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=PILOT_SIZE,
        help=f"Number of pilot records to select (default: {PILOT_SIZE})",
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
        create_pilot_sample(
            source_path=args.source,
            output_path=args.output,
            schema_path=args.schema,
            sample_size=args.sample_size,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        LOGGER.error("Pilot sampling failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
