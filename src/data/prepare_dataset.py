"""Prepare the FeedbackIQ research dataset from raw sealuzh/app_reviews Parquet.

This script validates, cleans, deduplicates (exact rows only), assigns
deterministic record IDs, writes the cleaned Parquet dataset, and emits a
JSON audit report without modifying the raw input file.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any

import pandas as pd

LOGGER = logging.getLogger(__name__)

PIPELINE_VERSION = "1.1.0"
DATASET_NAME = "sealuzh/app_reviews"
REQUIRED_COLUMNS: tuple[str, ...] = ("package_name", "review", "date", "star")
DEFAULT_DATE_FORMAT = "%B %d %Y"
VALID_STAR_VALUES: frozenset[int] = frozenset({1, 2, 3, 4, 5})
WORD_COUNT_METHOD_NAME = "unicode_whitespace_delimited_tokens"
WORD_COUNT_METHOD_DEFINITION = (
    "Count tokens produced by Python str.split() on non-null text "
    "(splits on arbitrary Unicode whitespace runs; equivalent to regex \\S+). "
    "Empty or whitespace-only strings yield 0 tokens. "
    "Punctuation attached to tokens is not split, and zero-width format "
    "characters are preserved."
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "datasets" / "raw" / "app_reviews.parquet"
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "app_reviews_clean.parquet"
)
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "dataset_audit.json"

_WHITESPACE_RE = re.compile(r"\s+")
_MAX_INVALID_SAMPLES = 10


def normalize_whitespace(value: object) -> object:
    """Collapse internal whitespace runs to a single space and strip ends.

    Preserves casing, punctuation, emojis, numbers, and short text. Missing
    values are returned unchanged.
    """
    if pd.isna(value):
        return value
    return _WHITESPACE_RE.sub(" ", str(value)).strip()


def count_words(value: object) -> int:
    """Count words using standardized Unicode whitespace-delimited tokens.

    Uses Python str.split() (equivalent to regex \\S+ on non-null text).
    Returns 0 for missing, empty, or whitespace-only values.
    """
    if pd.isna(value):
        return 0
    return len(str(value).split())


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: Sequence[str] = REQUIRED_COLUMNS,
) -> None:
    """Raise ValueError if any required column is missing from df."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def parse_dates(
    series: pd.Series,
    date_format: str = DEFAULT_DATE_FORMAT,
) -> tuple[pd.Series, dict[str, Any]]:
    """Parse dates strictly using the observed date format.

    Unparseable non-missing values are coerced to NaT and recorded in the
    returned audit dictionary rather than silently dropped.
    """
    missing_mask = series.isna()
    missing_input_count = int(missing_mask.sum())

    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(series, errors="coerce")
    else:
        stripped = series.map(
            lambda v: None if pd.isna(v) else _WHITESPACE_RE.sub(" ", str(v)).strip()
        )
        parsed = pd.to_datetime(stripped, format=date_format, errors="coerce")

    invalid_mask = ~missing_mask & parsed.isna()
    invalid_count = int(invalid_mask.sum())
    sample_invalid: list[str] = []
    if invalid_count > 0:
        sample_invalid = [
            str(v) for v in series.loc[invalid_mask].drop_duplicates().head(_MAX_INVALID_SAMPLES)
        ]

    summary = {
        "date_format": date_format,
        "missing_input_count": missing_input_count,
        "invalid_count": invalid_count,
        "sample_invalid_values": sample_invalid,
    }
    return parsed, summary


def _classify_rating(
    value: object,
    valid_values: frozenset[int],
) -> str:
    """Classify a single star rating value."""
    if pd.isna(value):
        return "missing"
    if isinstance(value, bool):
        return "non_numeric"
    if isinstance(value, int):
        return "valid" if value in valid_values else "out_of_range"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "non_numeric"
    if pd.isna(numeric):
        return "missing"
    if numeric in (float("inf"), float("-inf")):
        return "out_of_range"
    if not numeric.is_integer():
        return "non_integer"
    return "valid" if int(numeric) in valid_values else "out_of_range"


def validate_ratings(
    series: pd.Series,
    valid_values: frozenset[int] = VALID_STAR_VALUES,
) -> dict[str, Any]:
    """Audit star ratings for missing, non-numeric, non-integer, or out-of-range values."""
    statuses = series.map(lambda v: _classify_rating(v, valid_values))
    missing_count = int((statuses == "missing").sum())
    non_numeric_count = int((statuses == "non_numeric").sum())
    non_integer_count = int((statuses == "non_integer").sum())
    out_of_range_count = int((statuses == "out_of_range").sum())
    invalid_mask = statuses.isin(["non_numeric", "non_integer", "out_of_range"])
    invalid_count = int(invalid_mask.sum())

    sample_invalid: list[str] = []
    if invalid_count > 0:
        sample_invalid = [
            str(v)
            for v in series.loc[invalid_mask].drop_duplicates().head(_MAX_INVALID_SAMPLES)
        ]

    return {
        "valid_values": sorted(valid_values),
        "missing_count": missing_count,
        "non_numeric_count": non_numeric_count,
        "non_integer_count": non_integer_count,
        "out_of_range_count": out_of_range_count,
        "invalid_count": invalid_count,
        "sample_invalid_values": sample_invalid,
    }


def _canonical_star_for_id(value: object) -> int | str | None:
    """Represent a star rating deterministically independent of numeric dtype."""
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return f"bool:{value}"
    if isinstance(value, int):
        return int(value)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if pd.isna(numeric):
        return None
    if numeric.is_integer():
        return int(numeric)
    return str(numeric)


def _canonical_date_for_id(value: object) -> str | None:
    """Represent a parsed date as ISO YYYY-MM-DD (or None if missing/NaT)."""
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    return str(value)


def compute_record_id(
    package_name: object,
    date_value: object,
    star_value: object,
    review: object,
) -> str:
    """Generate a deterministic SHA-256 hex ID from canonical record content.

    Uses JSON array encoding to prevent delimiter-collision ambiguity across
    fields and excludes row index/position so IDs remain stable across sorting.
    """
    payload = [
        None if pd.isna(package_name) else str(package_name),
        _canonical_date_for_id(date_value),
        _canonical_star_for_id(star_value),
        None if pd.isna(review) else str(review),
    ]
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def compute_review_length_stats(
    series: pd.Series,
    *,
    source_column: str = "review_normalized",
) -> dict[str, Any]:
    """Compute character and standardized word length statistics for non-missing reviews."""
    non_null = series.dropna().astype(str)
    count = int(len(non_null))
    word_count_method = {
        "name": WORD_COUNT_METHOD_NAME,
        "definition": WORD_COUNT_METHOD_DEFINITION,
        "source_column": source_column,
    }
    if count == 0:
        return {
            "count": 0,
            "word_count_method": word_count_method,
            "chars": None,
            "words": None,
            "short_review_counts": {
                "chars_le_5": 0,
                "chars_le_10": 0,
                "words_le_2": 0,
            },
        }

    char_lengths = non_null.str.len()
    word_lengths = non_null.map(count_words)

    def _summarize(lengths: pd.Series) -> dict[str, int | float]:
        return {
            "min": int(lengths.min()),
            "p25": float(lengths.quantile(0.25)),
            "median": float(lengths.median()),
            "p75": float(lengths.quantile(0.75)),
            "p95": float(lengths.quantile(0.95)),
            "max": int(lengths.max()),
            "mean": round(float(lengths.mean()), 4),
            "std": round(float(lengths.std(ddof=1)) if count > 1 else 0.0, 4),
        }

    return {
        "count": count,
        "word_count_method": word_count_method,
        "chars": _summarize(char_lengths),
        "words": _summarize(word_lengths),
        "short_review_counts": {
            "chars_le_5": int((char_lengths <= 5).sum()),
            "chars_le_10": int((char_lengths <= 10).sum()),
            "words_le_2": int((word_lengths <= 2).sum()),
        },
    }


def compute_rating_distribution(series: pd.Series) -> dict[str, int]:
    """Return rating counts keyed by string value in deterministic sorted order."""
    counts: dict[str, int] = {}
    for value, count in series.value_counts(dropna=False).items():
        if pd.isna(value):
            key = "null"
        else:
            canonical = _canonical_star_for_id(value)
            key = str(canonical)
        counts[key] = counts.get(key, 0) + int(count)

    def _sort_key(item: tuple[str, int]) -> tuple[int, float | str]:
        key = item[0]
        if key == "null":
            return (2, key)
        try:
            return (0, float(key))
        except ValueError:
            return (1, key)

    return dict(sorted(counts.items(), key=_sort_key))


def _count_empty_or_whitespace(series: pd.Series) -> int:
    """Count non-null string entries that are empty or whitespace-only."""
    non_null = series.dropna().astype(str)
    return int((non_null.str.strip() == "").sum())


def _normalize_star_dtype(
    series: pd.Series,
    rating_audit: dict[str, Any],
) -> pd.Series:
    """Cast star column to compact int8/Int8 when all non-missing values are valid."""
    if rating_audit["invalid_count"] > 0:
        return series
    if rating_audit["missing_count"] > 0:
        return series.astype("Int8")
    return series.astype("int8")


def _compute_date_range(series: pd.Series) -> dict[str, str | None]:
    """Return ISO min/max dates for a parsed datetime series."""
    valid = series.dropna()
    if valid.empty:
        return {"min": None, "max": None}
    return {
        "min": valid.min().strftime("%Y-%m-%d"),
        "max": valid.max().strftime("%Y-%m-%d"),
    }


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_dataframe(
    df: pd.DataFrame,
    *,
    date_format: str = DEFAULT_DATE_FORMAT,
    strict: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, raw-deduplicate, normalize separately, and audit a reviews DataFrame.

    Deduplication is performed strictly on original raw required-column values
    before date parsing or whitespace normalization. Original review text is
    preserved in ``review`` and whitespace-normalized text is stored separately
    in ``review_normalized``.
    """
    validate_required_columns(df, REQUIRED_COLUMNS)

    working = df.copy()
    original_row_count = int(len(working))
    raw_missing_values = {col: int(working[col].isna().sum()) for col in REQUIRED_COLUMNS}
    raw_empty_or_ws = {
        "package_name": _count_empty_or_whitespace(working["package_name"]),
        "review": _count_empty_or_whitespace(working["review"]),
        "date": _count_empty_or_whitespace(working["date"]),
    }
    raw_rating_distribution = compute_rating_distribution(working["star"])
    raw_unique_app_count = int(working["package_name"].nunique(dropna=True))

    # Audit ratings and dates on the full raw dataset before deduplication.
    rating_audit = validate_ratings(working["star"], VALID_STAR_VALUES)
    raw_parsed_dates, date_audit = parse_dates(working["date"], date_format=date_format)

    # Audit raw review length baseline before deduplication.
    raw_review_length_stats = compute_review_length_stats(
        working["review"],
        source_column="review (raw, pre-deduplication)",
    )

    # Count and remove exact duplicates using ORIGINAL raw record values ONLY,
    # strictly BEFORE whitespace normalization or date parsing.
    raw_dup_mask = working.duplicated(subset=list(REQUIRED_COLUMNS), keep="first")
    raw_exact_duplicate_count = int(raw_dup_mask.sum())
    raw_exact_duplicate_total_rows = int(
        working.duplicated(subset=list(REQUIRED_COLUMNS), keep=False).sum()
    )

    cleaned = working.loc[~raw_dup_mask].copy()
    cleaned_dates = raw_parsed_dates.loc[~raw_dup_mask].copy()
    cleaned_row_count = int(len(cleaned))

    # Preserve original review text in `review` and store normalized text separately.
    raw_review_strings = cleaned["review"]
    normalized_reviews = raw_review_strings.map(normalize_whitespace)
    whitespace_normalized_reviews = int(
        (
            ~raw_review_strings.isna()
            & (raw_review_strings.astype(str) != normalized_reviews.astype(str))
        ).sum()
    )
    if pd.api.types.is_string_dtype(raw_review_strings.dtype):
        normalized_reviews = normalized_reviews.astype(raw_review_strings.dtype)

    cleaned["review_normalized"] = normalized_reviews
    cleaned["date"] = cleaned_dates
    cleaned["star"] = _normalize_star_dtype(cleaned["star"], rating_audit)

    # Log any validation issues clearly.
    if any(count > 0 for count in raw_missing_values.values()):
        LOGGER.warning("Missing values detected in raw dataset: %s", raw_missing_values)
    if any(count > 0 for count in raw_empty_or_ws.values()):
        LOGGER.warning(
            "Empty or whitespace-only string values detected: %s", raw_empty_or_ws
        )
    if rating_audit["invalid_count"] > 0:
        LOGGER.warning("Invalid star ratings detected: %s", rating_audit)
    if date_audit["invalid_count"] > 0:
        LOGGER.warning("Unparseable dates detected: %s", date_audit)

    if strict:
        issues: list[str] = []
        if any(count > 0 for count in raw_missing_values.values()):
            issues.append(f"missing values: {raw_missing_values}")
        if raw_empty_or_ws["package_name"] > 0 or raw_empty_or_ws["review"] > 0:
            issues.append(f"empty/whitespace-only strings: {raw_empty_or_ws}")
        if rating_audit["invalid_count"] > 0:
            issues.append(f"invalid ratings: {rating_audit}")
        if date_audit["invalid_count"] > 0:
            issues.append(f"invalid dates: {date_audit}")
        if issues:
            raise ValueError("Strict validation failed: " + "; ".join(issues))

    # Generate deterministic content-addressed record IDs from original raw values
    # (with canonical ISO date and numeric-width-independent star). This guarantees
    # distinct raw records that match only after whitespace normalization receive
    # distinct, stable IDs.
    cleaned["record_id"] = [
        compute_record_id(pkg, dt, star, rev)
        for pkg, dt, star, rev in zip(
            cleaned["package_name"],
            cleaned["date"],
            cleaned["star"],
            cleaned["review"],
            strict=True,
        )
    ]

    if cleaned["record_id"].nunique() != cleaned_row_count:
        raise RuntimeError(
            "Duplicate record_id values detected after raw exact-row deduplication."
        )

    extra_columns = [
        col
        for col in cleaned.columns
        if col not in ("record_id", "package_name", "review", "review_normalized", "date", "star")
    ]
    ordered_columns = [
        "record_id",
        "package_name",
        "review",
        "review_normalized",
        "date",
        "star",
        *extra_columns,
    ]
    cleaned = (
        cleaned[ordered_columns]
        .sort_values(
            by=["date", "package_name", "record_id"],
            ascending=True,
            na_position="last",
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    # Identify (DO NOT remove) normalization-induced duplicate candidates.
    norm_dup_subset = ["package_name", "review_normalized", "date", "star"]
    norm_candidate_extra_rows = int(cleaned.duplicated(subset=norm_dup_subset).sum())
    norm_candidate_total_rows = int(
        cleaned.duplicated(subset=norm_dup_subset, keep=False).sum()
    )

    # Identify (DO NOT remove) repeated review text across distinct records.
    repeated_raw_extra_rows = int(cleaned.duplicated(subset=["review"]).sum())
    repeated_raw_total_rows = int(cleaned.duplicated(subset=["review"], keep=False).sum())
    repeated_norm_extra_rows = int(
        cleaned.duplicated(subset=["review_normalized"]).sum()
    )
    repeated_norm_total_rows = int(
        cleaned.duplicated(subset=["review_normalized"], keep=False).sum()
    )

    cleaned_missing_values = {
        col: int(cleaned[col].isna().sum())
        for col in ("package_name", "review", "review_normalized", "date", "star")
    }
    rating_distribution = compute_rating_distribution(cleaned["star"])
    unique_app_count = int(cleaned["package_name"].nunique(dropna=True))
    review_length_stats = compute_review_length_stats(
        cleaned["review_normalized"],
        source_column="review_normalized",
    )
    review_length_stats["chars_raw"] = compute_review_length_stats(
        cleaned["review"],
        source_column="review",
    )["chars"]
    date_range = _compute_date_range(cleaned["date"])

    audit_report: dict[str, Any] = {
        "pipeline_version": PIPELINE_VERSION,
        "dataset_name": DATASET_NAME,
        "date_format": date_format,
        "original_row_count": original_row_count,
        "cleaned_row_count": cleaned_row_count,
        "exact_duplicate_count": raw_exact_duplicate_count,
        "raw_exact_duplicate_count": raw_exact_duplicate_count,
        "normalization_induced_duplicate_candidate_count": norm_candidate_extra_rows,
        "duplicates_summary": {
            "raw_exact_duplicates": {
                "removed": True,
                "count": raw_exact_duplicate_count,
                "total_rows_involved": raw_exact_duplicate_total_rows,
                "basis": list(REQUIRED_COLUMNS),
                "description": (
                    "Rows strictly identical across all four raw required columns "
                    "before whitespace normalization or date parsing."
                ),
            },
            "normalization_induced_duplicate_candidates": {
                "removed": False,
                "count": norm_candidate_extra_rows,
                "total_rows_involved": norm_candidate_total_rows,
                "basis": norm_dup_subset,
                "description": (
                    "Distinct raw records that match across package_name, date, star, "
                    "and review_normalized only after whitespace normalization. "
                    "Retained in the cleaned dataset."
                ),
            },
            "repeated_review_text": {
                "removed": False,
                "raw_extra_rows": repeated_raw_extra_rows,
                "raw_total_rows_involved": repeated_raw_total_rows,
                "normalized_extra_rows": repeated_norm_extra_rows,
                "normalized_total_rows_involved": repeated_norm_total_rows,
                "basis": ["review", "review_normalized"],
                "description": (
                    "Records sharing identical review text across different apps, "
                    "dates, or star ratings. Retained in the cleaned dataset."
                ),
            },
        },
        "missing_values": raw_missing_values,
        "cleaned_missing_values": cleaned_missing_values,
        "empty_or_whitespace_only_values": raw_empty_or_ws,
        "validation_issues": {
            "invalid_ratings": rating_audit,
            "invalid_dates": date_audit,
            "whitespace_normalized_reviews": whitespace_normalized_reviews,
        },
        "rating_distribution": rating_distribution,
        "raw_rating_distribution": raw_rating_distribution,
        "unique_application_count": unique_app_count,
        "raw_unique_application_count": raw_unique_app_count,
        "review_length_stats": review_length_stats,
        "review_length_stats_raw_baseline": raw_review_length_stats,
        "date_range": date_range,
        "schema": {col: str(cleaned[col].dtype) for col in cleaned.columns},
        "research_constraints": {
            "raw_dataset_modified": False,
            "original_review_text_preserved": True,
            "normalized_review_text_stored_separately": True,
            "deduplicated_on_raw_values_only": True,
            "exact_duplicates_only_removed": True,
            "normalization_induced_candidates_retained": True,
            "repeated_review_text_retained": True,
            "short_reviews_retained": True,
            "labels_fabricated": False,
            "star_ratings_treated_as_sentiment": False,
        },
    }
    return cleaned, audit_report


def run_pipeline(
    input_path: Path,
    output_path: Path,
    report_path: Path,
    *,
    date_format: str = DEFAULT_DATE_FORMAT,
    strict: bool = False,
) -> dict[str, Any]:
    """Load raw Parquet, prepare cleaned dataset, and save Parquet + JSON audit."""
    resolved_input = input_path.resolve()
    resolved_output = output_path.resolve()
    resolved_report = report_path.resolve()

    if not resolved_input.exists():
        raise FileNotFoundError(f"Raw input dataset not found: {resolved_input}")
    if not resolved_input.is_file():
        raise ValueError(f"Raw input path is not a file: {resolved_input}")
    if resolved_output == resolved_input:
        raise ValueError(
            f"Output path must not overwrite the raw dataset: {resolved_output}"
        )
    if resolved_report == resolved_input:
        raise ValueError(
            f"Report path must not overwrite the raw dataset: {resolved_report}"
        )

    LOGGER.info("Loading raw dataset from %s", resolved_input)
    input_sha256 = compute_file_sha256(resolved_input)
    raw_df = pd.read_parquet(resolved_input)
    LOGGER.info("Loaded %d rows and %d columns", len(raw_df), len(raw_df.columns))

    cleaned_df, audit_report = prepare_dataframe(
        raw_df,
        date_format=date_format,
        strict=strict,
    )

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_report.parent.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Writing cleaned dataset (%d rows) to %s", len(cleaned_df), resolved_output)
    cleaned_df.to_parquet(resolved_output, index=False)
    output_sha256 = compute_file_sha256(resolved_output)

    audit_report["io"] = {
        "input_file": resolved_input.name,
        "input_sha256": input_sha256,
        "output_file": resolved_output.name,
        "output_sha256": output_sha256,
    }

    LOGGER.info("Writing audit report to %s", resolved_report)
    resolved_report.write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    LOGGER.info(
        "Completed: original=%d, cleaned=%d, exact_duplicates_removed=%d, "
        "unique_apps=%d, date_range=%s..%s",
        audit_report["original_row_count"],
        audit_report["cleaned_row_count"],
        audit_report["exact_duplicate_count"],
        audit_report["unique_application_count"],
        audit_report["date_range"]["min"],
        audit_report["date_range"]["max"],
    )
    return audit_report


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate, clean, deduplicate (exact rows only), and audit the "
            "sealuzh/app_reviews dataset for FeedbackIQ research."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Path to raw Parquet dataset (default: {DEFAULT_INPUT_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Path to save cleaned Parquet dataset (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Path to save JSON audit report (default: {DEFAULT_REPORT_PATH})",
    )
    parser.add_argument(
        "--date-format",
        type=str,
        default=DEFAULT_DATE_FORMAT,
        help=f"Observed strptime format for date column (default: {DEFAULT_DATE_FORMAT!r})",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail with non-zero exit code if validation issues are found.",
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
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        run_pipeline(
            input_path=args.input,
            output_path=args.output,
            report_path=args.report,
            date_format=args.date_format,
            strict=args.strict,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        LOGGER.error("Dataset preparation failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
