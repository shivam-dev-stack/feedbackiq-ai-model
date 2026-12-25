"""Automated tests for src/data/prepare_dataset.py.

Uses unittest.TestCase so tests run cleanly with either:
  - python -m unittest discover -s tests -v
  - pytest
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare_dataset import (
    WORD_COUNT_METHOD_NAME,
    compute_file_sha256,
    compute_record_id,
    count_words,
    normalize_whitespace,
    parse_dates,
    prepare_dataframe,
    run_pipeline,
    validate_ratings,
)


def _sample_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["package_name", "review", "date", "star"])


class TestPrepareDataset(unittest.TestCase):
    def test_exact_duplicate_removal_preserves_repeated_review_text(self) -> None:
        df = _sample_df(
            [
                # Exact duplicate pair
                {
                    "package_name": "com.example.a",
                    "review": "Good",
                    "date": "October 12 2016",
                    "star": 5,
                },
                {
                    "package_name": "com.example.a",
                    "review": "Good",
                    "date": "October 12 2016",
                    "star": 5,
                },
                # Same review text, different star
                {
                    "package_name": "com.example.a",
                    "review": "Good",
                    "date": "October 12 2016",
                    "star": 4,
                },
                # Same review text, different package
                {
                    "package_name": "com.example.b",
                    "review": "Good",
                    "date": "October 12 2016",
                    "star": 5,
                },
                # Same review text, different date
                {
                    "package_name": "com.example.a",
                    "review": "Good",
                    "date": "October 13 2016",
                    "star": 5,
                },
                # Duplicate revealed only after whitespace normalization
                {
                    "package_name": "com.example.a",
                    "review": "  Good  ",
                    "date": "October 12 2016",
                    "star": 5,
                },
            ]
        )

        cleaned, report = prepare_dataframe(df)

        # Only the 1 strict raw exact duplicate is removed.
        self.assertEqual(report["original_row_count"], 6)
        self.assertEqual(report["raw_exact_duplicate_count"], 1)
        self.assertEqual(report["exact_duplicate_count"], 1)
        self.assertEqual(report["cleaned_row_count"], 5)

        # The "  Good  " row is retained as a normalization-induced candidate
        # and receives a distinct deterministic record_id.
        self.assertEqual(report["normalization_induced_duplicate_candidate_count"], 1)
        self.assertEqual(cleaned["record_id"].nunique(), 5)
        self.assertIn("  Good  ", cleaned["review"].tolist())
        self.assertEqual((cleaned["review_normalized"] == "Good").sum(), 5)

        dup_summary = report["duplicates_summary"]
        self.assertTrue(dup_summary["raw_exact_duplicates"]["removed"])
        self.assertEqual(dup_summary["raw_exact_duplicates"]["count"], 1)
        self.assertEqual(dup_summary["raw_exact_duplicates"]["total_rows_involved"], 2)

        self.assertFalse(
            dup_summary["normalization_induced_duplicate_candidates"]["removed"]
        )
        self.assertEqual(
            dup_summary["normalization_induced_duplicate_candidates"]["count"], 1
        )
        self.assertEqual(
            dup_summary["normalization_induced_duplicate_candidates"][
                "total_rows_involved"
            ],
            2,
        )

        self.assertFalse(dup_summary["repeated_review_text"]["removed"])
        self.assertEqual(dup_summary["repeated_review_text"]["raw_extra_rows"], 3)
        self.assertEqual(
            dup_summary["repeated_review_text"]["raw_total_rows_involved"], 4
        )
        self.assertEqual(
            dup_summary["repeated_review_text"]["normalized_extra_rows"], 4
        )
        self.assertEqual(
            dup_summary["repeated_review_text"]["normalized_total_rows_involved"], 5
        )

    def test_short_reviews_and_text_content_are_preserved(self) -> None:
        raw_messy = "  Great   app!\u00a0Works\tgreat 😊  "
        df = _sample_df(
            [
                {
                    "package_name": "com.example.a",
                    "review": "!",
                    "date": "January 01 2017",
                    "star": 5,
                },
                {
                    "package_name": "com.example.a",
                    "review": raw_messy,
                    "date": "January 02 2017",
                    "star": 4,
                },
            ]
        )

        cleaned, report = prepare_dataframe(df)

        # Original raw text is preserved verbatim in `review`.
        self.assertIn("!", cleaned["review"].tolist())
        self.assertIn(raw_messy, cleaned["review"].tolist())
        # Normalized text is stored separately in `review_normalized`.
        self.assertIn("!", cleaned["review_normalized"].tolist())
        self.assertIn("Great app! Works great 😊", cleaned["review_normalized"].tolist())
        self.assertEqual(
            report["review_length_stats"]["short_review_counts"]["chars_le_5"], 1
        )
        self.assertEqual(
            report["validation_issues"]["whitespace_normalized_reviews"], 1
        )
        self.assertIsNone(normalize_whitespace(None))

    def test_standardized_word_count_method(self) -> None:
        self.assertEqual(count_words(None), 0)
        self.assertEqual(count_words(""), 0)
        self.assertEqual(count_words("   \t\u00a0  "), 0)
        self.assertEqual(count_words("  Good   app!  it's  great\u00a0😊 "), 5)
        self.assertEqual(count_words("!"), 1)

        df = _sample_df(
            [
                {
                    "package_name": "com.example.a",
                    "review": "  one   two\tthree  ",
                    "date": "January 01 2017",
                    "star": 5,
                }
            ]
        )
        _, report = prepare_dataframe(df)
        self.assertEqual(
            report["review_length_stats"]["word_count_method"]["name"],
            WORD_COUNT_METHOD_NAME,
        )
        self.assertEqual(report["review_length_stats"]["words"]["mean"], 3.0)
        self.assertEqual(report["review_length_stats_raw_baseline"]["words"]["mean"], 3.0)
        self.assertEqual(report["review_length_stats"]["chars"]["min"], 13)
        self.assertEqual(report["review_length_stats"]["chars_raw"]["min"], 19)

    def test_deterministic_record_ids_independent_of_row_order(self) -> None:
        rows = [
            {
                "package_name": "com.example.a",
                "review": "Crash on startup!",
                "date": "August 04 2016",
                "star": 1,
            },
            {
                "package_name": "com.example.b",
                "review": "Fast and reliable.",
                "date": "July 25 2016",
                "star": 5,
            },
            {
                "package_name": "com.example.c",
                "review": "Needs dark mode",
                "date": "May 19 2016",
                "star": 3,
            },
        ]

        cleaned_a, _ = prepare_dataframe(_sample_df(rows))
        cleaned_b, _ = prepare_dataframe(_sample_df(list(reversed(rows))))

        pd.testing.assert_frame_equal(cleaned_a, cleaned_b)
        self.assertEqual(cleaned_a["record_id"].nunique(), 3)

        # Delimiter-like characters inside fields must not cause collisions.
        id_1 = compute_record_id("a|b", pd.Timestamp("2016-01-01"), 5, "c")
        id_2 = compute_record_id("a", pd.Timestamp("2016-01-01"), 5, "b|c")
        self.assertNotEqual(id_1, id_2)

        # Numeric dtype differences for star must produce identical IDs.
        id_int = compute_record_id("com.app", pd.Timestamp("2016-01-01"), 5, "Nice")
        id_float = compute_record_id("com.app", pd.Timestamp("2016-01-01"), 5.0, "Nice")
        self.assertEqual(id_int, id_float)

    def test_date_parsing_valid_and_invalid_values(self) -> None:
        series = pd.Series(
            [
                "October 12 2016",
                " August 04 2016 ",
                "2016-10-12",  # wrong format for %B %d %Y
                "not-a-date",
                None,
            ]
        )

        parsed, summary = parse_dates(series, date_format="%B %d %Y")

        self.assertEqual(parsed.iloc[0], pd.Timestamp("2016-10-12"))
        self.assertEqual(parsed.iloc[1], pd.Timestamp("2016-08-04"))
        self.assertTrue(pd.isna(parsed.iloc[2]))
        self.assertTrue(pd.isna(parsed.iloc[3]))
        self.assertTrue(pd.isna(parsed.iloc[4]))
        self.assertEqual(summary["missing_input_count"], 1)
        self.assertEqual(summary["invalid_count"], 2)
        self.assertEqual(summary["sample_invalid_values"], ["2016-10-12", "not-a-date"])

    def test_invalid_ratings_reporting(self) -> None:
        series = pd.Series([1, 5, 0, 6, 3.5, "bad", True, None], dtype="object")
        audit = validate_ratings(series)

        self.assertEqual(audit["missing_count"], 1)
        self.assertEqual(audit["out_of_range_count"], 2)  # 0 and 6
        self.assertEqual(audit["non_integer_count"], 1)  # 3.5
        self.assertEqual(audit["non_numeric_count"], 2)  # "bad" and True
        self.assertEqual(audit["invalid_count"], 5)

    def test_missing_required_columns_raises(self) -> None:
        bad_df = pd.DataFrame({"package_name": ["a"], "review": ["hi"], "star": [5]})
        with self.assertRaisesRegex(ValueError, "Missing required column"):
            prepare_dataframe(bad_df)

    def test_invalid_data_reported_in_non_strict_and_fails_in_strict(self) -> None:
        df = _sample_df(
            [
                {
                    "package_name": "com.example.a",
                    "review": None,
                    "date": "bad date",
                    "star": 6,
                },
                {
                    "package_name": "com.example.b",
                    "review": "Works fine",
                    "date": "July 01 2016",
                    "star": 4,
                },
            ]
        )

        cleaned, report = prepare_dataframe(df, strict=False)
        self.assertEqual(report["cleaned_row_count"], 2)
        self.assertEqual(report["missing_values"]["review"], 1)
        self.assertEqual(report["validation_issues"]["invalid_ratings"]["invalid_count"], 1)
        self.assertEqual(report["validation_issues"]["invalid_dates"]["invalid_count"], 1)
        self.assertEqual(report["date_range"], {"min": "2016-07-01", "max": "2016-07-01"})
        self.assertTrue(pd.isna(cleaned.loc[cleaned["package_name"] == "com.example.a", "date"].iloc[0]))

        with self.assertRaisesRegex(ValueError, "Strict validation failed"):
            prepare_dataframe(df, strict=True)

    def test_pipeline_idempotent_and_preserves_raw_file(self) -> None:
        df = _sample_df(
            [
                {
                    "package_name": "com.example.a",
                    "review": "Good app",
                    "date": "July 01 2016",
                    "star": 5,
                },
                {
                    "package_name": "com.example.a",
                    "review": "Good app",
                    "date": "July 01 2016",
                    "star": 5,
                },
                {
                    "package_name": "com.example.b",
                    "review": "Needs fix",
                    "date": "July 02 2016",
                    "star": 2,
                },
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            raw_path = root / "raw.parquet"
            out_path = root / "processed" / "clean.parquet"
            report_path = root / "reports" / "audit.json"
            df.to_parquet(raw_path, index=False)
            raw_hash_before = compute_file_sha256(raw_path)

            run_pipeline(raw_path, out_path, report_path)
            first_out_bytes = out_path.read_bytes()
            first_report_text = report_path.read_text(encoding="utf-8")

            # Re-run to verify idempotency.
            run_pipeline(raw_path, out_path, report_path)
            second_out_bytes = out_path.read_bytes()
            second_report_text = report_path.read_text(encoding="utf-8")

            raw_hash_after = compute_file_sha256(raw_path)
            self.assertEqual(raw_hash_before, raw_hash_after)
            self.assertEqual(first_out_bytes, second_out_bytes)
            self.assertEqual(first_report_text, second_report_text)

            report = json.loads(second_report_text)
            self.assertEqual(report["original_row_count"], 3)
            self.assertEqual(report["cleaned_row_count"], 2)
            self.assertEqual(report["exact_duplicate_count"], 1)
            self.assertEqual(report["unique_application_count"], 2)

            # Guard against overwriting the raw input dataset.
            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                run_pipeline(raw_path, raw_path, report_path)
            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                run_pipeline(raw_path, out_path, raw_path)


if __name__ == "__main__":
    unittest.main()
