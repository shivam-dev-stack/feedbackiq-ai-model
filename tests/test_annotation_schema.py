"""Automated tests for FeedbackIQ Annotation Schema v1.0, validator, and pilot sampler.

Uses unittest.TestCase so tests run cleanly under either:
  - python -m unittest discover -s tests -v
  - pytest
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.annotation.create_pilot_sample import create_pilot_sample
from src.annotation.validate_annotation import (
    DEFAULT_ANNOTATIONS_PATH,
    DEFAULT_SCHEMA_PATH,
    DEFAULT_SOURCE_PATH,
    SourceRecord,
    load_schema_spec,
    load_source_index,
    validate_jsonl_file,
    validate_record,
)

SAMPLE_RECORD_ID = "a" * 64
SAMPLE_REVIEW = "Great app  but it crashes on startup!"
SAMPLE_SOURCE = SourceRecord(
    record_id=SAMPLE_RECORD_ID,
    package_name="com.example.app",
    review=SAMPLE_REVIEW,
    date="2016-10-12",
    star=3,
)
SAMPLE_INDEX = {SAMPLE_RECORD_ID: SAMPLE_SOURCE}


def _pending_record(record_id: str = SAMPLE_RECORD_ID) -> dict[str, object]:
    return {
        "record_id": record_id,
        "schema_version": "1.0.0",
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
    }


def _reviewed_record() -> dict[str, object]:
    rec = _pending_record()
    rec.update(
        {
            "sentiment": "mixed",
            "emotions": ["satisfaction", "frustration"],
            "aspects": ["reliability", "usability"],
            "topics": ["startup_crash"],
            "feedback_intents": ["praise", "bug_report"],
            "evidence": [
                {
                    "dimension": "sentiment",
                    "label": "mixed",
                    "text": "Great app  but it crashes",
                    "start_char": 0,
                    "end_char": 25,
                },
                {
                    "dimension": "feedback_intent",
                    "label": "bug_report",
                    "text": "crashes on startup!",
                    "start_char": 18,
                    "end_char": 37,
                },
            ],
            "confidence": "high",
            "annotator_notes": "Preserves double space in verbatim span.",
            "annotation_status": "reviewed",
            "annotator_metadata": {
                "annotator_id": "ann_01",
                "annotated_at": "2026-12-25T17:00:00Z",
                "reviewed_by": "rev_01",
                "reviewed_at": "2026-12-25T17:30:00+00:00",
                "adjudicated_by": None,
                "adjudicated_at": None,
            },
        }
    )
    return rec


class TestAnnotationSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = load_schema_spec(DEFAULT_SCHEMA_PATH)

    def test_valid_pending_and_reviewed_records(self) -> None:
        self.assertEqual(
            validate_record(_pending_record(), source_index=SAMPLE_INDEX, spec=self.spec),
            [],
        )
        self.assertEqual(
            validate_record(_reviewed_record(), source_index=SAMPLE_INDEX, spec=self.spec),
            [],
        )

    def test_valid_reviewed_with_uncertainty_reason_and_empty_topics(self) -> None:
        rec = _reviewed_record()
        rec["evidence"] = []
        rec["topics"] = []
        rec["sentiment"] = "unclear"
        rec["emotions"] = ["unclear"]
        rec["aspects"] = ["not_applicable"]
        rec["feedback_intents"] = ["unclear"]
        rec["confidence"] = "low"
        rec["uncertainty_reason"] = "Review text is too vague to identify a clear span."
        self.assertEqual(
            validate_record(rec, source_index=SAMPLE_INDEX, spec=self.spec),
            [],
        )

    def test_invalid_labels_rejected_without_coercion(self) -> None:
        rec = _reviewed_record()
        rec["sentiment"] = "Positive"  # wrong case, must not coerce
        rec["emotions"] = ["joy"]  # invalid enum
        rec["aspects"] = ["speed"]  # invalid enum
        rec["topics"] = ["Startup Crash"]  # not normalized snake_case
        rec["feedback_intents"] = ["feature"]  # invalid enum
        rec["confidence"] = "very_high"  # invalid enum
        rec["annotation_status"] = "done"  # invalid enum

        issues = validate_record(rec, source_index=SAMPLE_INDEX, spec=self.spec)
        fields = {issue.field for issue in issues}
        self.assertIn("sentiment", fields)
        self.assertIn("emotions[0]", fields)
        self.assertIn("aspects[0]", fields)
        self.assertIn("topics[0]", fields)
        self.assertIn("feedback_intents[0]", fields)
        self.assertIn("confidence", fields)
        self.assertIn("annotation_status", fields)

    def test_missing_and_unexpected_fields_rejected(self) -> None:
        rec = _pending_record()
        del rec["annotator_notes"]
        rec["extra_unexpected_field"] = 123

        issues = validate_record(rec, source_index=SAMPLE_INDEX, spec=self.spec)
        messages = [issue.message for issue in issues]
        self.assertTrue(any("missing required field" in m for m in messages))
        self.assertTrue(any("unexpected field" in m for m in messages))

    def test_duplicate_multilabel_entries_rejected(self) -> None:
        rec = _reviewed_record()
        rec["emotions"] = ["frustration", "frustration"]
        rec["aspects"] = ["usability", "usability"]
        rec["topics"] = ["startup_crash", "startup_crash"]
        rec["feedback_intents"] = ["bug_report", "bug_report"]

        issues = validate_record(rec, source_index=SAMPLE_INDEX, spec=self.spec)
        dup_issues = [issue for issue in issues if "duplicate" in issue.message]
        self.assertEqual(len(dup_issues), 4)

    def test_mutually_exclusive_non_specific_labels_rejected(self) -> None:
        rec = _reviewed_record()
        rec["emotions"] = ["none", "anger"]
        rec["aspects"] = ["not_applicable", "performance"]
        rec["feedback_intents"] = ["unclear", "complaint"]

        issues = validate_record(rec, source_index=SAMPLE_INDEX, spec=self.spec)
        fields = {issue.field for issue in issues}
        self.assertIn("emotions", fields)
        self.assertIn("aspects", fields)
        self.assertIn("feedback_intents", fields)

    def test_invalid_evidence_offsets_and_text_rejected(self) -> None:
        # 1. Wrong verbatim text (normalized single space instead of original double space)
        rec = _reviewed_record()
        rec["evidence"] = [
            {
                "dimension": "sentiment",
                "label": "mixed",
                "text": "Great app but it crashes",
                "start_char": 0,
                "end_char": 25,
            }
        ]
        issues = validate_record(rec, source_index=SAMPLE_INDEX, spec=self.spec)
        self.assertTrue(any("does not match original" in i.message for i in issues))

        # 2. Out-of-bounds end_char and negative start_char
        rec2 = _reviewed_record()
        rec2["evidence"] = [
            {
                "dimension": "aspect",
                "text": "x",
                "start_char": 0,
                "end_char": len(SAMPLE_REVIEW) + 10,
            },
            {
                "dimension": "aspect",
                "text": "x",
                "start_char": -1,
                "end_char": 5,
            },
            {
                "dimension": "aspect",
                "text": "x",
                "start_char": 10,
                "end_char": 10,
            },
            {
                "dimension": "aspect",
                "text": "Great",
                "start_char": False,  # bool must not be accepted as int
                "end_char": 5,
            },
        ]
        issues2 = validate_record(rec2, source_index=SAMPLE_INDEX, spec=self.spec)
        self.assertGreaterEqual(len(issues2), 4)

        # 3. Evidence label not assigned on record
        rec3 = _reviewed_record()
        rec3["evidence"] = [
            {
                "dimension": "emotion",
                "label": "delight",
                "text": "Great app",
                "start_char": 0,
                "end_char": 9,
            }
        ]
        issues3 = validate_record(rec3, source_index=SAMPLE_INDEX, spec=self.spec)
        self.assertTrue(any("not present in assigned emotions" in i.message for i in issues3))

    def test_unknown_record_id_and_schema_version_rejected(self) -> None:
        rec = _pending_record(record_id="b" * 64)
        rec["schema_version"] = "2.0.0"

        issues = validate_record(rec, source_index=SAMPLE_INDEX, spec=self.spec)
        fields = {issue.field for issue in issues}
        self.assertIn("record_id", fields)
        self.assertIn("schema_version", fields)

        bad_id = _pending_record(record_id="not-a-sha256")
        issues2 = validate_record(bad_id, source_index=SAMPLE_INDEX, spec=self.spec)
        self.assertTrue(any(i.field == "record_id" for i in issues2))

    def test_reviewed_record_requires_labels_and_evidence_or_uncertainty(self) -> None:
        rec = _pending_record()
        rec["annotation_status"] = "reviewed"
        issues = validate_record(rec, source_index=SAMPLE_INDEX, spec=self.spec)
        fields = {i.field for i in issues}
        self.assertIn("sentiment", fields)
        self.assertIn("emotions", fields)
        self.assertIn("aspects", fields)
        self.assertIn("feedback_intents", fields)
        self.assertIn("confidence", fields)

        rec_no_ev = _reviewed_record()
        rec_no_ev["evidence"] = []
        rec_no_ev["uncertainty_reason"] = None
        issues_no_ev = validate_record(rec_no_ev, source_index=SAMPLE_INDEX, spec=self.spec)
        self.assertTrue(any("uncertainty_reason" in i.message for i in issues_no_ev))

    def test_source_review_tampering_detected(self) -> None:
        rec = _pending_record()
        rec["source"] = {
            "package_name": "com.example.app",
            "review": "Great app but it crashes on startup!",  # single space mismatch
            "date": "2016-10-12",
            "star": 3,
        }
        issues = validate_record(rec, source_index=SAMPLE_INDEX, spec=self.spec)
        self.assertTrue(any(i.field == "source.review" for i in issues))

    def test_duplicate_annotation_detection_in_jsonl(self) -> None:
        rec1 = _reviewed_record()
        rec2 = copy.deepcopy(rec1)
        rec2["annotator_metadata"]["annotator_id"] = "ann_02"  # type: ignore[index]

        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "annotations.jsonl"
            jsonl_path.write_text(
                json.dumps(rec1) + "\n" + json.dumps(rec2) + "\n",
                encoding="utf-8",
            )

            count, issues = validate_jsonl_file(
                jsonl_path, source_index=SAMPLE_INDEX, spec=self.spec
            )
            self.assertEqual(count, 2)
            self.assertTrue(any("duplicate annotation" in i.message for i in issues))

            # Allowed only when multiple annotators are explicitly enabled and IDs differ.
            _, multi_issues = validate_jsonl_file(
                jsonl_path,
                source_index=SAMPLE_INDEX,
                spec=self.spec,
                allow_multiple_annotators=True,
            )
            self.assertEqual(multi_issues, [])

            # Same annotator twice must still fail.
            jsonl_path.write_text(
                json.dumps(rec1) + "\n" + json.dumps(rec1) + "\n",
                encoding="utf-8",
            )
            _, same_ann_issues = validate_jsonl_file(
                jsonl_path,
                source_index=SAMPLE_INDEX,
                spec=self.spec,
                allow_multiple_annotators=True,
            )
            self.assertTrue(any("duplicate annotation" in i.message for i in same_ann_issues))

    def test_pilot_20_artifact_is_valid_pending_diverse_and_deterministic(self) -> None:
        source_index = load_source_index(DEFAULT_SOURCE_PATH)
        count, issues = validate_jsonl_file(
            DEFAULT_ANNOTATIONS_PATH,
            source_index=source_index,
            spec=self.spec,
        )
        self.assertEqual(count, 20)
        self.assertEqual(issues, [], msg=f"Unexpected validation issues: {issues}")

        records = [
            json.loads(line)
            for line in DEFAULT_ANNOTATIONS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(records), 20)
        self.assertEqual(len({r["record_id"] for r in records}), 20)
        self.assertEqual(len({r["source"]["package_name"] for r in records}), 20)

        star_counts = {s: sum(1 for r in records if r["source"]["star"] == s) for s in range(1, 6)}
        self.assertEqual(star_counts, {1: 4, 2: 4, 3: 4, 4: 4, 5: 4})

        # Confirm NO labels were populated automatically.
        for rec in records:
            self.assertEqual(rec["annotation_status"], "pending")
            self.assertIsNone(rec["sentiment"])
            self.assertEqual(rec["emotions"], [])
            self.assertEqual(rec["aspects"], [])
            self.assertEqual(rec["topics"], [])
            self.assertEqual(rec["feedback_intents"], [])
            self.assertEqual(rec["evidence"], [])
            self.assertIsNone(rec["confidence"])
            self.assertEqual(
                rec["source"]["sample_metadata"]["sample_type"],
                "schema_validation_pilot",
            )
            self.assertIs(
                rec["source"]["sample_metadata"]["statistically_representative"],
                False,
            )

        # Confirm length diversity (short and long reviews present).
        lengths = [len(r["source"]["review"]) for r in records]
        self.assertLessEqual(min(lengths), 20)
        self.assertGreaterEqual(max(lengths), 250)

        # Confirm deterministic regeneration produces byte-identical JSONL.
        with tempfile.TemporaryDirectory() as tmpdir:
            regen_path = Path(tmpdir) / "pilot_regen.jsonl"
            create_pilot_sample(
                source_path=DEFAULT_SOURCE_PATH,
                output_path=regen_path,
                schema_path=DEFAULT_SCHEMA_PATH,
            )
            self.assertEqual(
                regen_path.read_text(encoding="utf-8"),
                DEFAULT_ANNOTATIONS_PATH.read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
