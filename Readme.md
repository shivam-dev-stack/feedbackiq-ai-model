# FeedbackIQ ML — Dataset Preparation Pipeline

Initial data validation, cleaning, exact-row deduplication, and audit pipeline for the Hugging Face [`sealuzh/app_reviews`](https://huggingface.co/datasets/sealuzh/app_reviews) dataset.

> **Scope:** Dataset preparation only. No labels are fabricated and no model training is performed at this stage.

## Research Tracks

This project maintains two separate downstream research datasets built from the cleaned corpus:

1. **Feedback understanding** (e.g., review-level tasks curated in `datasets/annotated/`).
2. **Insight generation** (e.g., multi-review aggregation and synthesis across apps/time).

## Directory Structure

```text
.
├── datasets/
│   ├── raw/
│   │   └── app_reviews.parquet          # Unmodified source dataset
│   ├── processed/
│   │   └── app_reviews_clean.parquet    # Cleaned, deduplicated output
│   └── annotated/                       # Reserved for future human/curated labels
├── reports/
│   └── dataset_audit.json               # Deterministic audit report
├── schemas/
│   └── annotation_v1.json               # JSON Schema Draft 2020-12 (v1.0.0)
├── src/
│   ├── data/
│   │   ├── sealuzh_app_reviews.py       # Raw dataset download script
│   │   └── prepare_dataset.py           # Validation, cleaning, and audit pipeline
│   └── annotation/
│       ├── create_pilot_sample.py       # Deterministic 20-record pilot sampler
│       └── validate_annotation.py       # Strict schema & evidence validator
├── tests/
│   ├── test_prepare_dataset.py          # Dataset preparation tests
│   └── test_annotation_schema.py        # Annotation schema, validator & pilot tests
└── Readme.md
```

## Pipeline Steps (`src/data/prepare_dataset.py`)

1. **Load** the raw Parquet dataset (refusing to overwrite the input path with output or report files).
2. **Validate required columns**: `package_name`, `review`, `date`, and `star`.
3. **Audit full raw dataset**: count missing values, empty/whitespace-only strings, invalid star ratings (non-numeric, non-integer, booleans, or values outside `1..5`), date-parse validity, and raw review-length baseline stats.
4. **Remove exact duplicates on original raw values only** across `(package_name, review, date, star)` **before** date parsing or whitespace normalization. Distinct raw rows that match only after normalization are retained and reported separately.
5. **Parse dates** strictly using the observed format `%B %d %Y` (e.g., `October 12 2016`). Unparseable values are coerced to `NaT` and reported.
6. **Preserve original `review` text and store `review_normalized` separately**: collapse internal Unicode whitespace runs (`\s+`) to a single space and strip leading/trailing whitespace into `review_normalized` while keeping `review` (and `package_name`) completely unmodified.
7. **Assign deterministic `record_id`** values as the SHA-256 hex digest of a canonical JSON array `[package_name, date_iso, star, review]` computed from original raw text (ensuring normalization-induced candidate pairs remain distinct). IDs are independent of row order, numeric dtype width, and timestamp resolution.
8. **Sort deterministically** by `(date, package_name, record_id)` and save columns `record_id`, `package_name`, `review`, `review_normalized`, `date`, and `star`.
9. **Save** the cleaned Parquet dataset and a deterministic JSON audit report distinguishing raw exact duplicates, normalization-induced duplicate candidates, and repeated review text across records.

## Standardized Word Counting

Word counts use `unicode_whitespace_delimited_tokens` via `count_words()` (`len(str(value).split())` on non-null text; `0` for missing, empty, or whitespace-only values):

- Splits on arbitrary Unicode whitespace runs (equivalent to regex `\S+`).
- Does **not** split punctuation inside tokens (e.g., `it's` counts as 1 token).
- Preserves zero-width format characters (e.g., `\u200b`, `\u200c`, `\u200d`, `\ufeff` found in 32 raw rows).
- Produces identical counts on raw `review` and `review_normalized` (0 disagreements across all 288,065 rows).
- Naive `str.split(" ")` inflates counts on 38,588 rows due to leading/trailing or repeated spaces; regex `\w+` disagrees on 69,766 rows because it splits contractions/hyphenated tokens and skips standalone punctuation.

## Usage

Run with default paths:

```bash
python src/data/prepare_dataset.py
```

Fail immediately if any validation issues are detected:

```bash
python src/data/prepare_dataset.py --strict
```

All paths and options are configurable via CLI flags:

```bash
python src/data/prepare_dataset.py \
  --input datasets/raw/app_reviews.parquet \
  --output datasets/processed/app_reviews_clean.parquet \
  --report reports/dataset_audit.json \
  --date-format "%B %d %Y" \
  --log-level INFO
```

## Running Tests

Tests use the standard library `unittest` module and run under either `unittest` or `pytest`:

```bash
python -m unittest discover -s tests -v
```

Coverage includes exact vs. repeated-review-text duplicate handling, short-review and whitespace preservation, deterministic/order-independent `record_id` generation, date parsing (valid and invalid formats), invalid rating classification, missing-column checks, strict vs. non-strict validation reporting, idempotency across repeated runs, and raw-file overwrite protection.

## Assumptions & Constraints

- **Raw data is immutable:** `datasets/raw/app_reviews.parquet` is never modified or overwritten; its SHA-256 digest is recorded in `reports/dataset_audit.json`.
- **No label fabrication:** `star` ratings are preserved strictly as metadata and must **not** be treated as unquestioned sentiment labels.
- **Short reviews retained:** Reviews as short as 1 character are kept so downstream filtering remains an explicit, task-specific decision.
- **No global review-text deduplication:** Identical text appearing across different apps, dates, or star ratings is kept (`repeated_review_text_*` counts are tracked in the audit report for visibility).
- **Minimal text modification:** Multi-space runs (common in `sealuzh/app_reviews`, where upstream preprocessing appears to have replaced some punctuation with spaces) are collapsed to single spaces without altering casing, emojis, or remaining punctuation.
- **Non-strict vs. strict mode:** By default, missing values, invalid ratings, and unparseable dates are logged and reported in the audit JSON without silently dropping rows; pass `--strict` to exit non-zero on any validation issue.
- **Idempotency:** Repeated runs on the same input produce byte-identical Parquet and JSON outputs (no volatile timestamps are embedded in the report).

## Current Run Summary

From [`reports/dataset_audit.json`](reports/dataset_audit.json) (pipeline `v1.1.0`):

| Metric | Value |
| --- | ---: |
| Original rows | 288,065 |
| Cleaned rows | 273,120 |
| Raw exact duplicates removed | 14,945 *(20,774 rows involved)* |
| Normalization-induced duplicate candidates retained | 9 extra rows *(18 rows involved)* |
| Repeated review text retained (raw) | 61,324 rows *(52,710 extra rows)* |
| Repeated review text retained (normalized) | 61,408 rows *(52,780 extra rows)* |
| Missing values | 0 |
| Invalid ratings / dates | 0 / 0 |
| Unique applications | 395 |
| Date range | 2014-01-01 to 2017-05-02 |
| Cleaned review length (`review_normalized`) | median 29 chars / 5 words; mean 66.023 chars / 12.3187 words |
| Raw baseline review length (`review`) | median 26 chars / 5 words; mean 63.2973 chars / 11.7756 words |

## Annotation Schema v1.0

The human annotation framework lives under `schemas/annotation_v1.json` (JSON Schema Draft 2020-12, `schema_version = "1.0.0"`) and uses `review` (the authoritative, unmodified original text in `datasets/processed/app_reviews_clean.parquet`) as the single source of truth for evidence offsets.

> **Rules:** Never train models yet, never generate synthetic labels, and **never** derive annotation labels from star ratings. Star ratings are source metadata only.

### Label Dimensions

| Dimension | Cardinality | Allowed Values |
| --- | --- | --- |
| `sentiment` | Single-label | `positive`, `negative`, `neutral`, `mixed`, `unclear` *(or `null` when `pending`)* |
| `emotions` | Multi-label (unique) | `satisfaction`, `frustration`, `disappointment`, `anger`, `confusion`, `delight`, `trust`, `urgency`, `none`, `unclear` |
| `aspects` | Multi-label (unique) | `performance`, `usability`, `reliability`, `functionality`, `design`, `pricing`, `customer_support`, `privacy_security`, `compatibility`, `content_quality`, `other`, `not_applicable` |
| `feedback_intents` | Multi-label (unique) | `bug_report`, `feature_request`, `complaint`, `praise`, `question`, `suggestion`, `comparison`, `other`, `unclear` |
| `topics` | Multi-label (unique) | Normalized lowercase `snake_case` identifiers (`^[a-z0-9]+(?:_[a-z0-9]+)*$`, length 2–64). Leave empty when text provides insufficient information. |
| `confidence` | Single-label | `low`, `medium`, `high` *(or `null` when `pending`)* |
| `annotation_status` | Workflow state | `pending`, `reviewed`, `adjudicated` |

Exclusivity rules enforced by the validator:
- `emotions`: `none` and `unclear` cannot be combined with other emotions.
- `aspects`: `not_applicable` cannot be combined with other aspects.
- `feedback_intents`: `unclear` cannot be combined with other intents.

### Evidence & Uncertainty Guidelines

- Every assigned label must be backed by verbatim evidence spans whenever the review contains identifiable evidence.
- Each entry in `evidence` records:
  - `dimension`: `sentiment`, `emotion`, `aspect`, `topic`, or `feedback_intent`
  - `label` *(optional)*: specific label value in that dimension (validated against assigned labels when provided)
  - `text`: exact verbatim substring from the original `review` string (never paraphrased or whitespace-normalized)
  - `start_char` / `end_char`: 0-based inclusive/exclusive offsets where `review[start_char:end_char] == text`
- Never fabricate evidence. When a label is uncertain or no identifiable span exists, record a non-empty `uncertainty_reason` (and document context in `annotator_notes`).
- Keep annotator identities and ISO-8601 timestamps inside `annotator_metadata` (`annotator_id`, `annotated_at`, `reviewed_by`, `reviewed_at`, `adjudicated_by`, `adjudicated_at`).

### Pilot Sample (`datasets/annotated/pilot_20.jsonl`)

A deterministic **20-record schema-validation pilot sample** (`sample_type = "schema_validation_pilot"`, `statistically_representative = false`) containing **pending records only** (no labels pre-populated):

- **20 distinct applications** (100% unique `package_name`s).
- **Balanced star coverage for sampling only:** 4 records each for stars 1–5.
- **5 stress-test sampling buckets** (4 records each): `short_ambiguous`, `mixed_sentiment`, `feature_request_suggestion`, `complaint_bug_report`, `praise_or_long_detailed`.
- **Length range:** 6 to 442 characters (median 91.5 chars / 18.5 words).

> This sample is strictly for validating the annotation schema and guidelines — it is **not** a statistically representative evaluation or training set.

### Annotation CLI Commands

Generate the deterministic pending pilot sample:

```bash
python src/annotation/create_pilot_sample.py
```

Validate any JSONL annotation file against `schemas/annotation_v1.json` and the authoritative cleaned Parquet dataset (use `--allow-multiple-annotators` for multi-annotator adjudication files where different `annotator_id`s may share a `record_id`):

```bash
python src/annotation/validate_annotation.py --input datasets/annotated/pilot_20.jsonl
```
