
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "datasets" / "raw" / "app_reviews.parquet"

df = pd.read_parquet(DATA_PATH)


# print("\n===== DATASET OVERVIEW =====")
# print("Shape:", df.shape)
# print("\nColumns:")
# print(df.dtypes)

# print("\n===== MISSING VALUES =====")
# print(df.isna().sum())

# print("\n===== DUPLICATES =====")
# print("Duplicate rows:", df.duplicated().sum())

# print("\n===== NUMERIC DISTRIBUTION =====")
# print(df.describe(include="all").T)

# print("\n===== SAMPLE RECORDS =====")
# print(df.head(10).to_string())

# print("\n===== MEMORY USAGE =====")
# print(f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")



print("\n=== RATING DISTRIBUTION ===")
print(df["star"].value_counts().sort_index())

# Application distribution
print("\n=== TOP 20 APPLICATIONS ===")
print(df["package_name"].value_counts().head(20))

print("\nUnique applications:", df["package_name"].nunique())

# Review length
df["review_length"] = df["review"].str.len()

print("\n=== REVIEW LENGTH ===")
print(df["review_length"].describe(
    percentiles=[.25, .50, .75, .90, .95, .99]
))

# Exact duplicate reviews
print("\n=== DUPLICATES ===")
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate review texts:", df["review"].duplicated().sum())

# Date parsing
df["parsed_date"] = pd.to_datetime(
    df["date"],
    format="%B %d %Y",
    errors="coerce"
)

print("\n=== DATE RANGE ===")
print(df["parsed_date"].min(), "to", df["parsed_date"].max())
print("Unparsed dates:", df["parsed_date"].isna().sum())

# Sample reviews by rating
for rating in range(1, 6):
    print(f"\n=== RATING {rating} ===")
    samples = df.loc[df["star"] == rating, "review"].head(3)
    for review in samples:
        print("-", review[:250])
