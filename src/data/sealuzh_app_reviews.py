from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "datasets" / "raw" / "app_reviews.parquet"

dataset = load_dataset("sealuzh/app_reviews")

df = dataset["train"].to_pandas()

print(df.shape)
print(df.head())
print(df.isna().sum())

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(
    OUTPUT_PATH,
    index=False
)