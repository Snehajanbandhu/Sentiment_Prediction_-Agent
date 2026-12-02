
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FILE = ROOT / "data" / "processed" / "daily_market_dataset_social.csv"

df = pd.read_csv(FILE)

print("\n===== SOCIAL DATASET VALIDATION =====")

print("Total rows:", len(df))
print("Unique tickers:", df["ticker"].nunique())

print("\nCoverage by ticker:")

coverage = df.groupby("ticker").agg(
    total_rows=("ticker", "size"),
    rows_with_social=("social_coverage_missing",
                      lambda x: (x == 0).sum()),
    total_mentions=("social_mentions", "sum")
).reset_index()

print(coverage.to_string(index=False))

print("\nCoverage by exchange:")

print(
    df.groupby("exchange")["social_mentions"]
    .sum()
    .to_string()
)

print("\n===== COMPLETED =====")
