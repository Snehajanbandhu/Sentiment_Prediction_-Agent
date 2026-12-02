
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FILE = ROOT / "data" / "processed" / "daily_market_dataset.csv"

df = pd.read_csv(FILE)

sentiment_columns = [
    "social_mentions",
    "avg_sentiment",
    "sentiment_std",
    "avg_engagement",
    "total_engagement",
    "positive_posts",
    "negative_posts",
    "neutral_posts",
    "source_count",
    "social_coverage_missing"
]

print("\n========== SENTIMENT FEATURE ANALYSIS ==========")

for col in sentiment_columns:
    if col in df.columns:
        print(f"\n{col}")
        print("Non-null:", df[col].notna().sum())
        print("Non-zero:", (df[col].fillna(0) != 0).sum())
        print("Mean:", df[col].mean())

print("\n========== CORRELATION WITH NEXT RETURN ==========")

for col in sentiment_columns:
    if col in df.columns:
        correlation = df[[col, "next_return"]].corr().iloc[0, 1]
        print(col, ":", round(correlation, 4))

print("\n========== COMPLETED ==========")
