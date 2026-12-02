
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT / "data" / "processed" / "daily_market_dataset.csv"

df = pd.read_csv(DATA_FILE)

print("\n========== NEXT RETURN SUMMARY ==========")
print(df["next_return"].describe())

print("\n========== MISSING VALUES ==========")
print(df["next_return"].isna().sum())

print("\n========== RETURN BY TICKER ==========")

summary = df.groupby("ticker")["next_return"].agg(
    ["count", "mean", "std", "min", "max"]
)

print(summary.to_string())

print("\n========== ANALYSIS COMPLETED ==========")
