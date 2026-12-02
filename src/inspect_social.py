
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

file = ROOT / "data" / "processed" / "sentiment_posts.csv"

df = pd.read_csv(file)

print("\n===== SENTIMENT POST COLUMNS =====")
print(df.columns.tolist())

print("\n===== FIRST 10 RECORDS =====")
print(df.head(10).to_string(index=False))

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== SOURCE COUNTS =====")
print(df["source"].value_counts())

print("\n===== DATE RANGE =====")
if "timestamp" in df.columns:
    print(df["timestamp"].min())
    print(df["timestamp"].max())

print("\n===== TOTAL RECORDS =====")
print(len(df))
