
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FILE = ROOT / "data" / "processed" / "sentiment_posts.csv"

df = pd.read_csv(FILE)

df["parsed_timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True, errors="coerce"
)

df["has_ticker"] = (
    df["matched_tickers"].notna()
    & (df["matched_tickers"].astype(str).str.strip() != "")
)

print("\n===== TIMESTAMP COVERAGE BY SOURCE =====")

for source, group in df.groupby("source"):

    print("\nSource:", source)
    print("Total records:", len(group))
    print("Records with ticker:", group["has_ticker"].sum())
    print("Valid timestamps:", group["parsed_timestamp"].notna().sum())
    print("Invalid timestamps:", group["parsed_timestamp"].isna().sum())

    print("\nTimestamp examples:")
    print(
        group[["post_id", "timestamp", "parsed_timestamp",
               "matched_tickers"]].head(5).to_string(index=False)
    )

print("\n===== COMPLETED =====")
