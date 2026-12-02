
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FILE = ROOT / "data" / "processed" / "sentiment_posts.csv"

df = pd.read_csv(FILE)

print("\n===== SOURCE COVERAGE =====")

for source, group in df.groupby("source"):

    matched = group[
        group["matched_tickers"].notna() &
        (group["matched_tickers"].astype(str).str.strip() != "")
    ]

    print("\nSource:", source)
    print("Total records:", len(group))
    print("Matched records:", len(matched))
    print("Unmatched records:", len(group) - len(matched))

    print("\nMatched ticker values:")
    print(matched["matched_tickers"].value_counts())

    print("\nExample text:")
    for _, row in group.head(3).iterrows():
        print("Text:", str(row["text"])[:150])
        print("Ticker:", row["matched_tickers"])


print("\n===== COMPLETED =====")
