
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

file_path = ROOT / "data" / "processed" / "sentiment_posts.csv"

df = pd.read_csv(file_path)

telegram = df[df["source"] == "Telegram"].copy()

print("\n===== TELEGRAM ENRICHMENT CHECK =====")

print("Total Telegram records:", len(telegram))

for _, row in telegram.iterrows():
    text = str(row["text"])

    print("\nMessage ID:", row["post_id"])
    print("Ticker:", row["matched_tickers"])
    print("Text length:", len(text))
    print("Text preview:", text[:250])

print("\n===== COMPLETED =====")
