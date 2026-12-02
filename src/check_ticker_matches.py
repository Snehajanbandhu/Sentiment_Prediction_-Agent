
import pandas as pd
from pathlib import Path
from sentiment_analysis import ASSET_KEYWORDS

ROOT = Path(__file__).resolve().parent.parent

file_path = ROOT / "data" / "processed" / "sentiment_posts.csv"

df = pd.read_csv(file_path)

telegram = df[df["source"] == "Telegram"]

print("\n===== TICKER MATCH VERIFICATION =====")

for _, row in telegram.iterrows():

    text = str(row["text"]).lower()

    print("\nMessage ID:", row["post_id"])
    print("Assigned tickers:", row["matched_tickers"])

    for ticker, keywords in ASSET_KEYWORDS.items():

        found = [
            keyword for keyword in keywords
            if keyword.lower() in text
        ]

        if found:
            print(ticker, "Matched keywords:", found)

print("\n===== COMPLETED =====")
