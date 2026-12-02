
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SENTIMENT_FILE = ROOT / "data" / "processed" / "sentiment_posts.csv"
PRICE_FILE = ROOT / "data" / "raw" / "price_bars.csv"


def main():

    print("\n===== SENTIMENT DATA VALIDATION =====")

    df = pd.read_csv(SENTIMENT_FILE)

    print("\n1. Total social records:", len(df))

    print("\n2. Records by source:")
    print(df["source"].value_counts())

    print("\n3. Missing values:")
    print(df[["text", "timestamp", "sentiment_score"]].isnull().sum())

    print("\n4. Sentiment distribution:")
    print(df["direction"].value_counts())

    print("\n5. Ticker coverage:")

    matched = df[
        df["matched_tickers"].fillna("").astype(str).str.len() > 0
    ].copy()

    ticker_counts = (
        matched["matched_tickers"]
        .str.split(",")
        .explode()
        .value_counts()
    )

    print(ticker_counts)

    print("\n6. Timestamp validation:")

    dates = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce"
    )

    print("Valid timestamps:", dates.notna().sum())
    print("Invalid timestamps:", dates.isna().sum())

    print("\n7. Duplicate checks:")

    print(
        "Exact duplicate records:",
        df.duplicated(
            subset=["source", "post_id", "text"]
        ).sum()
    )

    print("\n8. Price data validation:")

    prices = pd.read_csv(PRICE_FILE)

    print("Total price records:", len(prices))
    print("Unique assets:", prices["ticker"].nunique())

    print("\nPrice records by ticker:")
    print(prices.groupby("ticker").size())

    print("\n===== VALIDATION COMPLETED =====")


if __name__ == "__main__":
    main()
