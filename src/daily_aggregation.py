
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PRICE_FILE = ROOT / "data/raw/price_bars.csv"
SENTIMENT_FILE = ROOT / "data/processed/sentiment_posts.csv"
OUTPUT_FILE = ROOT / "data/processed/daily_market_dataset.csv"

TIMEZONES = {
    "HKEX": "Asia/Hong_Kong",
    "KRX": "Asia/Seoul"
}


def main():

    print("Loading price and sentiment data...")

    prices = pd.read_csv(PRICE_FILE)
    posts = pd.read_csv(SENTIMENT_FILE)

    # Standardize dates
    prices["date"] = pd.to_datetime(
        prices["date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    posts["timestamp"] = pd.to_datetime(
        posts["timestamp"],
        utc=True,
        errors="coerce"
    )

    # Remove records without usable timestamps
    posts = posts.dropna(subset=["timestamp"])

    # Expand posts matching multiple tickers
    expanded = []

    for _, post in posts.iterrows():

        tickers = str(post.get("matched_tickers", "")).split(",")

        for ticker in tickers:

            ticker = ticker.strip()

            if not ticker or ticker.lower() == "nan":
                continue

            exchange = (
                "HKEX" if ticker.endswith(".HK")
                else "KRX" if ticker.endswith(".KS")
                else None
            )

            if exchange is None:
                continue

            local_time = (
                post["timestamp"]
                .tz_convert(TIMEZONES[exchange])
            )

            expanded.append({
                "ticker": ticker,
                "exchange": exchange,
                "date": local_time.strftime("%Y-%m-%d"),
                "sentiment_score": post["sentiment_score"],
                "direction": post["direction"],
                "engagement": post["engagement"],
                "source": post["source"]
            })

    sentiment = pd.DataFrame(expanded)

    if sentiment.empty:
        raise ValueError("No ticker-matched sentiment records found.")

    print("Matched social records:", len(sentiment))

    # Daily sentiment aggregation
    daily = sentiment.groupby(
        ["ticker", "exchange", "date"]
    ).agg(
        social_mentions=("sentiment_score", "count"),
        avg_sentiment=("sentiment_score", "mean"),
        sentiment_std=("sentiment_score", "std"),
        avg_engagement=("engagement", "mean"),
        total_engagement=("engagement", "sum"),
        positive_posts=(
            "direction",
            lambda x: (x == "POSITIVE").sum()
        ),
        negative_posts=(
            "direction",
            lambda x: (x == "NEGATIVE").sum()
        ),
        neutral_posts=(
            "direction",
            lambda x: (x == "NEUTRAL").sum()
        ),
        source_count=("source", "nunique")
    ).reset_index()

    # Combine with historical price bars
    dataset = prices.merge(
        daily,
        on=["ticker", "exchange", "date"],
        how="left"
    )

    # Distinguish missing social coverage from neutral sentiment
    dataset["social_coverage_missing"] = (
        dataset["social_mentions"].isna()
    ).astype(int)

    count_columns = [
        "social_mentions",
        "positive_posts",
        "negative_posts",
        "neutral_posts",
        "source_count"
    ]

    dataset[count_columns] = (
        dataset[count_columns].fillna(0)
    )

    numeric_columns = [
        "avg_sentiment",
        "sentiment_std",
        "avg_engagement",
        "total_engagement"
    ]

    dataset[numeric_columns] = (
        dataset[numeric_columns].fillna(0)
    )

    # Create next-session prediction target
    dataset = dataset.sort_values(
        ["ticker", "date"]
    ).reset_index(drop=True)

    grouped = dataset.groupby("ticker")

    dataset["next_close"] = grouped["close"].shift(-1)

    dataset["next_return"] = (
        dataset["next_close"] / dataset["close"] - 1
    )

    dataset["next_direction"] = np.where(
        dataset["next_return"].isna(),
        None,
        np.where(
            dataset["next_return"] > 0,
            "UP",
            np.where(
                dataset["next_return"] < 0,
                "DOWN",
                "FLAT"
            )
        )
    )

    dataset.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nDAILY AGGREGATION COMPLETED")
    print("Total price records:", len(dataset))
    print("Assets:", dataset["ticker"].nunique())
    print("Matched social records:", len(sentiment))

    print("\nSocial coverage by ticker:")
    print(
        dataset.groupby("ticker")[
            "social_mentions"
        ].sum()
    )

    print("\nOutput saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
