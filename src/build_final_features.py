
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

# Load existing datasets
market = pd.read_csv(
    BASE / "data/processed/daily_market_dataset_social.csv"
)

news = pd.read_csv(
    BASE / "data/processed/news_sentiment.csv"
)

# Find the publication date column in the news file
date_candidates = ["date", "seendate", "timestamp", "published_at"]
date_col = next((col for col in date_candidates if col in news.columns), None)

if date_col is None:
    raise ValueError(
        "No publication date column found in news_sentiment.csv. "
        f"Available columns: {list(news.columns)}"
    )

# Convert both datasets to comparable dates
market["date"] = pd.to_datetime(
    market["date"], format="mixed", errors="coerce", utc=True
).dt.date

news["date"] = pd.to_datetime(
    news[date_col], format="mixed", errors="coerce", utc=True
).dt.date

# Remove records without usable dates
market = market.dropna(subset=["date"])
news = news.dropna(subset=["date"])

# Aggregate news sentiment by ticker and date
news_daily = news.groupby(
    ["ticker", "date"], as_index=False
).agg(
    news_mentions=("news_sentiment", "count"),
    news_sentiment=("news_sentiment", "mean")
)

# Merge news sentiment with market and social data
df = market.merge(
    news_daily,
    on=["ticker", "date"],
    how="left"
)

df["news_mentions"] = df["news_mentions"].fillna(0)
df["news_sentiment"] = df["news_sentiment"].fillna(0)

# Calculate technical indicators separately for each ticker
results = []

for ticker, group in df.groupby("ticker"):
    group = group.sort_values("date").copy()

    close = group["close"]

    group["sma_20"] = close.rolling(20, min_periods=1).mean()
    group["sma_50"] = close.rolling(50, min_periods=1).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14, min_periods=14).mean()
    avg_loss = loss.rolling(14, min_periods=14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    group["rsi_14"] = 100 - (100 / (1 + rs))

    # Rolling support and resistance
    group["support_20"] = group["low"].rolling(
        20, min_periods=1
    ).min()

    group["resistance_20"] = group["high"].rolling(
        20, min_periods=1
    ).max()

    spread = group["resistance_20"] - group["support_20"]

    group["price_position"] = np.where(
        spread > 0,
        (close - group["support_20"]) / spread,
        0.5
    )

    group["trend"] = np.where(
        close > group["sma_20"], "UP",
        np.where(close < group["sma_20"], "DOWN", "SIDEWAYS")
    )

    results.append(group)

final_df = pd.concat(results, ignore_index=True)

output = BASE / "data/processed/final_market_features.csv"
final_df.to_csv(output, index=False)

print("\nFINAL MARKET FEATURES CREATED")
print("Rows:", len(final_df))
print("Tickers:", final_df["ticker"].nunique())
print("News articles merged:", int(final_df["news_mentions"].sum()))
print("Saved:", output)
