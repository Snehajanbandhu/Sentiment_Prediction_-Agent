
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SOCIAL_FILE = ROOT / "data" / "processed" / "sentiment_posts.csv"
MARKET_FILE = ROOT / "data" / "processed" / "daily_market_dataset.csv"

OUTPUT_SENTIMENT = ROOT / "data" / "processed" / "daily_sentiment_by_ticker.csv"
OUTPUT_MARKET = ROOT / "data" / "processed" / "daily_market_dataset_social.csv"

print("Loading social and market data...")

social = pd.read_csv(SOCIAL_FILE)
market = pd.read_csv(MARKET_FILE)

# 1. Parse timestamps
# 1. Parse mixed timestamp formats
social["timestamp"] = pd.to_datetime(
    social["timestamp"],
    format="mixed",
    utc=True,
    errors="coerce"
)

# Convert UTC timestamps to exchange-local dates
offsets = social["exchange"].map({
    "HKEX": 8,
    "KRX": 9
}).fillna(0)

local_timestamp = (
    social["timestamp"] +
    pd.to_timedelta(offsets, unit="h")
)


social["date"] = local_timestamp.dt.strftime("%Y-%m-%d")

# 2. Remove records without matched tickers
social = social.dropna(subset=["matched_tickers", "date"]).copy()

# 3. Split multiple tickers into separate rows
social["ticker"] = social["matched_tickers"].astype(str).str.split(",")

social = social.explode("ticker")

social["ticker"] = social["ticker"].str.strip()

social = social[social["ticker"] != ""]

# 4. Aggregate by date and ticker
daily = social.groupby(["date", "ticker"]).agg(
    social_mentions=("sentiment_score", "count"),
    avg_sentiment=("sentiment_score", "mean"),
    sentiment_std=("sentiment_score", "std"),
    avg_engagement=("engagement", "mean"),
    total_engagement=("engagement", "sum"),
    positive_posts=("direction", lambda x: (x == "POSITIVE").sum()),
    negative_posts=("direction", lambda x: (x == "NEGATIVE").sum()),
    neutral_posts=("direction", lambda x: (x == "NEUTRAL").sum()),
    source_count=("source", "nunique")
).reset_index()

daily["sentiment_std"] = daily["sentiment_std"].fillna(0)

daily.to_csv(OUTPUT_SENTIMENT, index=False)

print("\nDaily sentiment aggregation:")
print(daily.to_string(index=False))

# 5. Prepare market data
market["date"] = pd.to_datetime(
    market["date"], errors="coerce"
).dt.strftime("%Y-%m-%d")

# Remove old sentiment columns before rebuilding them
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

market = market.drop(
    columns=sentiment_columns,
    errors="ignore"
)

# 6. Merge by date and ticker
final = market.merge(
    daily,
    on=["date", "ticker"],
    how="left"
)

# 7. Mark missing social coverage
final["social_coverage_missing"] = (
    final["social_mentions"].isna().astype(int)
)

numeric_columns = [
    "social_mentions",
    "avg_sentiment",
    "sentiment_std",
    "avg_engagement",
    "total_engagement",
    "positive_posts",
    "negative_posts",
    "neutral_posts",
    "source_count"
]

final[numeric_columns] = final[numeric_columns].fillna(0)

# 8. Save new dataset
final.to_csv(OUTPUT_MARKET, index=False)

print("\n========== COMPLETED ==========")
print("Social records after ticker expansion:", len(social))
print("Daily sentiment records:", len(daily))
print("Market rows:", len(final))
print("Rows with social coverage:",
      (final["social_coverage_missing"] == 0).sum())
print("Rows without social coverage:",
      (final["social_coverage_missing"] == 1).sum())

print("\nSaved sentiment:", OUTPUT_SENTIMENT)
print("Saved market dataset:", OUTPUT_MARKET)
