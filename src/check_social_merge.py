
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

market_file = ROOT / "data" / "processed" / "daily_market_dataset.csv"
sentiment_file = ROOT / "data" / "processed" / "sentiment_by_ticker.csv"

market = pd.read_csv(market_file)
sentiment = pd.read_csv(sentiment_file)

print("\n===== MARKET DATA =====")
print("Columns:", market.columns.tolist())
print("Rows:", len(market))
print("Tickers:", market["ticker"].unique())

print("\n===== SENTIMENT DATA =====")
print("Columns:", sentiment.columns.tolist())
print("Rows:", len(sentiment))
print(sentiment.head(10).to_string(index=False))

print("\n===== MARKET TICKERS =====")
print(sorted(market["ticker"].astype(str).unique()))

print("\n===== SENTIMENT TICKERS =====")
print(sorted(sentiment["ticker"].astype(str).unique()))

print("\n===== SENTIMENT RECORD COUNTS =====")
print(sentiment.groupby("ticker").size())

print("\n===== COMPLETED =====")
