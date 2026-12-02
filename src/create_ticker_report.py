
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
INPUT = BASE / "data/processed/final_market_features.csv"
OUTPUT_DIR = BASE / "reports"

OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(INPUT)

# Company names for the report
COMPANY_NAMES = {
    "0700.HK": "Tencent",
    "1810.HK": "Xiaomi",
    "3690.HK": "Meituan",
    "9618.HK": "JD.com",
    "9988.HK": "Alibaba",
    "000270.KS": "Kia",
    "000660.KS": "SK Hynix",
    "005380.KS": "Hyundai Motor",
    "005930.KS": "Samsung Electronics",
    "035420.KS": "NAVER"
}

# Find available social sentiment columns
def find_column(candidates):
    for column in candidates:
        if column in df.columns:
            return column
    return None

social_mentions_col = find_column([
    "social_mentions", "mention_count",
    "mentions", "total_mentions", "post_count"
])

social_sentiment_col = find_column([
    "social_sentiment", "avg_social_sentiment",
    "avg_sentiment", "sentiment_score"
])

# Build one summary row per ticker
report_rows = []

for ticker, group in df.groupby("ticker"):
    group = group.sort_values("date")
    latest = group.iloc[-1]

    social_mentions = (
        pd.to_numeric(group[social_mentions_col], errors="coerce").fillna(0).sum()
        if social_mentions_col else 0
    )

    social_sentiment = (
        pd.to_numeric(group[social_sentiment_col], errors="coerce").dropna().mean()
        if social_sentiment_col else 0
    )

    news_mentions = (
        pd.to_numeric(group["news_mentions"], errors="coerce").fillna(0).sum()
        if "news_mentions" in group.columns else 0
    )

    news_sentiment = (
        pd.to_numeric(group["news_sentiment"], errors="coerce").dropna().mean()
        if "news_sentiment" in group.columns else 0
    )

    trend = latest.get("trend", "UNKNOWN")

    # Combine available social and news sentiment
    sentiment_values = []
    if social_mentions > 0 and social_sentiment_col:
        sentiment_values.append(social_sentiment)
    if news_mentions > 0:
        sentiment_values.append(news_sentiment)

    combined_sentiment = (
        sum(sentiment_values) / len(sentiment_values)
        if sentiment_values else 0
    )

    if combined_sentiment > 0.10:
        sentiment_label = "POSITIVE"
    elif combined_sentiment < -0.10:
        sentiment_label = "NEGATIVE"
    else:
        sentiment_label = "NEUTRAL"

    report_rows.append({
        "ticker": ticker,
        "company": COMPANY_NAMES.get(ticker, ticker),
        "exchange": "HKEX" if ticker.endswith(".HK") else "KRX",
        "social_mentions": int(social_mentions),
        "news_mentions": int(news_mentions),
        "total_mentions": int(social_mentions + news_mentions),
        "social_sentiment": round(social_sentiment, 4),
        "news_sentiment": round(news_sentiment, 4),
        "combined_sentiment": round(combined_sentiment, 4),
        "sentiment_label": sentiment_label,
        "market_trend": trend,
        "latest_close": latest.get("close"),
        "rsi_14": latest.get("rsi_14"),
        "support_20": latest.get("support_20"),
        "resistance_20": latest.get("resistance_20"),
        "price_position": latest.get("price_position")
    })

report = pd.DataFrame(report_rows)

# Rank by mentions first, then sentiment
report = report.sort_values(
    ["total_mentions", "combined_sentiment"],
    ascending=[False, False]
).reset_index(drop=True)

report.insert(0, "rank", range(1, len(report) + 1))

# Save CSV report
csv_path = OUTPUT_DIR / "final_ticker_report.csv"
report.to_csv(csv_path, index=False)

# Create a visual sentiment report
plot_data = report.sort_values("combined_sentiment")

plt.figure(figsize=(12, 7))
bars = plt.barh(
    plot_data["ticker"],
    plot_data["combined_sentiment"]
)

plt.axvline(0, linewidth=1)
plt.title("HKEX and KRX — Combined News and Social Sentiment")
plt.xlabel("Average sentiment score")
plt.ylabel("Ticker")
plt.tight_layout()

chart_path = OUTPUT_DIR / "ticker_sentiment_report.png"
plt.savefig(chart_path, dpi=200)
plt.close()

print("\n===== FINAL TICKER REPORT CREATED =====")
print(report[[
    "rank", "ticker", "company", "total_mentions",
    "combined_sentiment", "sentiment_label", "market_trend"
]].to_string(index=False))

print("\nCSV report:", csv_path)
print("Visual report:", chart_path)
