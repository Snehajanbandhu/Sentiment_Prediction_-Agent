
import requests
import pandas as pd
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "raw" / "gdelt_news.csv"

API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

ASSETS = {
    "0700.HK": 'Tencent OR 騰訊 OR 腾讯',
    "1810.HK": 'Xiaomi OR 小米',
    "3690.HK": 'Meituan OR 美團 OR 美团',
    "9618.HK": '"JD.com" OR 京東 OR 京东',
    "9988.HK": 'Alibaba OR 阿里巴巴',
    "000270.KS": 'Kia OR 기아자동차 OR 기아',
    "000660.KS": '"SK Hynix" OR 하이닉스 OR 하닉',
    "005380.KS": 'Hyundai Motor OR 현대자동차 OR 현대차',
    "005930.KS": 'Samsung Electronics OR 삼성전자',
    "035420.KS": 'Naver OR 네이버'
}

records = []

print("Starting GDELT news collection...")
print("Search period: Last 10 days")

for ticker, query in ASSETS.items():

    print("\nSearching:", ticker)

    params = {
        "query": f"({query})",
        "mode": "ArtList",
        "format": "json",
        "timespan": "10d",
        "maxrecords": 20,
        "sort": "DateDesc"
    }

    try:
        response = requests.get(
            API_URL,
            params=params,
            timeout=30,
            headers={"User-Agent": "SentimentPredictionMVP/1.0"}
        )

        response.raise_for_status()

        if "json" not in response.headers.get("Content-Type", "").lower():
            print("Unexpected API response. Skipping:", ticker)
            continue

        data = response.json()
        articles = data.get("articles", [])

        print("Articles found:", len(articles))

        for article in articles:

            records.append({
                "source": "GDELT",
                "ticker": ticker,
                "exchange": "HKEX" if ticker.endswith(".HK") else "KRX",
                "title": article.get("title", ""),
                "text": article.get("title", ""),
                "url": article.get("url", ""),
                "domain": article.get("domain", ""),
                "timestamp": article.get("seendate", ""),
                "language": article.get("language", ""),
                "source_country": article.get("sourcecountry", "")
            })

    except Exception as error:
        print("Collection error for", ticker, ":", error)

    # GDELT asks users to limit requests to approximately
    # one request every five seconds.
    time.sleep(6)

if records:

    df = pd.DataFrame(records)

    df = df.drop_duplicates(subset=["ticker", "url"])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== NEWS COLLECTION COMPLETED =====")
    print("Total articles:", len(df))
    print("Assets covered:", df["ticker"].nunique())
    print("\nArticles by ticker:")
    print(df.groupby("ticker").size().to_string())
    print("\nSaved:", OUTPUT)

else:
    print("\nNo news articles collected.")
    print("Check API availability and try again.")
