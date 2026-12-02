
import json
import pandas as pd
import numpy as np
import trafilatura
import re

from pathlib import Path
from transformers import pipeline

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "Horizon-Labs/multilingual-sentiment-small"

# Asset keywords for matching social posts to tickers

# Asset keywords for matching social posts to tickers
ASSET_KEYWORDS = {
    # HKEX
    "0700.HK": [
        "tencent", "腾讯", "騰訊", "0700",
        "腾讯控股", "騰訊控股"
    ],
    "9988.HK": [
        "alibaba", "阿里巴巴", "阿里", "9988",
        "阿里巴巴集团", "阿里巴巴集團"
    ],
    "1810.HK": [
        "xiaomi", "小米", "1810", "小米集团", "小米集團"
    ],
    "3690.HK": [
        "meituan", "美团", "美團", "3690",
        "美团点评", "美團點評"
    ],
    "9618.HK": [
        "jd.com", "京东", "京東", "9618",
        "京东集团", "京東集團"
    ],

    # KRX
    "005930.KS": [
        "samsung", "삼성전자", "삼성", "005930"
    ],
    "000660.KS": [
        "sk hynix", "hynix", "하이닉스", "하닉",
        "에스케이하이닉스", "海力士", "000660"
    ],
    "035420.KS": [
        "naver", "네이버", "035420"
    ],
    "005380.KS": [
        "hyundai", "현대자동차", "현대차", "005380"
    ],
    "000270.KS": [
        "kia", "기아", "기아자동차", "000270"
    ]
}



def load_json(path):
    if not path.exists():
        print("File not found:", path.name)
        return []

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_article_text(message):
    """Extract readable article text from URLs in a social message."""

    message = str(message).strip()
    urls = re.findall(r'https?://\S+', message)

    for url in urls:
        url = url.rstrip(".,);]")

        try:
            downloaded = trafilatura.fetch_url(url)

            if downloaded:
                article_text = trafilatura.extract(downloaded)

                if article_text and len(article_text.strip()) >= 100:
                    return message + "\n" + article_text.strip()

        except Exception as error:
            print("Article extraction failed:", url, error)

    return message



def load_social_data():

    records = []

    # LIHKG
    lihkg_file = RAW_DIR / "lihkg_thread_tencent.json"

    for item in load_json(lihkg_file):
        text = item.get("content") or item.get("own_text") or ""

        if not text:
            continue

        records.append({
            "source": "LIHKG",
            "exchange": "HKEX",
            "post_id": item.get("thread_id"),
            "title": item.get("title"),
            "text": str(text),
            "timestamp": item.get("created_at"),
            "likes": item.get("like_count", 0),
            "dislikes": item.get("dislike_count", 0),
            "views": item.get("view_count", 0)
        })

    # Naver
    naver_file = RAW_DIR / "naver_samsung_005930.csv"

    if naver_file.exists():
        df = pd.read_csv(naver_file)

        for _, item in df.iterrows():
            text = item.get("text", "")

            if pd.isna(text) or not str(text).strip():
                continue

            records.append({
                "source": "Naver",
                "exchange": "KRX",
                "post_id": item.get("post_id"),
                "title": item.get("title"),
                "text": str(text),
                "timestamp": item.get("timestamp"),
                "likes": item.get("likes", 0),
                "dislikes": item.get("dislikes", 0),
                "views": item.get("views", 0)
            })

    # Telegram
    
    # Telegram
    telegram_file = RAW_DIR / "telegram_messages.csv"

    if telegram_file.exists():
        df = pd.read_csv(telegram_file)

        extracted_count = 0

        for _, item in df.iterrows():
            text = item.get("text", "")

            if pd.isna(text) or not str(text).strip():
                continue

            original_text = str(text).strip()
            enriched_text = extract_article_text(original_text)

            if enriched_text != original_text:
                extracted_count += 1

            records.append({
                "source": "Telegram",
                "exchange": item.get("exchange"),
                "post_id": item.get("message_id"),
                "title": "",
                "text": enriched_text,
                "timestamp": item.get("timestamp"),
                "likes": 0,
                "dislikes": 0,
                "views": item.get("views", 0)
            })

        print("Telegram articles enriched:", extracted_count)


    return records

def match_ticker(text):

    text_lower = text.lower()

    matches = []

    for ticker, keywords in ASSET_KEYWORDS.items():

        for keyword in keywords:

            if keyword.lower() in text_lower:
                matches.append(ticker)
                break

    return matches

def safe_number(value):

    try:
        number = pd.to_numeric(value, errors="coerce")

        if pd.isna(number):
            return 0.0

        return max(0.0, float(number))

    except (ValueError, TypeError):
        return 0.0

def main():

    print("Loading multilingual sentiment model...")

    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        device=-1
    )

    print("Model loaded successfully!")

    records = load_social_data()

    print("Social records loaded:", len(records))

    if not records:
        raise RuntimeError("No social records found.")

    # Remove duplicate posts
    unique_records = {}

    for item in records:
        key = (
            item["source"],
            str(item["post_id"]),
            item["text"]
        )
        unique_records[key] = item

    records = list(unique_records.values())

    # Only score actual non-empty text
    texts = [item["text"] for item in records]

    print("Running sentiment analysis...")

    predictions = classifier(
        texts,
        batch_size=4,
        truncation=True,
        max_length=256,
        top_k=None
    )

    results = []

    for item, prediction in zip(records, predictions):

        scores = {
            entry["label"].lower(): float(entry["score"])
            for entry in prediction
        }

        positive = scores.get("positive", 0.0)
        negative = scores.get("negative", 0.0)
        neutral = scores.get("neutral", 0.0)

        sentiment_score = positive - negative

        if sentiment_score > 0.10:
            direction = "POSITIVE"
        elif sentiment_score < -0.10:
            direction = "NEGATIVE"
        else:
            direction = "NEUTRAL"

        tickers = match_ticker(item["text"])

        likes = safe_number(item["likes"])
        dislikes = safe_number(item["dislikes"])
        views = safe_number(item["views"])

        engagement = (
            likes + dislikes + np.log1p(views)
        )

        results.append({
            **item,
            "matched_tickers": ",".join(tickers),
            "positive_probability": positive,
            "negative_probability": negative,
            "neutral_probability": neutral,
            "sentiment_score": sentiment_score,
            "direction": direction,
            "engagement": engagement
        })

    output = pd.DataFrame(results)

    output_file = PROCESSED_DIR / "sentiment_posts.csv"

    output.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    # Aggregate only ticker-matched posts.
    matched = output[
        output["matched_tickers"].astype(str).str.len() > 0
    ].copy()

    aggregated = []

    for _, row in matched.iterrows():

        for ticker in row["matched_tickers"].split(","):
            aggregated.append({
                "ticker": ticker,
                "source": row["source"],
                "sentiment_score": row["sentiment_score"],
                "direction": row["direction"],
                "engagement": row["engagement"]
            })

    if aggregated:

        aggregate_df = pd.DataFrame(aggregated)

        summary = aggregate_df.groupby("ticker").agg(
            mentions=("sentiment_score", "count"),
            avg_sentiment=("sentiment_score", "mean"),
            avg_engagement=("engagement", "mean")
        ).reset_index()

        summary["direction"] = np.select(
            [
                summary["avg_sentiment"] > 0.10,
                summary["avg_sentiment"] < -0.10
            ],
            ["POSITIVE", "NEGATIVE"],
            default="NEUTRAL"
        )

        summary.to_csv(
            PROCESSED_DIR / "sentiment_by_ticker.csv",
            index=False,
            encoding="utf-8-sig"
        )

        print("\nTicker sentiment summary:")
        print(summary.to_string(index=False))

    else:
        print(
            "No ticker-matched posts yet. "
            "Review keywords and source relevance."
        )

    print("\nSentiment analysis completed!")
    print("Total analyzed:", len(output))
    print("Saved:", output_file)

if __name__ == "__main__":
    main()