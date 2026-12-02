
import os
import json
import csv
from pathlib import Path

from dotenv import load_dotenv
from apify_client import ApifyClient

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

API_TOKEN = os.getenv("APIFY_API_TOKEN")

if not API_TOKEN:
    raise ValueError("APIFY_API_TOKEN missing from .env")

client = ApifyClient(API_TOKEN)

ACTOR_ID = "hgservices/naver-stock-discussion-scraper"

RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def main():

    # Samsung Electronics – KRX
    ticker = "005930"

    actor_input = {
        "stocks": [ticker],
        "dateFrom": "2026-11-20",
        "maxResults": 3
    }

    print("Starting Naver Finance Actor...")

    run = client.actor(ACTOR_ID).call(
        run_input=actor_input
    )

    if run is None:
        raise RuntimeError("No run information returned.")

    status = run.status
    print("Actor status:", status)

    if str(status) != "SUCCEEDED":
        raise RuntimeError(f"Naver Actor failed: {status}")

    dataset_id = run.default_dataset_id

    records = list(
        client.dataset(dataset_id).iterate_items()
    )

    print("Records collected:", len(records))

    # Save original records without changing the Korean text
    json_path = RAW_DIR / "naver_samsung_005930.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("JSON saved:", json_path)

    # Normalize the records for our sentiment pipeline
    normalized = []

    for item in records:
        normalized.append({
            "source": "naver_finance",
            "exchange": "KRX",
            "ticker": ticker,
            "asset_name": item.get("stockName"),
            "post_id": item.get("postId"),
            "title": item.get("title"),
            "text": item.get("text"),
            "author": item.get("author"),
            "timestamp": item.get("writtenAt"),
            "views": item.get("views"),
            "likes": item.get("likes"),
            "dislikes": item.get("dislikes"),
            "is_holder_verified": item.get("isHolderVerified"),
            "url": item.get("url")
        })

    # Save normalized CSV
    csv_path = RAW_DIR / "naver_samsung_005930.csv"

    if normalized:
        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=normalized[0].keys()
            )

            writer.writeheader()
            writer.writerows(normalized)

    print("CSV saved:", csv_path)
    print("\nNaver scraping completed successfully!")


if __name__ == "__main__":
    main()
