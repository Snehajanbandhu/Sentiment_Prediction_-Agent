
import os
import json
import csv
from pathlib import Path

from dotenv import load_dotenv
from apify_client import ApifyClient

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

token = os.getenv("APIFY_API_TOKEN")

if not token:
    raise ValueError("APIFY_API_TOKEN missing")

client = ApifyClient(token)

ACTOR_ID = "innolabs/telegram-scraper"

RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def main():
    actor_input = {
        "channels": [
            "corevalue",
            "mingtak"
        ],
        "maxMessagesPerChannel": 5,
        "newerThan": "2026-11-20",
        "includeChannelInfo": True
    }

    print("Starting Telegram scraper...")

    run = client.actor(ACTOR_ID).call(
        run_input=actor_input
    )

    if run is None:
        raise RuntimeError("No run returned")

    print("Actor status:", run.status)

    if str(run.status) != "SUCCEEDED":
        raise RuntimeError("Telegram Actor failed")

    records = list(
        client.dataset(
            run.default_dataset_id
        ).iterate_items()
    )

    print("Total records:", len(records))

    # Save original records
    json_path = RAW_DIR / "telegram_raw.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            records,
            f,
            ensure_ascii=False,
            indent=2
        )

    # Separate actual messages from channel metadata
    messages = []

    for item in records:
        if item.get("type") != "message":
            continue

        channel = item.get("channelUsername")

        exchange = {
            "corevalue": "KRX",
            "mingtak": "HKEX"
        }.get(str(channel).lower(), "UNKNOWN")

        messages.append({
            "source": "telegram",
            "exchange": exchange,
            "channel": channel,
            "message_id": item.get("id"),
            "text": item.get("text"),
            "timestamp": item.get("date"),
            "views": item.get("views"),
            "reactions": item.get("totalReactions"),
            "url": item.get("url")
        })

    csv_path = RAW_DIR / "telegram_messages.csv"

    columns = [
        "source", "exchange", "channel",
        "message_id", "text", "timestamp",
        "views", "reactions", "url"
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(messages)

    print("Messages collected:", len(messages))
    print("JSON saved:", json_path)
    print("CSV saved:", csv_path)
    print("Telegram scraping completed!")


if __name__ == "__main__":
    main()
