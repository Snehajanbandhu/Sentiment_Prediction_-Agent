
import os
import json
import csv
from pathlib import Path

from dotenv import load_dotenv
from apify_client import ApifyClient

# Load API credentials
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

API_TOKEN = os.getenv("APIFY_API_TOKEN")

if not API_TOKEN:
    raise ValueError("APIFY_API_TOKEN missing from .env")

client = ApifyClient(API_TOKEN)

ACTOR_ID = "claude_code_reviewer/lihkg-scraper-en"

RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def save_json(filename, records):
    path = RAW_DIR / filename

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=2,
            default=str
        )

    print(f"Saved {len(records)} records to {path}")


def run_actor(actor_input):
    print("\nStarting Apify Actor...")

    run = client.actor(ACTOR_ID).call(
        run_input=actor_input
    )

    if run is None:
        raise RuntimeError("Apify returned no run information.")

    # Apify SDK returns a Run object, not a dictionary
    status = run.status

    print("Actor status:", status)

    if str(status) != "SUCCEEDED":
        raise RuntimeError(f"Actor failed with status: {status}")

    # Access dataset ID using the object's attribute
    dataset_id = run.default_dataset_id

    records = list(
        client.dataset(dataset_id).iterate_items()
    )

    print("Records collected:", len(records))

    return records



def main():

    # 1. Search for Tencent discussions
    search_input = {
        "mode": "search",
        "keywords": ["騰訊"],
        "order": "desc_reply_time",
        "maxItems": 3,
        "dateFrom": "10d",
        "aiLabels": False
    }

    search_records = run_actor(search_input)

    save_json(
        "lihkg_search_tencent.json",
        search_records
    )

    # 2. Extract one matching thread
    thread_ids = list({
        str(item["thread_id"])
        for item in search_records
        if item.get("thread_id")
    })

    if not thread_ids:
        print("No matching thread IDs found.")
        return

    selected_ids = thread_ids[:1]

    thread_input = {
        "mode": "thread",
        "threadIds": selected_ids,
        "maxItems": 1
    }

    thread_records = run_actor(thread_input)

    save_json(
        "lihkg_thread_tencent.json",
        thread_records
    )

    print("\nLIHKG pipeline completed successfully!")


if __name__ == "__main__":
    main()
