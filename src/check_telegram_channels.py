
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "raw" / "telegram_raw.json"

with open(FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print("\n===== TELEGRAM CHANNEL DETAILS =====")

for item in data:

    if not item.get("text"):
        continue

    print("\nMessage ID:", item.get("id"))
    print("Channel:", item.get("channelTitle"))
    print("Username:", item.get("channelUsername"))
    print("Date:", item.get("date"))
    print("Source input:", item.get("sourceInput"))
    print("Search query:", item.get("searchQuery"))
    print("Text:", str(item.get("text"))[:180])

print("\n===== COMPLETED =====")
