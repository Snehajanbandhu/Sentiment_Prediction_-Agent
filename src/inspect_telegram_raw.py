
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FILE = ROOT / "data" / "raw" / "telegram_raw.json"

with open(FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print("\n===== TELEGRAM RAW JSON =====")
print("Total records:", len(data))

for i, item in enumerate(data):

    print("\nRecord:", i + 1)
    print("Available fields:", list(item.keys()))

    print("Message ID:", item.get("message_id"))
    print("Exchange:", item.get("exchange"))
    print("Timestamp:", item.get("timestamp"))
    print("Text:", str(item.get("text", ""))[:350])

print("\n===== COMPLETED =====")
