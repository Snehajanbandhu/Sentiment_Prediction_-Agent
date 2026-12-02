
import pandas as pd
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

print("\n===== RAW SOURCE FILES =====")

for file in RAW.iterdir():

    print("\nFile:", file.name)

    try:
        if file.suffix.lower() == ".csv":
            df = pd.read_csv(file)
            print("Rows:", len(df))
            print("Columns:", list(df.columns))

        elif file.suffix.lower() == ".json":
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)

            print("Records:", len(data) if isinstance(data, list) else "Not a list")

    except Exception as e:
        print("Could not inspect:", e)

print("\n===== COMPLETED =====")
