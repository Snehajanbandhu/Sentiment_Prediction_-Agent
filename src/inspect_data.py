
import pandas as pd
from pathlib import Path

files = [
    "data/raw/price_bars.csv",
    "data/processed/sentiment_posts.csv",
    "data/processed/sentiment_by_ticker.csv",
    "data/processed/daily_market_dataset.csv"
]

for file in files:
    path = Path(file)

    print("\n" + "=" * 60)
    print("FILE:", file)

    if path.exists():
        df = pd.read_csv(path)

        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print("\nFirst 3 rows:")
        print(df.head(3).to_string(index=False))
    else:
        print("FILE NOT FOUND")
