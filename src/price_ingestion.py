
import yaml
import yfinance as yf
import pandas as pd
from pathlib import Path

# Project directories
ROOT = Path(__file__).resolve().parent.parent

CONFIG_FILE = ROOT / "config" / "assets.yaml"
RAW_DIR = ROOT / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)


def load_assets():
    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    assets = []

    for exchange, details in config["exchanges"].items():
        for asset in details["assets"]:
            assets.append({
                "exchange": exchange,
                "ticker": str(asset["ticker"]),
                "asset_name": asset["name"]
            })

    return assets


def download_prices(asset):

    ticker = asset["ticker"]

    print(f"\nDownloading: {asset['asset_name']} ({ticker})")

    try:
        data = yf.download(
            ticker,
            period="2y",
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False
        )

        if data.empty:
            print("No price data available:", ticker)
            return None

        # Handle multi-level columns
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data = data.reset_index()

        # Standardize column names
        data.columns = [
            str(column).lower().replace(" ", "_")
            for column in data.columns
        ]

        data = data.rename(columns={
            "datetime": "date",
            "adj_close": "adj_close"
        })

        required = [
            "date", "open", "high",
            "low", "close", "volume"
        ]

        for column in required:
            if column not in data.columns:
                raise ValueError(
                    f"Missing column {column} for {ticker}"
                )

        data["exchange"] = asset["exchange"]
        data["ticker"] = ticker
        data["asset_name"] = asset["asset_name"]

        if "adj_close" not in data.columns:
            data["adj_close"] = data["close"]

        data["date"] = pd.to_datetime(data["date"]).dt.strftime(
            "%Y-%m-%d"
        )

        print("Rows downloaded:", len(data))
        print("Latest closing price:", data["close"].iloc[-1])

        return data

    except Exception as error:
        print(f"Error downloading {ticker}: {error}")
        return None


def main():

    print("Loading asset configuration...")

    assets = load_assets()

    print("Total assets configured:", len(assets))

    if len(assets) != 10:
        raise ValueError(
            f"Expected 10 assets, found {len(assets)}"
        )

    all_prices = []

    for asset in assets:
        result = download_prices(asset)

        if result is not None:
            all_prices.append(result)

    if not all_prices:
        raise RuntimeError("No price data downloaded.")

    final_data = pd.concat(
        all_prices,
        ignore_index=True
    )

    output_file = RAW_DIR / "price_bars.csv"

    final_data.to_csv(output_file, index=False)

    print("\n================================")
    print("PRICE INGESTION COMPLETED")
    print("================================")

    print("Assets configured:", len(assets))
    print("Assets downloaded:", final_data["ticker"].nunique())
    print("Total price records:", len(final_data))
    print("Saved file:", output_file)

    print("\nRecords by exchange:")
    print(final_data.groupby("exchange")["ticker"].nunique())


if __name__ == "__main__":
    main()
