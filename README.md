
# Heng Seng Sentiment Price Prediction Agent

## 1. Project Overview

This project is an experimental Python-based sentiment and market analysis agent covering 10 assets listed on the Hong Kong Stock Exchange (HKEX) and Korea Exchange (KRX).

It combines social-media data, news headlines, historical market prices, sentiment analysis, and technical indicators to generate ticker-level reports and evaluate next-period return predictions.

## 2. Assets Covered

### Hong Kong Stock Exchange (HKEX)

| Ticker | Company |
|---|---|
| 0700.HK | Tencent |
| 1810.HK | Xiaomi |
| 3690.HK | Meituan |
| 9618.HK | JD.com |
| 9988.HK | Alibaba |

### Korea Exchange (KRX)

| Ticker | Company |
|---|---|
| 000270.KS | Kia |
| 000660.KS | SK Hynix |
| 005380.KS | Hyundai Motor |
| 005930.KS | Samsung Electronics |
| 035420.KS | NAVER |

## 3. Data Sources

The project uses the following collected data sources:

- LIHKG discussion data
- Naver Finance data
- Telegram messages
- GDELT news headlines
- Historical price-bar dataset

Apify actors were used for social-data collection.

Exa API integration could not be completed because API credits were unavailable. GDELT was used as a free news-data alternative.

## 4. Sentiment Analysis

A multilingual transformer-based sentiment model is used to analyse collected social posts and news headlines.

The pipeline produces sentiment scores and ticker-level sentiment summaries.

Collected data included:
- 26 social records processed
- 62 GDELT news articles collected
- 62 news headlines analysed
- 10 assets represented in the market dataset

Social and news coverage is uneven across assets.

## 5. Technical Analysis

The feature engineering pipeline calculates:

- 20-period Simple Moving Average (SMA)
- 50-period Simple Moving Average (SMA)
- 14-period Relative Strength Index (RSI)
- Rolling 20-period support
- Rolling 20-period resistance
- Price position within the rolling support/resistance range
- Market trend direction

## 6. Ticker Report

The final ticker report ranks assets by total mentions and sentiment.

Generated files:

- `reports/final_ticker_report.csv`
- `reports/ticker_sentiment_report.png`

The report includes mention counts, combined sentiment, sentiment label, market trend, latest close, RSI, support, and resistance.

## 7. Prediction Model

A machine-learning prototype was developed to predict next-period returns.

The evaluation uses a chronological train/test split and compares the model against a zero-return baseline.

Current experimental evaluation:

- Mean Absolute Error: approximately 0.0269
- Zero-return baseline MAE: approximately 0.0254
- R-squared: approximately -0.1385
- Directional accuracy: approximately 50%

The current model has not demonstrated predictive improvement over the baseline. Further data collection, feature engineering, and validation are required.

## 8. Project Structure

```text
HengSeng_sentimental_agent/
├── data/
│   ├── raw/
│   └── processed/
├── reports/
│   ├── final_ticker_report.csv
│   └── ticker_sentiment_report.png
├── src/
│   ├── sentiment_analysis.py
│   ├── build_daily_sentiment.py
│   ├── train_prediction.py
│   ├── process_news_sentiment.py
│   ├── build_final_features.py
│   └── create_ticker_report.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 9. Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 10. Execution

Run the scripts in the appropriate order:

1. Collect social data using the configured Apify actors.
2. Run social sentiment analysis.
3. Build daily sentiment and market datasets.
4. Collect news using the GDELT collector.
5. Process news sentiment.
6. Build final market features.
7. Generate the ticker report.
8. Train and evaluate the prediction model.

## 11. Limitations

- Social-media coverage is limited and uneven across tickers.
- GDELT requests were rate-limited for some ticker queries.
- Exa API integration was unavailable because account credits were exhausted.
- News and social sentiment may contain irrelevant or incidental ticker mentions.
- The current model has not demonstrated reliable predictive improvement over the baseline.
- Support and resistance levels are historical rolling estimates, not guaranteed price levels.

## 12. Disclaimer

This project is an experimental research prototype for sentiment and market analysis. It is not a production trading system or investment recommendation.
