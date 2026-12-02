
import pandas as pd
import numpy as np
from pathlib import Path
from transformers import pipeline
from sentiment_analysis import MODEL_NAME

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data" / "raw" / "gdelt_news.csv"
OUTPUT = ROOT / "data" / "processed" / "news_sentiment.csv"

print("Loading GDELT news...")

df = pd.read_csv(INPUT)

df = df.dropna(subset=["title"]).copy()
df["title"] = df["title"].astype(str).str.strip()
df = df[df["title"] != ""]

print("News articles:", len(df))

print("Loading multilingual sentiment model...")

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    device=-1
)

print("Analysing news headlines...")

predictions = classifier(
    df["title"].tolist(),
    batch_size=4,
    truncation=True,
    max_length=256,
    top_k=None
)

results = []

for (_, row), prediction in zip(df.iterrows(), predictions):

    scores = {
        item["label"].lower(): float(item["score"])
        for item in prediction
    }

    positive = scores.get("positive", 0.0)
    negative = scores.get("negative", 0.0)
    neutral = scores.get("neutral", 0.0)

    score = positive - negative

    if score > 0.10:
        direction = "POSITIVE"
    elif score < -0.10:
        direction = "NEGATIVE"
    else:
        direction = "NEUTRAL"

    results.append({
        **row.to_dict(),
        "positive_probability": positive,
        "negative_probability": negative,
        "neutral_probability": neutral,
        "news_sentiment": score,
        "news_direction": direction
    })

output = pd.DataFrame(results)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

output.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

print("\n===== NEWS SENTIMENT COMPLETED =====")
print("Articles analysed:", len(output))

print("\nSentiment by ticker:")

print(
    output.groupby("ticker").agg(
        articles=("news_sentiment", "count"),
        avg_news_sentiment=("news_sentiment", "mean")
    ).round(4).to_string()
)

print("\nSaved:", OUTPUT)
