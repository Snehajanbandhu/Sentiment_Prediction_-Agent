
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data" / "predictions" / "prediction_results.csv"
OUTPUT_FILE = ROOT / "reports" / "ticker_evaluation.csv"

print("Loading prediction results...")

df = pd.read_csv(INPUT_FILE)

required = [
    "ticker",
    "exchange",
    "close",
    "actual_next_close",
    "predicted_next_close"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required).copy()

# Calculate errors
df["model_error"] = (
    df["actual_next_close"] - df["predicted_next_close"]
).abs()

df["baseline_error"] = (
    df["actual_next_close"] - df["close"]
).abs()

# Calculate percentage errors
df["model_ape"] = (
    df["model_error"] /
    df["actual_next_close"].abs().replace(0, np.nan)
) * 100

# Direction accuracy
actual_direction = np.sign(
    df["actual_next_close"] - df["close"]
)

predicted_direction = np.sign(
    df["predicted_next_close"] - df["close"]
)

df["direction_correct"] = (
    actual_direction == predicted_direction
)

# Overall metrics
print("\n========== OVERALL EVALUATION ==========")

print("Total predictions:", len(df))

print("Model MAE:", round(df["model_error"].mean(), 4))

print("Baseline MAE:", round(df["baseline_error"].mean(), 4))

print("Model MAPE:", round(df["model_ape"].mean(), 2), "%")

print(
    "Direction accuracy:",
    round(df["direction_correct"].mean() * 100, 2),
    "%"
)

# Per-ticker evaluation
summary = df.groupby(
    ["exchange", "ticker"]
).agg(
    predictions=("model_error", "count"),
    model_mae=("model_error", "mean"),
    baseline_mae=("baseline_error", "mean"),
    mape=("model_ape", "mean"),
    direction_accuracy=("direction_correct", "mean")
).reset_index()

summary["direction_accuracy"] *= 100

summary["model_better_than_baseline"] = (
    summary["model_mae"] < summary["baseline_mae"]
)

summary = summary.sort_values(
    "model_mae"
)

print("\n========== PERFORMANCE BY TICKER ==========")

print(summary.to_string(index=False))

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

summary.to_csv(OUTPUT_FILE, index=False)

print("\nEvaluation saved:", OUTPUT_FILE)

print("\n========== EVALUATION COMPLETED ==========")
