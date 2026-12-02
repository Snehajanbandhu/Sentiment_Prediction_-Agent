
import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ----------------------------------
# 1. PATHS
# ----------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT / "data" / "processed" / "daily_market_dataset.csv"
MODEL_DIR = ROOT / "models"
PREDICTION_DIR = ROOT / "data" / "predictions"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# ----------------------------------
# 2. LOAD DATA
# ----------------------------------

print("Loading market dataset...")

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(df["date"], errors="coerce")

df = df.dropna(subset=["date", "close", "next_close"])

df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

df["target_date"] = (
    df.groupby("ticker")["date"].shift(-1)
)

df = df.dropna(subset=["target_date"])

print("Dataset shape:", df.shape)
print("Assets:", df["ticker"].nunique())

# ----------------------------------
# 3. FEATURE ENGINEERING
# ----------------------------------

df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month

numeric_features = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "adj_close",
    "social_mentions",
    "avg_sentiment",
    "sentiment_std",
    "avg_engagement",
    "total_engagement",
    "positive_posts",
    "negative_posts",
    "neutral_posts",
    "source_count",
    "social_coverage_missing",
    "day_of_week",
    "month"
]

categorical_features = [
    "exchange",
    "ticker",
    "asset_name"
]

numeric_features = [
    c for c in numeric_features if c in df.columns
]

categorical_features = [
    c for c in categorical_features if c in df.columns
]

features = numeric_features + categorical_features

X = df[features].copy()
y = df["next_return"].copy()

# ----------------------------------
# 4. CHRONOLOGICAL TRAIN TEST SPLIT
# ----------------------------------

unique_dates = sorted(df["date"].unique())

split_index = int(len(unique_dates) * 0.80)

split_date = unique_dates[split_index]

train_mask = (
    (df["date"] < split_date) &
    (df["target_date"] < split_date)
)

test_mask = df["date"] >= split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Test begins:", split_date)

if len(X_train) == 0 or len(X_test) == 0:
    raise ValueError("Not enough data for chronological validation.")

# ----------------------------------
# 5. PREPROCESSING
# ----------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# ----------------------------------
# 6. RANDOM FOREST MODEL
# ----------------------------------

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Model training completed!")

# ----------------------------------
# 7. PREDICTIONS
# ----------------------------------

predictions = model.predict(X_test)

baseline_predictions = np.zeros(len(X_test))

# ----------------------------------
# 8. EVALUATION
# ----------------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

actual_direction = y_test.values > 0

predicted_direction = predictions > 0

direction_accuracy = np.mean(
    actual_direction == predicted_direction
) * 100

print("\n========== MODEL RESULTS ==========")

print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

print(f"Baseline MAE: {baseline_mae:.4f}")

print(f"Direction Accuracy: {direction_accuracy:.2f}%")

# ----------------------------------
# 9. SAVE PREDICTIONS
# ----------------------------------

results = df.loc[test_mask, [
    "date",
    "exchange",
    "ticker",
    "asset_name",
    "close",
    "next_close"
]].copy()

results["predicted_next_close"] = (
    results["close"] * (1 + predictions)
)

results["actual_next_close"] = results["next_close"]

results["predicted_direction"] = np.where(
    predictions > results["close"],
    "UP",
    np.where(predictions < results["close"], "DOWN", "NEUTRAL")
)

results["actual_direction"] = np.where(
    results["actual_next_close"] > results["close"],
    "UP",
    np.where(results["actual_next_close"] < results["close"], "DOWN", "NEUTRAL")
)

results["absolute_error"] = abs(
    results["actual_next_close"] -
    results["predicted_next_close"]
)

results.to_csv(
    PREDICTION_DIR / "prediction_results.csv",
    index=False
)

# ----------------------------------
# 10. SAVE MODEL AND METRICS
# ----------------------------------

joblib.dump(
    model,
    MODEL_DIR / "random_forest_model.pkl"
)

metrics = {
    "model": "RandomForestRegressor",
    "training_rows": len(X_train),
    "testing_rows": len(X_test),
    "test_start_date": str(split_date),
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2),
    "Baseline_MAE": float(baseline_mae),
    "Direction_Accuracy": float(direction_accuracy)
}

with open(REPORT_DIR / "model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\n========== COMPLETED ==========")

print("Model saved:", MODEL_DIR / "random_forest_model.pkl")

print("Predictions saved:", PREDICTION_DIR / "prediction_results.csv")

print("Metrics saved:", REPORT_DIR / "model_metrics.json")
