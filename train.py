import pandas as pd

df = pd.read_csv("data/kawaguchiko_daily.csv", parse_dates=["time"])

# target: is TOMORROW clear? (daily mean cloud cover under 30%)
df["clear_tmrw"] = (df["cloud_cover_mean"].shift(-1) < 30).astype(int)
df = df.iloc[:-1]                      # the last day has no tomorrow
df["month"] = df["time"].dt.month

print(len(df), "days | share of clear tomorrows:", round(df["clear_tmrw"].mean(), 2))
print(df.groupby("month")["clear_tmrw"].mean().round(2))

# time-based split: never shuffle, the future is the test
train = df[df["time"].dt.year <= 2023]
test = df[df["time"].dt.year >= 2024]
print("train", len(train), "| test", len(test))

import mlflow
from sklearn.metrics import f1_score

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("fuji-clear-sky")

with mlflow.start_run(run_name="persistence"):
    pred = (test["cloud_cover_mean"] < 30).astype(int)   # "tomorrow = today"
    f1 = f1_score(test["clear_tmrw"], pred)
    mlflow.log_param("model", "persistence")
    mlflow.log_metric("f1_test", f1)
    print("persistence F1:", round(f1, 3))

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["cloud_cover_mean", "relative_humidity_2m_mean", "precipitation_sum",
            "wind_speed_10m_max", "temperature_2m_mean", "month"]

def run(name, model, features=FEATURES):
    with mlflow.start_run(run_name=name):
        model.fit(train[features], train["clear_tmrw"])
        f1 = f1_score(test["clear_tmrw"], model.predict(test[features]))
        mlflow.log_param("model", name)
        mlflow.log_param("features", ",".join(features))
        mlflow.log_metric("f1_test", f1)
        print(name, "F1:", round(f1, 3))

run("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))
run("logreg_balanced", make_pipeline(StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight="balanced")))
from sklearn.ensemble import RandomForestClassifier
run("forest_balanced", RandomForestClassifier(
    n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=0))
import numpy as np
for d in (train, test):
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
CYCLIC = [f for f in FEATURES if f != "month"] + ["month_sin", "month_cos"]
run("logreg_balanced_cyclic", make_pipeline(StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight="balanced")), CYCLIC)

import joblib
from pathlib import Path

# the test picked the winner; now retrain it on ALL years for real use
final = make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=1000, class_weight="balanced"))
final.fit(df[FEATURES], df["clear_tmrw"])
with mlflow.start_run(run_name="final_all_years"):
    mlflow.log_param("model", "logreg_balanced")
    mlflow.log_param("trained_on", "2016-2025")
    mlflow.sklearn.log_model(final, name="model", input_example=df[FEATURES].head(3))
Path("models").mkdir(exist_ok=True)
joblib.dump(final, "models/fuji_logreg.joblib")
print("saved models/fuji_logreg.joblib")
