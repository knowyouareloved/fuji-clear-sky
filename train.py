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
