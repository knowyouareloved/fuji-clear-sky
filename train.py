import pandas as pd

df = pd.read_csv("data/kawaguchiko_daily.csv", parse_dates=["time"])

# target: is TOMORROW clear? (daily mean cloud cover under 30%)
df["clear_tmrw"] = (df["cloud_cover_mean"].shift(-1) < 30).astype(int)
df = df.iloc[:-1]                      # the last day has no tomorrow
df["month"] = df["time"].dt.month

print(len(df), "days | share of clear tomorrows:", round(df["clear_tmrw"].mean(), 2))
print(df.groupby("month")["clear_tmrw"].mean().round(2))
