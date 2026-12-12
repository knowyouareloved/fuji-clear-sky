import pandas as pd, requests
from pathlib import Path

URL = "https://archive-api.open-meteo.com/v1/archive"
params = dict(
    latitude=35.50, longitude=138.76,     # Lake Kawaguchiko
    start_date="2016-01-01", end_date="2025-12-31",
    timezone="Asia/Tokyo",
    daily="cloud_cover_mean,relative_humidity_2m_mean,precipitation_sum,"
          "wind_speed_10m_max,temperature_2m_mean",
)
r = requests.get(URL, params=params, timeout=60)
r.raise_for_status()

df = pd.DataFrame(r.json()["daily"])
Path("data").mkdir(exist_ok=True)
df.to_csv("data/kawaguchiko_daily.csv", index=False)
print(df.shape)
print(df.head())
