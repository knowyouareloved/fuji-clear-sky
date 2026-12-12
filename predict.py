import json, joblib, requests
import pandas as pd
from pathlib import Path

URL = "https://api.open-meteo.com/v1/forecast"
FEATURES = ["cloud_cover_mean", "relative_humidity_2m_mean", "precipitation_sum",
            "wind_speed_10m_max", "temperature_2m_mean", "month"]

params = dict(latitude=35.50, longitude=138.76, timezone="Asia/Tokyo",
              forecast_days=1, daily=",".join(FEATURES[:-1]))
r = requests.get(URL, params=params, timeout=30)
r.raise_for_status()

today = pd.DataFrame(r.json()["daily"])
today["month"] = pd.to_datetime(today["time"]).dt.month

model = joblib.load("models/fuji_logreg.joblib")
p = model.predict_proba(today[FEATURES])[0, 1]
day = today["time"][0]
print(f"Today {day}: cloud cover {today['cloud_cover_mean'][0]}%")
print(f"Tomorrow at Kawaguchiko: {p:.0%} chance of a clear day")

Path("predictions").mkdir(exist_ok=True)
out = {"made_on": day, "p_clear_tomorrow": round(float(p), 3),
       "today": today[FEATURES].iloc[0].to_dict()}
(Path("predictions") / f"{day}.json").write_text(json.dumps(out, indent=2))
