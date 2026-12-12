import joblib
import pandas as pd

FEATURES = ["cloud_cover_mean", "relative_humidity_2m_mean", "precipitation_sum",
            "wind_speed_10m_max", "temperature_2m_mean", "month"]
df = pd.read_csv("data/kawaguchiko_daily.csv", parse_dates=["time"])


def test_every_day_is_there_once():
    gaps = df["time"].diff().dropna()
    assert (gaps == pd.Timedelta(days=1)).all()


def test_no_missing_values():
    assert df.notna().all().all()


def test_cloud_cover_is_a_percentage():
    assert df["cloud_cover_mean"].between(0, 100).all()


def test_model_returns_a_probability():
    model = joblib.load("models/fuji_logreg.joblib")
    row = pd.DataFrame([{"cloud_cover_mean": 10, "relative_humidity_2m_mean": 50,
                         "precipitation_sum": 0, "wind_speed_10m_max": 5,
                         "temperature_2m_mean": 2, "month": 1}])
    p = model.predict_proba(row[FEATURES])[0, 1]
    assert 0 <= p <= 1
