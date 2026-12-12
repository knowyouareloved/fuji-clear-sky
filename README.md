# fuji-clear-sky

Can I predict tomorrow's clear-sky days at Lake Kawaguchiko (Fuji) from today's weather?

![Clear days by month](docs/clear_by_month.png)

## What I found

1. WRITE: the season (which months are best and worst for seeing Fuji, and roughly how much)
2. WRITE: the baseline (did a model beat "tomorrow = today", and what did it take?)
3. WRITE: what didn't help (the forest and the cyclic month)

| run | F1 on 2024–25 |
|---|---|
| logreg_balanced | 0.459 |
| logreg_balanced_cyclic | 0.454 |
| forest_balanced | 0.444 |
| persistence ("tomorrow = today") | 0.358 |
| logreg | 0.262 |

![MLflow run comparison](docs/mlflow-compare.png)

## How it works

- Daily weather for one grid point near Lake Kawaguchiko (Open-Meteo historical reanalysis, not a weather station), 2016–2025.
- "Clear" = daily mean cloud cover under 30%. The target is whether *tomorrow* is clear.
- Time-based split: train 2016–2023, test 2024–2025, no shuffling.
- Every model is tracked in MLflow; `results.py` reads the runs back out into `results.csv`.

Run it:

    pip install -r requirements.txt
    python fetch.py && python train.py && python results.py && python chart.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).
