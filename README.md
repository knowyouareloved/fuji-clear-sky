# fuji-clear-sky

[![tests](https://github.com/knowyouareloved/fuji-clear-sky/actions/workflows/test.yml/badge.svg)](https://github.com/knowyouareloved/fuji-clear-sky/actions/workflows/test.yml)

Can I predict tomorrow's clear-sky days at Lake Kawaguchiko (Fuji) from today's weather?

![Clear days by month](docs/clear_by_month.png)

## What I found

1. Winter offers the best conditions for viewing Mount Fuji. Around 43% of January days are clear, compared with only about 4% in June and September. This seasonal difference is likely related to the rainy season (梅雨) in June and increased rainfall and typhoon activity in September.
2. A standard logistic regression performed worse than a simple persistence baseline. Predicting that tomorrow's weather will be the same as today's achieved an F1 score of 0.358, compared with just 0.262 for logistic regression. Because clear days are relatively rare (roughly one in five days), the model learned to predict them too infrequently. Applying class weights addressed this imbalance, raising the F1 score to 0.459 and outperforming the baseline by approximately 0.10.
3. More complex models offered no meaningful improvement. Random forest achieved an F1 score of 0.444, while encoding the month as a cyclical variable achieved 0.454. Neither outperformed the simpler class-weighted logistic regression. Given that the evaluation covers only two test years, these small differences may simply reflect random variation rather than genuine improvements. Therefore, the simpler balanced logistic regression is the most sensible model to retain.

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

## Live forecast

Every evening a GitHub Action runs `predict.py` and saves tomorrow's clear-sky score to [`predictions/`](predictions/). The score comes from a class-balanced model, so it runs high; it is not a calibrated probability.
