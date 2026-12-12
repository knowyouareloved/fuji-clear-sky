import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["fuji-clear-sky"],
                          order_by=["start_time DESC"])
table = (runs.drop_duplicates("tags.mlflow.runName")      # latest run of each
         [["tags.mlflow.runName", "metrics.f1_test"]]
         .rename(columns={"tags.mlflow.runName": "run", "metrics.f1_test": "f1_test"})
         .dropna(subset=["f1_test"])   # skip runs with no test score
         .sort_values("f1_test", ascending=False)
         .round(3))
table.to_csv("results.csv", index=False)
print(table)
