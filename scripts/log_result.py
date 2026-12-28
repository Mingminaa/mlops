"""Copy a saved result into MLflow. Usage: python scripts/log_result.py results/<name>.json"""
import json
import sys
from pathlib import Path

import mlflow

result = json.loads(Path(sys.argv[1]).read_text())              # read the saved result
mlflow.set_tracking_uri("http://127.0.0.1:5000")                # the local server
mlflow.set_experiment("bbc-document-classification")
with mlflow.start_run(run_name=result["name"]):                 # one new run
    mlflow.set_tags(result["tags"])                             # commit and data hash
    mlflow.log_params(result["params"])                         # settings
    mlflow.log_metrics(result["metrics"])                       # scores
    for file in result["files"]:                                # picture and model
        path = Path(file.replace("\\", "/"))
        if path.exists():
            mlflow.log_artifact(str(path))
        else:
            print("missing file, not logged:", path)
    for cloud in Path("reports/figures").glob("wordcloud_*.png"):
        mlflow.log_artifact(str(cloud), "wordclouds")
print("logged", result["name"])
