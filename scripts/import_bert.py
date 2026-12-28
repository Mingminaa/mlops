import mlflow

source = mlflow.MlflowClient("sqlite:///bert.db")            
experiment = source.get_experiment_by_name("bbc-document-classification")
run = source.search_runs([experiment.experiment_id])[0]      

mlflow.set_tracking_uri("http://127.0.0.1:5000")             
mlflow.set_experiment("bbc-document-classification")
with mlflow.start_run(run_name="bert"):
    mlflow.set_tags({k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")})
    mlflow.log_params(run.data.params)                       
    mlflow.log_metrics(run.data.metrics)                     
    mlflow.log_artifact("confusion_bert.png")                