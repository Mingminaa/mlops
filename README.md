# MLOps chain for BBC news classification

Classifies news articles into business, entertainment, politics, sport or tech.
Git versions the code, Hydra holds the settings, DVC versions the data and runs
the pipeline, MLflow records the runs and Pandera checks the data.

## Rebuild everything

Requirements: Python 3.12, Git, and internet access on the first run (NLTK word lists).

1. Clone the repository and install the environment

       git clone <repository> mlops-doc-classification
       cd mlops-doc-classification
       python -m venv venv
       source venv/bin/activate          # Windows: venv\Scripts\activate
       pip install -r requirements.txt

2. Start MLflow in a second terminal (optional; without it, `mlflow.db` is used)

       mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db

3. Restore the data. Unzip `dvc-remote.zip` anywhere, then

       dvc remote add --local -f -d storage /full/path/to/dvc-remote
       dvc pull

4. Rebuild the models

       dvc repro

After `dvc pull` the outputs already match, so `dvc repro` reports that nothing
changed. To train again and record new MLflow runs, use `dvc repro --force`.


## BERT

Run once outside the pipeline with `src/train_bert.py`.It was run on Google Colab on data version 2 and reached 96.99% test accuracy and 96.96% macro F1. Its scores are recorded in MLflow, and the confusion matrix is in `docs/confusion_bert.png`. The BERT model itself is not stored.

## Layout

    conf/      all settings          src/       pipeline code
    data/      data (not in Git)     scripts/   experiment runner
    docs/      guide and results     legacy/    the provided scripts
    reports/   metrics and figures   dvc.yaml   the pipeline
