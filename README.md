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

## Common commands

    dvc dag                                         # graph of the stages
    dvc metrics show                                # scores of the current models
    dvc metrics diff data-v1                        # compare with data version 1
    dvc plots show                                  # confusion matrices (HTML)
    dvc exp show -A                                 # table of all experiments
    python scripts/run_experiments.py               # rerun all experiments
    python src/train.py model=logreg model.C=2      # one manual run
    python src/train.py --multirun model=logreg model.C=0.5,2,10   # sweep

Manual runs read the data already prepared by `dvc repro`. They record to
MLflow and save the model in `outputs/` or `multirun/`, never in `models/`.
To change preprocessing or TF-IDF, use `dvc exp run -S`.

## How Hydra and DVC are connected

Each script reads its settings through Hydra from `conf/`. In `dvc.yaml` each
stage lists the same YAML files (or keys) under `params`. DVC records their
values in `dvc.lock` and reruns a stage only when one of them changes. For
example, changing `conf/model/lstm.yaml` reruns `train@lstm`, `evaluate` and,
if the metrics change, `quality_gate`.

## Data versions

| Git tag  | Content                                   |
|----------|-------------------------------------------|
| data-v1  | original data, 2225 rows (also `baseline`) |
| data-v2  | duplicated texts removed, 2126 rows        |

    git checkout data-v1 && dvc checkout     # go back to version 1
    git checkout main && dvc checkout        # return

## Trace a run back to its code and data

Every run has the tags `git_commit`, `git_dirty` and `data_md5`.

    git checkout <git_commit>
    dvc pull            # or dvc checkout
    dvc repro --force

`data_md5` equals the `md5` field of `data/raw/bbc-text.csv.dvc` at that commit.
If `git_dirty` is true the run used uncommitted changes (for instance an
experiment); its exact settings are in the run artifact folder `hydra/`.

## BERT

Run once outside the pipeline with `src/train_bert.py`.It was run on Google Colab on data version 2 and reached 96.99% test accuracy and 96.96% macro F1. Its scores are recorded in MLflow, and the confusion matrix is in `docs/confusion_bert.png`. The BERT model itself is not stored.

## Layout

    conf/      all settings          src/       pipeline code
    data/      data (not in Git)     scripts/   experiment runner
    docs/      guide and results     legacy/    the provided scripts
    reports/   metrics and figures   dvc.yaml   the pipeline
