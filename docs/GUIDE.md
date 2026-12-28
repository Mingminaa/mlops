# Beginner guide

## 1. The problem

You have two scripts that train models to guess the topic of a news article.
They run on one laptop. Nobody can say which settings or which data produced a
given score. **MLOps** (machine learning operations) is the set of habits and
tools that makes such work repeatable, traceable and safe to change.

Imagine a cooking laboratory. The recipe book is the code. The quantities are
the configuration. The ingredients are the data. The lab notebook records every
attempt. MLOps keeps all four in order.

## 2. The tools

| Tool | What it is | Purpose here | Kitchen picture |
|---|---|---|---|
| Git | history of text files | remembers every version of code and settings | dated editions of the recipe book |
| Hydra | settings manager | all numbers live in `conf/`, changeable from the command line | the quantity sheet |
| DVC | Git for large files, plus a task runner | versions data and models and reruns only what changed | labelled storage room and work order |
| MLflow | experiment diary with a web page | records settings, scores and files of each training | the lab notebook |
| Pandera | data rule checker | stops the pipeline on bad data | ingredient inspection |

Git cannot comfortably hold large data. DVC therefore stores the data elsewhere
and gives Git a small **pointer file** (`.dvc`) containing a **hash**. A hash is
a fingerprint of a file. If one character changes, the fingerprint changes.

## 3. Words used in the project

* **Train set and test set.** The model learns from the first. The second is
  hidden until the end, like an exam.
* **Validation set and cross validation.** Practice exams taken from the train
  set, used to choose settings.
* **Hyperparameter.** A setting chosen by a person before training, such as `C`.
* **Accuracy.** Share of correct answers. **Macro F1.** A score that gives each
  topic the same importance.
* **TF-IDF.** Turns text into numbers. Frequent words that are rare elsewhere
  weigh more.
* **Logistic Regression and Naive Bayes.** Two simple and fast classifiers.
* **LSTM.** A small neural network that reads words in order.
* **Lemmatisation and stemming.** Two ways to reduce words to a base form.

## 4. The pipeline

    validate  ->  prepare  ->  features  ->  train  ->  evaluate  ->  quality_gate

| Stage | File | Reads | Writes |
|---|---|---|---|
| validate | `src/validate.py` | raw CSV | a validation report |
| prepare | `src/prepare.py` | raw CSV | cleaned train and test sets (two styles) |
| features | `src/features.py` | cleaned text | TF-IDF numbers |
| train | `src/train.py` | the above | one model per algorithm |
| evaluate | `src/evaluate.py` | models and test set | scores, confusion matrices, word clouds |
| quality_gate | `src/quality_gate.py` | scores | pass or fail |

A **confusion matrix** is a table showing which topics are mistaken for which.

Every source file carries comments beside the lines that need explanation.
Read them in the order of the table above.

## 5. Reading `dvc.yaml`

    train:                       name of the stage
      foreach:                   repeat the stage for each model listed
        logreg: ...
      do:
        cmd: python src/train.py model=${key} save_to_pipeline=true
                                 the command; ${key} becomes logreg, lstm, ...
        deps:                    files watched for changes
        params:                  settings watched for changes
        outs:                    results that DVC stores

`dvc repro` compares the fingerprints of `deps` and `params` with those saved in
`dvc.lock`. Equal fingerprints mean the stage is skipped.

## 6. The heart of `src/train.py`

    @hydra.main(...)                    Hydra loads conf/ and passes it as cfg
    setup_mlflow(cfg)                   connect to the server, or use a local file
    with mlflow.start_run(...):         open a new page in the notebook
        mlflow.set_tags(run_tags(cfg))  write code version and data fingerprint
        mlflow.log_params(params)       write the settings
        trainer(...)                    train the model
        predict(...)                    answer the exam (test set)
        mlflow.log_metrics(metrics)     write the scores
        mlflow.log_artifacts(...)       attach pictures and the model

## 7. Show each requirement yourself

| To show | Do this |
|---|---|
| Graph of stages | `dvc dag` |
| Unchanged stages are skipped | run `dvc repro` twice |
| Only the affected stages rerun | change `alpha` in `conf/model/naive_bayes.yaml`, run `dvc repro`, then `git restore .` and `dvc checkout` |
| Bad data is refused | `echo 'sports,hello' >> data/raw/bbc-text.csv`, run `dvc repro`, read `reports/validation_report.json`, then `dvc checkout data/raw/bbc-text.csv.dvc --force` and `git restore reports` |
| Quality gate can fail | `python src/quality_gate.py quality_gate.min_accuracy=0.999`, then `git restore reports` |
| Restore from the remote | delete `data/raw/bbc-text.csv` and `.dvc/cache`, run `dvc pull` |
| Old data version | `git checkout data-v1`, `dvc checkout`, then `git checkout main`, `dvc checkout` |
| MLflow screenshots | start the server, run `dvc repro --force` and `python scripts/run_experiments.py`, open http://127.0.0.1:5000 |

Commit or restore your changes before switching versions or running experiments.

## 8. Questions a teacher may ask

* **Why both DVC and MLflow?** DVC decides what to rebuild and stores files.
  MLflow records what happened in each run and lets you compare runs.
* **Why is the data not in Git?** Git keeps every old copy forever and is made
  for text code.
* **Why fit TF-IDF on the train set only?** Otherwise the model learns something
  from the exam in advance.
* **Why remove duplicates?** The same article could be in train and test.
* **Why is BERT outside the pipeline?** It needs a GPU and a large download.

## 9. If an experiment is interrupted

`dvc exp run` moves Git away from your branch while it works. If you stop it
half way, run `git status`. If it reports a detached HEAD, first make sure you
have no work of your own to keep, then run `git restore --staged --worktree .`,
`git switch main` and `dvc checkout`.
