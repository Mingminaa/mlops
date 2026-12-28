"""Stage 4. Train ONE model, chosen with model=..., and record it in MLflow."""
import json
from pathlib import Path

import hydra
import joblib
import mlflow
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from common import load_split, read_json, set_seed, write_json
from features import build_vectorizers
from model_io import predict
from plots import confusion_png, wordclouds
from tracking import run_tags, setup_mlflow


def train_sklearn(cfg, train, model_dir):
    """Train Logistic Regression or Naive Bayes. Return extra metrics."""
    params = cfg.model
    if params.name == "logreg":
        classifier = LogisticRegression(C=params.C, max_iter=params.max_iter,
                                        random_state=cfg.seed)
    elif params.name == "naive_bayes":
        classifier = MultinomialNB(alpha=params.alpha)
    else:
        raise ValueError(f"Unknown model: {params.name}")

    features = Path(cfg.paths.features)
    classifier.fit(sparse.load_npz(features / "x_train.npz"), train["label"])

    # Cross validation: train on 4/5 of the train set, score on the last 1/5,
    # five times. It helps to choose settings without looking at the test set.
    counter, tfidf = build_vectorizers(read_json(features / "info.json"))
    fresh = Pipeline([("counter", counter), ("tfidf", tfidf), ("model", classifier)])
    scores = cross_val_score(fresh, train["text"], train["label"], cv=cfg.cv_folds)

    # Save vectorizer and classifier together, so the model accepts text.
    pipeline = Pipeline([("counter", joblib.load(features / "counter.joblib")),
                         ("tfidf", joblib.load(features / "tfidf.joblib")),
                         ("model", classifier)])
    joblib.dump(pipeline, model_dir / "model.joblib", compress=3)
    return {"cv_accuracy_mean": float(scores.mean()), "cv_accuracy_std": float(scores.std())}


def train_keras(cfg, train, model_dir):
    """Train the LSTM. Return extra metrics."""
    from lstm import train_lstm          # imported here because it is slow to load
    labels = list(cfg.data.labels)
    params = OmegaConf.to_container(cfg.model)
    targets = train["label"].map(labels.index).to_numpy()     # topic name to number
    model, vocabulary, history = train_lstm(
        train["text"].to_numpy(), targets, len(labels), params, cfg.seed)
    model.save(model_dir / "model.keras")
    write_json(model_dir / "vocabulary.json",
               {"vocabulary": vocabulary, "max_len": cfg.model.max_len})
    for name, values in history.items():          # one curve per quantity in MLflow
        for epoch, value in enumerate(values, start=1):
            mlflow.log_metric(f"epoch_{name}", value, step=epoch)
    return {"val_accuracy": float(max(history["val_accuracy"])),
            "epochs_run": len(history["loss"])}


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    set_seed(cfg.seed)
    labels = list(cfg.data.labels)
    name = cfg.model.name
    run_dir = Path(HydraConfig.get().runtime.output_dir)      # folder made by Hydra
    # Inside the DVC pipeline the model goes to models/, otherwise to the run folder.
    base = Path(cfg.paths.models) if cfg.save_to_pipeline else run_dir / "model"
    model_dir = base / name
    model_dir.mkdir(parents=True, exist_ok=True)

    profile = cfg.model.data
    train = load_split(cfg, profile, "train")
    test = load_split(cfg, profile, "test")

    setup_mlflow(cfg)
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({**run_tags(cfg), "model": name})

        # Parameters. Preprocessing and TF-IDF are read from the files that the
        # earlier stages wrote, so MLflow records what was really used.
        params = {f"model.{k}": v for k, v in OmegaConf.to_container(cfg.model).items()}
        prep = read_json(Path(cfg.paths.prepared) / profile / "info.json")
        params.update({f"preprocessing.{k}": v for k, v in prep.items() if k != "keep_words"})
        if cfg.model.type == "sklearn":
            tfidf = read_json(Path(cfg.paths.features) / "info.json")
            params.update({f"features.{k}": v for k, v in tfidf.items()})
        params.update({"seed": cfg.seed, "test_size": cfg.test_size})
        mlflow.log_params(params)

        trainer = train_sklearn if cfg.model.type == "sklearn" else train_keras
        metrics = trainer(cfg, train, model_dir)

        predicted = predict(model_dir, test["text"], labels)
        metrics["accuracy"] = float(accuracy_score(test["label"], predicted))
        metrics["macro_f1"] = float(f1_score(test["label"], predicted, average="macro"))
        mlflow.log_metrics(metrics)

        # Artifacts are files attached to the run.
        confusion_png(test["label"], predicted, labels, name, run_dir / "confusion_matrix.png")
        wordclouds(train, labels, run_dir / "wordclouds", cfg.wordcloud.max_words, cfg.seed)
        report = classification_report(test["label"], predicted, output_dict=True)
        (run_dir / "classification_report.json").write_text(json.dumps(report, indent=2))
        mlflow.log_artifact(str(run_dir / "confusion_matrix.png"))
        mlflow.log_artifact(str(run_dir / "classification_report.json"))
        mlflow.log_artifacts(str(run_dir / "wordclouds"), "wordclouds")
        mlflow.log_artifacts(str(run_dir / ".hydra"), "hydra")   # resolved configuration
        mlflow.log_artifacts(str(model_dir), "model")
        print(f"{name}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
