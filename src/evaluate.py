"""Stage 5. Score every pipeline model on the test set."""
from pathlib import Path

import hydra
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common import load_split, write_json
from model_io import predict
from plots import confusion_png, wordclouds

# Model name and the prepared dataset it reads.
MODELS = {"logreg": "classic", "naive_bayes": "classic", "lstm": "lstm"}


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    labels = list(cfg.data.labels)
    reports = Path(cfg.paths.reports)
    (reports / "predictions").mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(cfg.data.raw)
    metrics, errors = {}, []
    for name, profile in MODELS.items():
        test = load_split(cfg, profile, "test")
        predicted = predict(Path(cfg.paths.models) / name, test["text"], labels)
        metrics[name] = {
            "accuracy": round(float(accuracy_score(test["label"], predicted)), 6),
            "macro_f1": round(float(f1_score(test["label"], predicted, average="macro")), 6),
        }
        table = pd.DataFrame({"actual": test["label"], "predicted": predicted})
        table.to_csv(reports / "predictions" / f"{name}.csv", index=False)
        confusion_png(test["label"], predicted, labels, name,
                      reports / "figures" / f"confusion_{name}.png")
        for position, (actual, guess) in enumerate(zip(test["label"], predicted)):
            if actual != guess:
                errors.append({"model": name, "test_row": position, "actual": actual,
                               "predicted": guess,
                               "cleaned_text_start": test["text"].iloc[position][:300]})
    metrics["best_accuracy"] = max(m["accuracy"] for m in metrics.values())
    write_json(reports / "metrics.json", metrics)
    pd.DataFrame(errors, columns=["model", "test_row", "actual", "predicted",
                                  "cleaned_text_start"]).to_csv(reports / "errors.csv", index=False)
    wordclouds(load_split(cfg, "classic", "train"), labels, reports / "figures",
               cfg.wordcloud.max_words, cfg.seed)
    print(metrics, f"({len(raw)} raw rows)")


if __name__ == "__main__":
    main()
