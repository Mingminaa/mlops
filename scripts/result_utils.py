"""Save the result of a training run made outside the pipeline (for example on Colab)."""
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw into files, no window needed
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

LABELS = ["business", "entertainment", "politics", "sport", "tech"]
DATA = Path("data/raw/bbc-text.csv")


def git_commit():
    """Return the current Git commit, or "unknown" without a repository."""
    done = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def save(name, params, actual, predicted, files=()):
    """Write results/<name>.json and a confusion matrix picture."""
    out = Path("results")
    out.mkdir(exist_ok=True)
    picture = out / f"{name}_confusion.png"
    ConfusionMatrixDisplay.from_predictions(actual, predicted, labels=LABELS,
                                            cmap="Blues", xticks_rotation=45)
    plt.title(name)
    plt.tight_layout()
    plt.savefig(picture, dpi=120)
    result = {
        "name": name,
        "params": params,
        "metrics": {"accuracy": float(accuracy_score(actual, predicted)),
                    "macro_f1": float(f1_score(actual, predicted, average="macro"))},
        # tags let you trace the run back to its code and data
        "tags": {"model": name, "git_commit": git_commit(),
                 "data_md5": hashlib.md5(DATA.read_bytes()).hexdigest()},
        "files": [str(picture), *map(str, files)],
    }
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(result["metrics"])
