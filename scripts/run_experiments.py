"""Run every experiment of the project with `dvc exp run`.

Each experiment changes one setting with -S, reruns only the stages concerned,
logs the runs in MLflow, and then puts the workspace back.
Usage: python scripts/run_experiments.py            (all experiments)
       python scripts/run_experiments.py logreg-c10 (only the named ones)
"""
import subprocess
import sys

EXPERIMENTS = {
    # name: parameter changes, written as file:key=value
    "logreg-c05": ["conf/model/logreg.yaml:C=0.5"],
    "logreg-c2": ["conf/model/logreg.yaml:C=2.0"],            # older value
    "nb-alpha1": ["conf/model/naive_bayes.yaml:alpha=1.0"],   # older value
    "nb-alpha05": ["conf/model/naive_bayes.yaml:alpha=0.5"],
    "prep-stem": ["conf/preprocessing/classic.yaml:method=stem"],
    "prep-none": ["conf/preprocessing/classic.yaml:method=none"],
    "tfidf-unigram": ["conf/features/tfidf.yaml:ngram_max=1"],
    "lstm-units64": ["conf/model/lstm.yaml:units=64"],        # larger LSTM
    "lstm-lr001": ["conf/model/lstm.yaml:learning_rate=0.001"],
}


def run(*command):
    print("$", " ".join(command), flush=True)
    subprocess.run(command, check=True)      # stop at the first failure


# Restoring the workspace would erase uncommitted work, so refuse to start then.
if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                  capture_output=True, text=True, check=True).stdout.strip():
    sys.exit("Commit your changes first.")

for name in sys.argv[1:] or EXPERIMENTS:
    changes = [part for change in EXPERIMENTS[name] for part in ("-S", change)]
    try:
        run("dvc", "exp", "run", "--name", name, *changes)
    finally:
        run("git", "restore", "--staged", "--worktree", ".")   # undo conf, dvc.lock, reports
        run("dvc", "checkout", "--quiet")     # restore data and models
