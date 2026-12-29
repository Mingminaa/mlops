"""Run every experiment of the project with `dvc exp run`."""
import subprocess
import sys

EXPERIMENTS = {
    "logreg-c05": ["conf/model/logreg.yaml:C=0.5"],
    "logreg-c2": ["conf/model/logreg.yaml:C=2.0"],            
    "nb-alpha1": ["conf/model/naive_bayes.yaml:alpha=1.0"],   
    "nb-alpha05": ["conf/model/naive_bayes.yaml:alpha=0.5"],
    "prep-stem": ["conf/preprocessing/classic.yaml:method=stem"],
    "prep-none": ["conf/preprocessing/classic.yaml:method=none"],
    "tfidf-unigram": ["conf/features/tfidf.yaml:ngram_max=1"],
    "lstm-units64": ["conf/model/lstm.yaml:units=64"],        
    "lstm-lr001": ["conf/model/lstm.yaml:learning_rate=0.001"],
}


def run(*command):
    print("$", " ".join(command), flush=True)
    subprocess.run(command, check=True)      #stop at the first failure


#restoring the workspace would overwrite uncommitted changes.
if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                  capture_output=True, text=True, check=True).stdout.strip():
    sys.exit("Commit your changes first.")

for name in sys.argv[1:] or EXPERIMENTS:
    changes = [part for change in EXPERIMENTS[name] for part in ("-S", change)]
    try:
        run("dvc", "exp", "run", "--name", name, *changes)
    finally:
        run("git", "restore", "--staged", "--worktree", ".")   #undo conf, dvc.lock, reports
        run("dvc", "checkout", "--quiet")     #restore data and models
