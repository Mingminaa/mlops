"""MLflow setup and the link between a run, its code and its data."""
import hashlib
import os
import subprocess
import urllib.request
from pathlib import Path

import mlflow
import yaml


def setup_mlflow(cfg):
    """Use the MLflow server if it answers, otherwise a local database file."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", cfg.mlflow.tracking_uri)
    if uri.startswith("http"):
        try:
            urllib.request.urlopen(f"{uri}/health", timeout=cfg.mlflow.timeout_seconds)
        except OSError:
            print(f"MLflow server {uri} not reachable, using {cfg.mlflow.fallback_uri}")
            uri = cfg.mlflow.fallback_uri
    # Some MLflow versions also read this variable, so keep it consistent.
    os.environ["MLFLOW_TRACKING_URI"] = uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.mlflow.experiment)
    return uri


def _git(*args):
    """Run a git command and return its text, or None if it fails."""
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_tags(cfg):
    """Tags that let anyone find the exact code and data of a run."""
    # "dirty" means that code or settings were changed but not committed.
    changes = _git("status", "--porcelain", "--", "src", "conf", "dvc.yaml", cfg.data.dvc_file)
    dvc_file = Path(cfg.data.dvc_file)
    recorded = (yaml.safe_load(dvc_file.read_text())["outs"][0]["md5"]
                if dvc_file.exists() else "untracked")
    actual = hashlib.md5(Path(cfg.data.raw).read_bytes()).hexdigest()
    return {
        "git_commit": _git("rev-parse", "HEAD") or "unknown",
        "git_dirty": str(bool(changes)).lower(),
        "data_md5": recorded,                                   # from the .dvc file
        "data_matches_dvc_file": str(recorded == actual).lower(),
    }
