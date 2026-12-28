"""Small helpers shared by all stages."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


def set_seed(seed):
    """Fix the random generators so that two runs give the same result."""
    random.seed(seed)          # Python's own random module
    np.random.seed(seed)       # NumPy, used by scikit-learn


def write_json(path, content):
    """Save a dictionary as a readable JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)   # create the folder if needed
    path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_split(cfg, profile, split):
    """Read data/prepared/<profile>/<split>.csv, where split is train or test."""
    path = Path(cfg.paths.prepared) / profile / f"{split}.csv"
    # keep_default_na=False keeps an empty cleaned text as "" instead of "missing"
    return pd.read_csv(path, keep_default_na=False)
