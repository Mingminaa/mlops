"""Small helpers shared by all stages."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


def set_seed(seed):
    random.seed(seed)          
    np.random.seed(seed)       


def write_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)   
    path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_split(cfg, profile, split):
    path = Path(cfg.paths.prepared) / profile / f"{split}.csv"
    return pd.read_csv(path, keep_default_na=False)
