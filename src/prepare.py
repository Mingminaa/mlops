"""Stage 2. Clean the text and split it into a train set and a test set."""
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import train_test_split

from common import set_seed, write_json
from text import build_cleaner


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    set_seed(cfg.seed)
    df = pd.read_csv(cfg.data.raw, encoding="utf-8")
    clean = build_cleaner(cfg.preprocessing)
    data = pd.DataFrame({
        "text": df[cfg.data.text_column].map(clean),   # cleaned article
        "label": df[cfg.data.label_column],            # its topic
    })
    # The test set is put aside and never used during training.
    # The same seed gives the same split for every preprocessing profile.
    train, test = train_test_split(data, test_size=cfg.test_size, random_state=cfg.seed)

    out = Path(cfg.paths.prepared) / cfg.preprocessing.name
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    # Record which rules produced these files, so training can log them.
    write_json(out / "info.json", {
        "method": cfg.preprocessing.method,
        "remove_stopwords": cfg.preprocessing.remove_stopwords,
        "keep_digits": cfg.preprocessing.keep_digits,
        "min_word_length": cfg.preprocessing.min_word_length,
        "keep_words": OmegaConf.to_container(cfg.preprocessing.keep_words),
        "seed": cfg.seed, "test_size": cfg.test_size,
        "train_rows": len(train), "test_rows": len(test),
    })
    print(f"{out}: {len(train)} train, {len(test)} test")


if __name__ == "__main__":
    main()
