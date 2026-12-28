"""Fast checks of the building blocks. Run with: pytest"""
import sys
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))          # let Python find our modules

from features import build_vectorizers          # noqa: E402
from text import build_cleaner                  # noqa: E402


def load(name):
    return OmegaConf.load(ROOT / "conf" / name)


def test_classic_cleaning_removes_stopwords_and_lemmatizes():
    clean = build_cleaner(load("preprocessing/classic.yaml"))
    assert clean("The Companies are GROWING!") == "company growing"


def test_lstm_cleaning_stems_and_drops_digits():
    clean = build_cleaner(load("preprocessing/lstm.yaml"))
    assert clean("Running in 2005") == "run"


def test_tfidf_builds_single_words_and_pairs():
    counter, _ = build_vectorizers(OmegaConf.to_container(load("features/tfidf.yaml")))
    counter.fit(["stock market falls"])
    assert {"stock", "stock market"} <= set(counter.get_feature_names_out())
