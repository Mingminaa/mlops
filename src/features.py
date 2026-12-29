"""Turn cleaned text into TF-IDF numbers (classical models only)."""
from pathlib import Path

import hydra
import joblib
from omegaconf import OmegaConf
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from common import load_split, write_json


def build_vectorizers(features):
    """Create the two objects that compute TF-IDF, from a settings dictionary."""
    counter = CountVectorizer(                      #first, count the words
        ngram_range=(features["ngram_min"], features["ngram_max"]),
        min_df=features["min_df"], max_features=features["max_features"])
    tfidf = TfidfTransformer(                       #second, weigh the counts
        sublinear_tf=features["sublinear_tf"], norm=features["norm"])
    return counter, tfidf


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    train = load_split(cfg, "classic", "train")
    test = load_split(cfg, "classic", "test")
    settings = OmegaConf.to_container(cfg.features)
    counter, tfidf = build_vectorizers(settings)

    #fit_transform learns the vocabulary from the training data, so we only apply it to the training set.
    x_train = tfidf.fit_transform(counter.fit_transform(train["text"]))
    #transform only applies it, so the test set stays unseen.
    x_test = tfidf.transform(counter.transform(test["text"]))

    out = Path(cfg.paths.features)
    out.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out / "x_train.npz", x_train)   #keeps only non zero values
    sparse.save_npz(out / "x_test.npz", x_test)
    joblib.dump(counter, out / "counter.joblib")
    joblib.dump(tfidf, out / "tfidf.joblib")
    write_json(out / "info.json", {**settings, "n_features": x_train.shape[1]})
    print("TF-IDF shapes", x_train.shape, x_test.shape)


if __name__ == "__main__":
    main()
