"""Load a saved model and predict topics. Used by train and evaluate."""
from pathlib import Path

import joblib

from common import read_json


def predict(model_dir, texts, labels):
    """Return one topic name per cleaned text."""
    model_dir = Path(model_dir)
    if (model_dir / "model.joblib").exists():                 # scikit-learn model
        return list(joblib.load(model_dir / "model.joblib").predict(texts))
    import keras
    from lstm import encode
    saved = read_json(model_dir / "vocabulary.json")
    model = keras.models.load_model(model_dir / "model.keras")
    probabilities = model.predict(
        encode(texts, saved["vocabulary"], saved["max_len"]), verbose=0)
    return [labels[i] for i in probabilities.argmax(axis=1)]  # most probable topic
