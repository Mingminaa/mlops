"""The neural network. Imported only when needed because TensorFlow is heavy."""
from collections import Counter

import keras
import numpy as np
import tensorflow as tf
from keras import layers
from sklearn.model_selection import train_test_split


def encode(texts, vocabulary, max_len):
    """Replace words by numbers. 0 is padding and 1 is an unknown word."""
    rows = [[vocabulary.get(word, 1) for word in text.split()] for text in texts]
    # Every article gets exactly max_len numbers (cut, or filled with zeros).
    return keras.utils.pad_sequences(rows, maxlen=max_len, padding="post", truncating="post")


def train_lstm(texts, targets, n_classes, params, seed):
    """Train the network and return (model, vocabulary, history)."""
    keras.utils.set_random_seed(seed)                # Python, NumPy and TensorFlow
    tf.config.experimental.enable_op_determinism()   # same operations, same result

    # A validation part is cut from the TRAIN set. The original script watched
    # the test set here, which makes the test score too optimistic.
    fit_x, val_x, fit_y, val_y = train_test_split(
        texts, targets, test_size=params["val_size"], random_state=seed, stratify=targets)

    # The vocabulary is built from the training part only.
    counts = Counter(word for text in fit_x for word in text.split())
    frequent = counts.most_common(params["vocab_size"] - 2)   # 2 numbers are reserved
    vocabulary = {word: number for number, (word, _) in enumerate(frequent, start=2)}

    model = keras.Sequential([
        layers.Input((params["max_len"],)),
        # Each word number becomes a vector learned during training.
        layers.Embedding(params["vocab_size"], params["emb_dim"], mask_zero=True),
        layers.SpatialDropout1D(params["spatial_dropout"]),
        # The LSTM reads the article in order, once forwards and once backwards.
        layers.Bidirectional(layers.LSTM(params["units"],
                                         recurrent_dropout=params["recurrent_dropout"])),
        layers.Dropout(params["dropout"]),
        layers.Dense(params["dense_units"], activation="relu"),
        layers.Dropout(params["dropout"]),
        # One probability per topic.
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(params["learning_rate"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        encode(fit_x, vocabulary, params["max_len"]), np.asarray(fit_y),
        validation_data=(encode(val_x, vocabulary, params["max_len"]), np.asarray(val_y)),
        epochs=params["epochs"], batch_size=params["batch_size"], verbose=2,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=params["patience"], restore_best_weights=True)])
    return model, vocabulary, history.history
