"""The LSTM of legacy/Main_DL.py with its original settings.

Differences from the original: the label bug is fixed, and the code is written
for Keras 3. Like the original, it uses the TEST set to choose the best epoch,
so its score is optimistic.

Usage: python scripts/train_lstm_original.py           (full run, use a GPU)
       python scripts/train_lstm_original.py --quick   (tiny run to check the code)
"""
import sys
from pathlib import Path

import keras
import pandas as pd
from keras import layers
from omegaconf import OmegaConf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer

sys.path.insert(0, "src")                   # reuse the project's text cleaning
from result_utils import DATA, LABELS, save          # noqa: E402
from text import build_cleaner                       # noqa: E402

# The values written in Main_DL.py
VOCABULARY, MAX_LEN, EMB_DIM, UNITS = 15000, 768, 256, 300
EPOCHS, BATCH, SEED = 25, 50, 42
quick = "--quick" in sys.argv

keras.utils.set_random_seed(SEED)           # same random choices on every run
df = pd.read_csv(DATA)
if quick:                                   # few short articles, one epoch
    df, MAX_LEN, UNITS, EPOCHS = df.head(200), 50, 8, 1

clean = build_cleaner(OmegaConf.load("conf/preprocessing/lstm.yaml"))
texts = df["text"].map(clean)               # remove stop words and stem

tokenizer = Tokenizer(num_words=VOCABULARY)
tokenizer.fit_on_texts(texts)               # number the words (all articles, as original)
x = keras.utils.pad_sequences(tokenizer.texts_to_sequences(texts), maxlen=MAX_LEN)
y = keras.utils.to_categorical(df["category"].map(LABELS.index), num_classes=5)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=SEED)

model = keras.Sequential([
    layers.Input((MAX_LEN,)),
    layers.Embedding(VOCABULARY, EMB_DIM),            # word number to vector
    layers.SpatialDropout1D(0.8),
    layers.Bidirectional(layers.LSTM(UNITS, dropout=0.5, recurrent_dropout=0.5)),  # 1 layer
    layers.Dropout(0.5),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(5, activation="softmax"),            # one probability per topic
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

model.fit(x_train, y_train, epochs=EPOCHS, batch_size=BATCH,
          validation_data=(x_test, y_test), callbacks=[
              # stop after 10 epochs without progress and keep the best weights
              keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                            patience=10, restore_best_weights=True),
              # make the learning rate 10 times smaller when the loss stalls
              keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=5),
          ])

predicted = model.predict(x_test).argmax(axis=1)      # most probable topic
Path("results").mkdir(exist_ok=True)
name = "lstm_original_quick" if quick else "lstm_original"
model.save(f"results/{name}.keras")
save(name,
     {"vocabulary": VOCABULARY, "max_len": MAX_LEN, "emb_dim": EMB_DIM, "units": UNITS,
      "epochs": EPOCHS, "batch_size": BATCH, "validation": "test set, as original"},
     [LABELS[i] for i in y_test.argmax(axis=1)], [LABELS[i] for i in predicted],
     files=[f"results/{name}.keras"])
