"""Fine tune BERT with ktrain. Needs its own Python 3.10 environment (see the guide).

Usage: python scripts/train_bert_ktrain.py                  (bert-base-uncased, use a GPU)
       python scripts/train_bert_ktrain.py FOLDER --quick   (tiny run to check the code)
"""
import os
import sys

os.environ["MPLBACKEND"] = "Agg"            # Colab's notebook drawing mode fails in scripts

import ktrain
import pandas as pd
from ktrain import text
from sklearn.model_selection import train_test_split

from result_utils import DATA, LABELS, save

quick = "--quick" in sys.argv
arguments = [a for a in sys.argv[1:] if a != "--quick"]
CHECKPOINT = arguments[0] if arguments else "bert-base-uncased"
MAX_LEN, BATCH, EPOCHS, LEARNING_RATE, SEED = 512, 6, 3, 2e-5, 42

df = pd.read_csv(DATA)                      # BERT reads the original text
if quick:
    df, MAX_LEN, EPOCHS = df.head(60), 32, 1
# same split as the pipeline, so the same test articles
train, test = train_test_split(df, test_size=0.25, random_state=SEED)

# ktrain wraps the BERT model and turns text into BERT tokens
transformer = text.Transformer(CHECKPOINT, maxlen=MAX_LEN, class_names=LABELS)
train_data = transformer.preprocess_train(train["text"].tolist(), train["category"].tolist())
test_data = transformer.preprocess_test(test["text"].tolist(), test["category"].tolist())
learner = ktrain.get_learner(transformer.get_classifier(), train_data=train_data,
                             val_data=test_data, batch_size=BATCH)

# one cycle policy: the learning rate rises and then falls during training
learner.fit_onecycle(LEARNING_RATE, EPOCHS)

predictor = ktrain.get_predictor(learner.model, preproc=transformer)
predicted = predictor.predict(test["text"].tolist())      # topic names
save("bert_ktrain_quick" if quick else "bert_ktrain",
     {"checkpoint": os.path.basename(CHECKPOINT), "max_len": MAX_LEN, "batch_size": BATCH,
      "epochs": EPOCHS, "learning_rate": LEARNING_RATE},
     test["category"].tolist(), predicted)
