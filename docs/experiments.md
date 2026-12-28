# Experiments (data version 2, test set of 532 articles)

Each line is one `dvc exp run`. Only the setting shown differs from the starting
configuration (logreg C=2, naive Bayes alpha=1, LSTM units=64 and learning rate
0.002, lemmatisation, unigrams and bigrams). Settings were chosen with the cross
validation score (classical models) or the validation score (LSTM).

| Experiment | Model | CV or validation accuracy | Test accuracy | Test macro F1 |
|---|---|---|---|---|
| starting point | logreg | 0.9736 | 0.9812 | 0.9802 |
| logreg-c05 | logreg | 0.9598 | 0.9756 | 0.9749 |
| logreg-c10 | logreg | **0.9762** | 0.9868 | 0.9862 |
| starting point | naive Bayes | 0.9354 | 0.9417 | 0.9382 |
| nb-alpha01 | naive Bayes | **0.9674** | 0.9793 | 0.9783 |
| nb-alpha05 | naive Bayes | 0.9479 | 0.9662 | 0.9643 |
| prep-stem | logreg | 0.9718 | 0.9793 | 0.9784 |
| prep-stem | naive Bayes | 0.9366 | 0.9474 | 0.9444 |
| prep-none | logreg | 0.9736 | 0.9831 | 0.9820 |
| prep-none | naive Bayes | 0.9291 | 0.9455 | 0.9428 |
| tfidf-unigram | logreg | 0.9736 | 0.9850 | 0.9842 |
| tfidf-unigram | naive Bayes | 0.9479 | 0.9643 | 0.9626 |
| starting point | LSTM | 0.9708 | 0.9323 | 0.9306 |
| lstm-units32 | LSTM | **0.9875** | 0.9586 | 0.9591 |
| lstm-lr001 | LSTM | 0.9833 | 0.9511 | 0.9495 |

## Data versions

| Model | Version 1 (2225 rows) | Version 2 (2126 rows) | Reference |
|---|---|---|---|
| logreg, C=2 | 0.9659 | 0.9812 | 0.9658 |
| naive Bayes, alpha=1 | 0.9497 | 0.9417 | 0.9497 |
| LSTM, units=64 | 0.9461 | 0.9323 | 0.9922 |

The two versions have different test sets, so these differences are not a pure
measure of the effect of duplicates.

## Final configuration

| Model | Test accuracy | Test macro F1 |
|---|---|---|
| logreg (C=10) | 0.9868 | 0.9862 |
| naive Bayes (alpha=0.1) | 0.9793 | 0.9783 |
| LSTM (units=32) | 0.9586 | 0.9591 |

## Why the LSTM is below the 0.9922 reference

It is deliberately smaller so that it trains on one CPU core. In addition,
`legacy/Main_DL.py` used the test set for early stopping and for choosing the
saved model, which tends to inflate a test score. That script also cannot run as
written on this data (see below). `conf/model/lstm_reference.yaml` holds the
original hyperparameters; it has not been run.

## Problems found in the provided scripts

1. `Main_DL.py` compares labels with `Sport`, `Business` and so on, while the
   data uses lower case, so no article receives a label.
2. `Main_DL.py` uses the test set as validation set.
3. `Main_DL.py` builds its vocabulary on all articles, including the test ones.
4. `Main_ML.py` computes the columns `alphabatic` and `without-link` and never
   uses them.
5. Both scripts overwrite `bbc-text.csv` in the current folder.
