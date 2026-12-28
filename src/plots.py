"""Figures, confusion matrix and word clouds."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # draw into files, no window needed
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from wordcloud import WordCloud


def confusion_png(actual, predicted, labels, title, path):
    """A table of true topic (rows) against predicted topic (columns)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        actual, predicted, labels=list(labels), ax=ax, cmap="Blues",
        xticks_rotation=45, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)             # free the memory


def wordclouds(train, labels, folder, max_words, seed):
    """One picture per topic, where frequent words are drawn larger."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for label in labels:
        text = " ".join(train.loc[train["label"] == label, "text"])
        cloud = WordCloud(width=800, height=400, background_color="white",
                          max_words=max_words, random_state=seed,
                          collocations=False).generate(text)
        cloud.to_file(str(folder / f"wordcloud_{label}.png"))
