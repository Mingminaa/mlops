"""Text cleaning. One function, driven entirely by conf/preprocessing/*.yaml."""
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer


def ensure_nltk_data():
    for name, location in [("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet.zip")]:
        try:
            nltk.data.find(location)                 
        except LookupError:
            nltk.download(name, quiet=True)          


def build_cleaner(prep):
    """Return a function that cleans one article according to `prep`."""
    ensure_nltk_data()
    #remove stop words unless they're in keep_words.
    stop = set(stopwords.words("english")) - set(prep.keep_words) if prep.remove_stopwords else set()
    pattern = re.compile(r"\w+" if prep.keep_digits else r"[a-z]+")

    if prep.method == "lemmatize":       #"companies" becomes "company"
        normalise = WordNetLemmatizer().lemmatize
    elif prep.method == "stem":          #"running" becomes "run", cruder but faster
        normalise = SnowballStemmer("english").stem
    elif prep.method == "none":
        normalise = lambda word: word
    else:
        raise ValueError(f"Unknown preprocessing method: {prep.method}")

    def clean(text):
        words = pattern.findall(text.lower())                 #split into words
        words = [w for w in words if w not in stop and len(w) >= prep.min_word_length]
        return " ".join(normalise(w) for w in words)          #back to one string

    return clean
