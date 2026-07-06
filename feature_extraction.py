from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

def create_vectorizer():
    """
    Create TF-IDF vectorizer with improved configuration.
    """
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),      # Unigram + Bigram + Trigram
        max_features=4000,       # Limit dimensions
        sublinear_tf=True,
        stop_words=None,
        min_df=1,                # CRITICAL FIX: Force it to keep rare words
        max_df=0.95              # Ignore filler words that appear in 95%+ of logs
    )

    return vectorizer

def fit_transform(vectorizer, logs):
    """
    Fit TF-IDF on training logs.
    """
    X = vectorizer.fit_transform(logs)
    return X

def transform(vectorizer, logs):
    """
    Transform test logs using fitted vectorizer.
    """
    return vectorizer.transform(logs)

def save_vectorizer(vectorizer, path="tfidf_vectorizer.pkl"):
    joblib.dump(vectorizer, path)

def load_vectorizer(path="tfidf_vectorizer.pkl"):
    return joblib.load(path)
