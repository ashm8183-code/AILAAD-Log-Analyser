from sklearn.ensemble import IsolationForest
import joblib

def create_model():
    """
    Create tuned Isolation Forest model.
    """
    model = IsolationForest(
        n_estimators=300,
        contamination=0.5,
        max_samples='auto',
        random_state=42
    )
    return model

def train_model(model, X_train):
    model.fit(X_train)
    return model

def predict(model, X):
    """
    Returns:
        predictions: 1 (normal), -1 (anomaly)
        scores: anomaly scores
    """
    predictions = model.predict(X)
    scores = model.decision_function(X)
    return predictions, scores

def save_model(model, path="isolation_forest.pkl"):
    joblib.dump(model, path)

def load_model(path="isolation_forest.pkl"):
    return joblib.load(path)
