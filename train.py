from log_preprocess import preprocess_file
from feature_extraction import create_vectorizer, save_vectorizer
from model import create_model, train_model, save_model


def main():
    print("🔹 Loading and preprocessing data for Batch Analysis...")

    # Load BOTH files so the model and vectorizer can see the full picture
    train_logs = preprocess_file("data/train_data.txt")
    test_logs = preprocess_file("data/test_data.txt")

    all_logs = train_logs + test_logs
    print(f"Total logs in batch: {len(all_logs)}")

    print("🔹 Extracting TF-IDF features...")
    vectorizer = create_vectorizer()

    # Teach the dictionary ALL the words (Train + Test)
    vectorizer.fit(all_logs)

    # Transform the entire dataset
    X_all = vectorizer.transform(all_logs)

    print("🔹 Training Isolation Forest...")
    model = create_model()

    # Fit the model on the entire dataset
    model = train_model(model, X_all)

    print("🔹 Saving model and vectorizer...")
    save_model(model)
    save_vectorizer(vectorizer)

    print("✅ Training complete.")


if __name__ == "__main__":
    main()
