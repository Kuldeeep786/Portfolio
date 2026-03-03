"""Evaluate a saved model on the iris dataset."""

import argparse
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

from ml_project.src.data_loader import load_iris


def main(model_path: str):
    X, y = load_iris()
    # for simplicity use all data
    pipeline = joblib.load(model_path)
    preds = pipeline.predict(X)
    acc = accuracy_score(y, preds)
    print(f"Overall accuracy on iris dataset: {acc:.4f}")
    print("Classification report:\n", classification_report(y, preds))
    print("Confusion matrix:\n", confusion_matrix(y, preds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a saved iris model")
    parser.add_argument("model_path", help="Path to the trained model file")
    args = parser.parse_args()
    main(args.model_path)
