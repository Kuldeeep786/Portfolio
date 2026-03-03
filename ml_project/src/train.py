"""Train a model on the iris dataset."""

import argparse
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

from ml_project.src.data_loader import load_iris
from ml_project.src.model import build_pipeline


def main(output_path: str, model_type: str):
    X, y = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline(model_type)
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Test accuracy: {acc:.4f}")
    print("Classification report:\n", classification_report(y_test, preds))

    joblib.dump(pipeline, output_path)
    print(f"Saved model to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model on iris")
    parser.add_argument(
        "--output", "-o", required=True, help="Path to save trained model"
    )
    parser.add_argument(
        "--model", "-m", choices=["logistic", "random_forest"], default="logistic",
        help="Type of model to train",
    )
    args = parser.parse_args()
    main(args.output, args.model)
