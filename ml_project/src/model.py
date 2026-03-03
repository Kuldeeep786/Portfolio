"""Defines machine learning models and training routines."""

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_pipeline(model_type: str = "logistic") -> Pipeline:
    """Return a sklearn Pipeline with chosen model.

    Parameters
    ----------
    model_type : str
        One of "logistic" or "random_forest".

    Returns
    -------
    Pipeline
    """
    if model_type == "logistic":
        model: BaseEstimator = LogisticRegression(max_iter=200)
    elif model_type == "random_forest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    pipeline = Pipeline([("model", model)])
    return pipeline
