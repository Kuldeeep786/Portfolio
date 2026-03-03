import pytest
from ml_project.src.data_loader import load_iris


def test_load_iris_shape():
    X, y = load_iris()
    assert X.shape[0] == y.shape[0]
    assert X.shape[1] == 4


def test_load_iris_bunch():
    iris = load_iris(return_X_y=False)
    assert hasattr(iris, "data")
    assert hasattr(iris, "target")
