"""Module for loading datasets."""

import pandas as pd
from sklearn import datasets


def load_iris(return_X_y: bool = True):
    """Load the iris dataset from sklearn.

    Parameters
    ----------
    return_X_y : bool
        If True, returns (data, target) instead of a Bunch object.
    """
    iris = datasets.load_iris(as_frame=True)
    if return_X_y:
        return iris.data, iris.target
    return iris
