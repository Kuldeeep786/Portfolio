import pytest
from sklearn.pipeline import Pipeline
from ml_project.src.model import build_pipeline


def test_build_pipeline_default():
    pipeline = build_pipeline()
    assert isinstance(pipeline, Pipeline)
    assert pipeline.steps[-1][0] == "model"


def test_build_pipeline_rf():
    pipeline = build_pipeline("random_forest")
    assert isinstance(pipeline, Pipeline)


def test_build_pipeline_invalid():
    with pytest.raises(ValueError):
        build_pipeline("unsupported")
