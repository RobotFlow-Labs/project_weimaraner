"""Tests for serving endpoint initialization."""

from anima_weimaraner.serve import init_pipeline, _pipeline


def test_init_pipeline_loads():
    init_pipeline("configs/default.toml")
    assert _pipeline is not None
    assert _pipeline.model is not None
