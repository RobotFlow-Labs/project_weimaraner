"""Tests for config loading."""

from anima_weimaraner.config import load_config


def test_load_default_config():
    cfg = load_config("configs/default.toml")
    assert cfg.project.codename == "WEIMARANER"
    assert cfg.fusion_channels == 64
    assert cfg.weather_embedding_dim == 48
    assert cfg.wssb_blocks == 4


def test_config_data_section():
    cfg = load_config("configs/default.toml")
    assert cfg.data.train_ratio == 0.90
    assert cfg.data.val_ratio == 0.05
    assert cfg.data.split_seed == 42


def test_config_training_section():
    cfg = load_config("configs/default.toml")
    assert cfg.training.epochs == 100
    assert cfg.training.early_stop_patience == 10
    assert cfg.training.grad_clip == 1.0
    assert cfg.training.mixed_precision is True


def test_config_checkpoint_section():
    cfg = load_config("configs/default.toml")
    assert "project_weimaraner" in cfg.checkpoint.output_dir
    assert "project_weimaraner" in cfg.checkpoint.log_dir


def test_load_debug_config():
    cfg = load_config("configs/debug.toml")
    assert cfg.training.epochs == 5
    assert cfg.fusion_channels == 32
    assert cfg.wssb_blocks == 2
