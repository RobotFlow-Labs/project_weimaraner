"""Tests for data pipeline: dataset, split, augmentations."""

import torch

from anima_weimaraner.data.augment import FusionAugment
from anima_weimaraner.data.dataset import SyntheticPairDataset, create_dataloaders
from anima_weimaraner.data.split import SplitInfo, create_split


def test_synthetic_dataset_length():
    ds = SyntheticPairDataset(length=50, image_size=64)
    assert len(ds) == 50


def test_synthetic_dataset_item_shapes():
    ds = SyntheticPairDataset(length=10, image_size=128)
    item = ds[0]
    assert item["visible"].shape == (3, 128, 128)
    assert item["infrared"].shape == (3, 128, 128)
    assert item["target"].shape == (3, 128, 128)
    assert isinstance(item["filename"], str)


def test_synthetic_dataset_deterministic():
    ds = SyntheticPairDataset(length=10, image_size=64)
    a = ds[3]["visible"]
    b = ds[3]["visible"]
    assert torch.allclose(a, b)


def test_create_split_sizes():
    split = create_split(1000, train_ratio=0.90, val_ratio=0.05, seed=42)
    assert len(split.train) == 900
    assert len(split.val) == 50
    assert len(split.test) == 50
    assert split.total == 1000


def test_create_split_no_overlap():
    split = create_split(500, seed=42)
    all_idx = set(split.train) | set(split.val) | set(split.test)
    assert len(all_idx) == 500
    assert len(split.train) + len(split.val) + len(split.test) == 500


def test_create_split_reproducible():
    a = create_split(100, seed=42)
    b = create_split(100, seed=42)
    assert a.train == b.train
    assert a.val == b.val
    assert a.test == b.test


def test_split_save_load(tmp_path):
    split = create_split(200, seed=42)
    path = tmp_path / "split.json"
    split.save(path)

    loaded = SplitInfo.load(path)
    assert loaded.train == split.train
    assert loaded.val == split.val
    assert loaded.test == split.test
    assert loaded.seed == 42


def test_augment_preserves_shape():
    aug = FusionAugment(
        horizontal_flip=1.0,
        vertical_flip=1.0,
        random_crop_scale=(0.9, 1.0),
        enabled=True,
    )
    vis = torch.rand(3, 128, 128)
    ir = torch.rand(3, 128, 128)
    v_out, i_out = aug(vis, ir)
    assert v_out.shape == vis.shape
    assert i_out.shape == ir.shape


def test_augment_disabled():
    aug = FusionAugment(enabled=False)
    vis = torch.rand(3, 64, 64)
    ir = torch.rand(3, 64, 64)
    v_out, i_out = aug(vis, ir)
    assert torch.allclose(v_out, vis)
    assert torch.allclose(i_out, ir)


def test_create_dataloaders():
    train_ds = SyntheticPairDataset(length=32, image_size=64)
    val_ds = SyntheticPairDataset(length=8, image_size=64)
    loaders = create_dataloaders(train_ds, val_ds, batch_size=4, num_workers=0)
    assert "train" in loaders
    assert "val" in loaders

    batch = next(iter(loaders["train"]))
    assert batch["visible"].shape == (4, 3, 64, 64)
