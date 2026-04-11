"""IR-Visible paired image dataset for CAWM-Mamba fusion training."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class IRVisiblePairDataset(Dataset):
    """Loads paired IR + Visible images for fusion training.

    Directory layout expected:
        root/
            visible/   (or rgb/)
                0001.png
                0002.png
            infrared/  (or ir/ or thermal/)
                0001.png
                0002.png

    Filenames must match between modalities.
    """

    VISIBLE_DIRS = ("visible", "rgb", "vis")
    INFRARED_DIRS = ("infrared", "ir", "thermal")
    EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def __init__(
        self,
        root: str | Path,
        indices: list[int] | None = None,
        image_size: int = 256,
        transform: Callable | None = None,
    ) -> None:
        self.root = Path(root)
        self.image_size = image_size
        self.transform = transform

        self.vis_dir = self._find_dir(self.VISIBLE_DIRS)
        self.ir_dir = self._find_dir(self.INFRARED_DIRS)

        vis_files = sorted(
            f.name for f in self.vis_dir.iterdir() if f.suffix.lower() in self.EXTENSIONS
        )
        ir_files = sorted(
            f.name for f in self.ir_dir.iterdir() if f.suffix.lower() in self.EXTENSIONS
        )

        # Only keep files present in both modalities
        common = sorted(set(vis_files) & set(ir_files))
        if not common:
            raise ValueError(
                f"No matching pairs found between {self.vis_dir} and {self.ir_dir}"
            )

        self.filenames = common
        if indices is not None:
            self.filenames = [self.filenames[i] for i in indices]

    def _find_dir(self, candidates: tuple[str, ...]) -> Path:
        for name in candidates:
            d = self.root / name
            if d.is_dir():
                return d
        raise FileNotFoundError(
            f"Could not find any of {candidates} under {self.root}"
        )

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        fname = self.filenames[idx]

        vis_img = self._load_image(self.vis_dir / fname)
        ir_img = self._load_image(self.ir_dir / fname)

        if self.transform is not None:
            vis_img, ir_img = self.transform(vis_img, ir_img)

        # Pseudo ground truth: element-wise max of both modalities
        target = torch.max(vis_img, ir_img)

        return {"visible": vis_img, "infrared": ir_img, "target": target, "filename": fname}

    def _load_image(self, path: Path) -> torch.Tensor:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Failed to load image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        # HWC uint8 -> CHW float32 [0, 1]
        tensor = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        return tensor


class SyntheticPairDataset(Dataset):
    """Generates random IR+Visible pairs for smoke testing without real data."""

    def __init__(self, length: int = 100, image_size: int = 256) -> None:
        self.length = length
        self.image_size = image_size

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(idx)
        vis = torch.rand(3, self.image_size, self.image_size, generator=gen)
        ir = torch.rand(3, self.image_size, self.image_size, generator=gen)
        target = torch.max(vis, ir)
        return {"visible": vis, "infrared": ir, "target": target, "filename": f"synth_{idx:06d}"}


def create_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset | None = None,
    batch_size: int = 16,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> dict[str, DataLoader]:
    """Create train/val/test dataloaders with standard settings."""
    loaders: dict[str, DataLoader] = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        ),
    }
    if test_dataset is not None:
        loaders["test"] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )
    return loaders
