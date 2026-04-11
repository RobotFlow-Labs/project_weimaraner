"""Train/val/test split management with reproducible indices."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class SplitInfo:
    """Holds indices for train/val/test splits."""

    train: list[int]
    val: list[int]
    test: list[int]
    total: int
    seed: int

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> SplitInfo:
        data = json.loads(Path(path).read_text())
        return cls(**data)


def create_split(
    total: int,
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> SplitInfo:
    """Create reproducible train/val/test split.

    Default: 90/5/5 per ANIMA training pipeline rules.
    """
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.0")

    indices = list(range(total))
    random.Random(seed).shuffle(indices)

    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)

    train_idx = sorted(indices[:n_train])
    val_idx = sorted(indices[n_train : n_train + n_val])
    test_idx = sorted(indices[n_train + n_val :])

    return SplitInfo(
        train=train_idx,
        val=val_idx,
        test=test_idx,
        total=total,
        seed=seed,
    )


def load_split(path: str | Path) -> SplitInfo:
    """Load a previously saved split."""
    return SplitInfo.load(path)
