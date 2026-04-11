"""Configuration models and loader for WEIMARANER."""

from __future__ import annotations

from pathlib import Path
import tomllib

from pydantic import BaseModel, Field


class ProjectSection(BaseModel):
    name: str
    codename: str
    wave: int
    theme: str


class PaperSection(BaseModel):
    title: str
    arxiv_id: str
    github: str


class ComputeSection(BaseModel):
    backend: str = "auto"
    batch_size_mlx: int = 4
    batch_size_cuda: int = 16


class Yolo26Section(BaseModel):
    model: str = "yolo26m.pt"
    finetuned: str = "yolo26m-uav.pt"
    imgsz: int = 640


class DataSection(BaseModel):
    root: str = ""
    image_size: int = 256
    train_ratio: float = 0.90
    val_ratio: float = 0.05
    num_workers: int = 4
    pin_memory: bool = True
    augment: bool = True
    split_seed: int = 42


class TrainingSection(BaseModel):
    epochs: int = 100
    lr: float = 1e-3
    min_lr: float = 1e-6
    optimizer: str = "adamw"
    weight_decay: float = 0.01
    warmup_epochs: int = 5
    grad_clip: float = 1.0
    early_stop_patience: int = 10
    early_stop_min_delta: float = 1e-4
    plateau_patience: int = 5
    plateau_factor: float = 0.5
    seed: int = 42
    mixed_precision: bool = True
    log_interval: int = 50
    val_interval: int = 1
    keep_best_k: int = 2


class CheckpointSection(BaseModel):
    output_dir: str = "/mnt/artifacts-datai/checkpoints/project_weimaraner"
    log_dir: str = "/mnt/artifacts-datai/logs/project_weimaraner"
    tensorboard_dir: str = "/mnt/artifacts-datai/tensorboard/project_weimaraner"
    export_dir: str = "/mnt/artifacts-datai/exports/project_weimaraner"


class PathsSection(BaseModel):
    dataset_volume: str = ""
    papers: str = ""


class WeimaranerConfig(BaseModel):
    project: ProjectSection
    paper: PaperSection
    compute: ComputeSection
    yolo26: Yolo26Section
    data: DataSection = DataSection()
    training: TrainingSection = TrainingSection()
    checkpoint: CheckpointSection = CheckpointSection()
    paths: PathsSection = PathsSection()
    weather_embedding_dim: int = Field(default=48)
    fusion_channels: int = Field(default=64)
    wssb_blocks: int = Field(default=4)


def load_config(path: str | Path = "configs/default.toml") -> WeimaranerConfig:
    config_path = Path(path)
    raw = tomllib.loads(config_path.read_text())
    return WeimaranerConfig.model_validate(raw)
