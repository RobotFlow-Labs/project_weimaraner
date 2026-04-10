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


class TrainingSection(BaseModel):
    epochs: int = 100
    lr: float = 1e-3
    optimizer: str = "musgd"


class PathsSection(BaseModel):
    dataset_volume: str
    papers: str


class WeimaranerConfig(BaseModel):
    project: ProjectSection
    paper: PaperSection
    compute: ComputeSection
    yolo26: Yolo26Section
    training: TrainingSection
    paths: PathsSection
    weather_embedding_dim: int = Field(default=48)
    fusion_channels: int = Field(default=64)
    wssb_blocks: int = Field(default=4)


def load_config(path: str | Path = "configs/default.toml") -> WeimaranerConfig:
    config_path = Path(path)
    raw = tomllib.loads(config_path.read_text())
    return WeimaranerConfig.model_validate(raw)
