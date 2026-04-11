# WEIMARANER — Assets Registry

## Paper
| Field | Value |
|-------|-------|
| Title | CAWM-Mamba: IR-Visible Fusion and Compound Adverse Weather |
| ArXiv | 2603.02560 |
| Date | 2026-04-10 |
| GitHub | https://github.com/Feecuin/CAWM-Mamba |
| Status | CONDITIONALLY USABLE |
| Tier | T2 |
| Defense Score | 38/50 |

## Architecture Hyperparameters (from paper)
| Parameter | Value |
|-----------|-------|
| Fusion channels | 64 |
| Weather embedding dim | 48 |
| WSSB blocks | 4 |
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| LR schedule | Cosine annealing + 5% warmup |
| Min LR | 1e-6 |
| Batch size (CUDA) | 32 (auto-tuned per GPU) |
| Image size | 256x256 |
| Loss | L1 (MAE) |
| Gradient clip | 1.0 |
| Mixed precision | bf16 on CUDA |

## Required Datasets
| Dataset | Role | Size | Format | Path |
|---------|------|------|--------|------|
| 1.8M Mega UAV | Primary training | ~1.8M imgs | YOLO | /mnt/train-data/datasets/mega_uav/ |
| VisDrone | UAV detection | ~10K imgs | COCO/YOLO | /mnt/train-data/datasets/visdrone/ |
| UAVDT | UAV tracking | ~80K frames | MOT | /mnt/train-data/datasets/uavdt/ |
| DroneVehicle | Cross-modal | ~28K pairs | RGB-T | /mnt/train-data/datasets/dronevehicle/ |
| SeaDronesSee | Maritime UAV | varied | Detection | /mnt/train-data/datasets/seadronessee/ |
| AWMM-100K | Paper benchmark | ~100K | Custom | NOT YET AVAILABLE |

## Required Models
| Model | Size | Path | Download |
|-------|------|------|----------|
| YOLO26m | ~50MB | /mnt/train-data/models/yolo26m.pt | Ultralytics hub |
| YOLO26m-UAV | ~50MB | /mnt/train-data/models/yolo26m-uav.pt | Fine-tuned variant |

## Export Formats
| Format | Status | Path |
|--------|--------|------|
| pth | Ready (needs training) | /mnt/artifacts-datai/exports/project_weimaraner/model.pth |
| safetensors | Ready (needs training) | /mnt/artifacts-datai/exports/project_weimaraner/model.safetensors |
| ONNX | Ready (needs training) | /mnt/artifacts-datai/exports/project_weimaraner/model.onnx |
| TensorRT FP16 | Pending | /mnt/artifacts-datai/exports/project_weimaraner/model_fp16.engine |
| TensorRT FP32 | Pending | /mnt/artifacts-datai/exports/project_weimaraner/model_fp32.engine |

## HuggingFace
- Repo: `ilessio-aiflowlab/project_weimaraner`
- Visibility: private

## Red Flags (CTO attention)
1. Upstream `model.ori_version_526_version` import missing from repo
2. Hardcoded author-local paths in upstream scripts
3. No reproducible dependency lockfile in upstream
4. AWMM-100K not directly downloadable
5. Minimal independent reproductions at this date
