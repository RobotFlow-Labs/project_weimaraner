# WEIMARANER — Pipeline Map
> Source of truth for paper reproduction and adaptation pipeline.
> Read this COMPLETELY before doing any work.

## Paper
- **Title**: CAWM-Mamba: IR-Visible Fusion and Compound Adverse Weather
- **ArXiv**: 2603.02560
- **Status**: CONDITIONALLY USABLE (red flags tracked)

## Pipeline Steps

### Stage 0: Foundation
- [x] DONE — Paper verification and red flag documentation
- [x] DONE — PRD, ASSETS, architecture docs
- [x] DONE — Code scaffold: modules.py, cawm_mamba.py, pipeline.py
- [x] DONE — CLI with smoke/parity/train-step commands
- [x] DONE — Device backend (MLX/CUDA/CPU auto-detect)
- [x] DONE — Unit tests for forward pass, train step, CLI, device

### Stage 1: Data & Training Infrastructure
- [x] DONE — IR-Visible paired dataset loader (IRVisiblePairDataset)
- [x] DONE — Synthetic pair dataset for smoke testing
- [x] DONE — Train/val/test split (90/5/5) with reproducible indices
- [x] DONE — Paired augmentations (geometric + color jitter)
- [x] DONE — Full training loop (cosine warmup, early stopping, checkpointing)
- [x] DONE — TensorBoard logging, training history JSON
- [x] DONE — nohup+disown launch script
- [x] DONE — GPU training config (train_cuda.toml)

### Stage 2: Evaluation & Export
- [x] DONE — Image quality metrics: MAE, PSNR, SSIM
- [x] DONE — Full dataset evaluation
- [x] DONE — Export pipeline: pth -> safetensors -> ONNX
- [x] DONE — Training report generator
- [ ] TODO — TensorRT FP16 export (requires trained checkpoint)
- [ ] TODO — TensorRT FP32 export (requires trained checkpoint)

### Stage 3: Infrastructure & Deployment
- [x] DONE — Dockerfile.cuda (NVIDIA CUDA 12.8)
- [x] DONE — Dockerfile.mlx (Apple Silicon)
- [x] DONE — docker-compose.yml (both variants)
- [x] DONE — serve.py: /health, /predict, /info endpoints
- [x] DONE — anima_module.yaml manifest
- [ ] TODO — ROS2 node implementation
- [ ] TODO — Gazebo simulator integration

### Stage 4: Training & Validation
- [ ] TODO — Acquire IR-Visible UAV dataset pairs
- [ ] TODO — Run GPU batch finder on L4
- [ ] TODO — Full training run (100 epochs, L4 GPU)
- [ ] TODO — Test set evaluation with metrics report
- [ ] TODO — TensorRT export from best checkpoint
- [ ] TODO — Push to HuggingFace

### Stage 5: Integration
- [ ] TODO — YOLO26 downstream detection evaluation
- [ ] TODO — ROS2 live camera integration test
- [ ] TODO — Docker health check in CI
- [ ] TODO — Demo recording for Shenzhen Robot Fair
