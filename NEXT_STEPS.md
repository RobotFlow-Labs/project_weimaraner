# WEIMARANER — Execution Ledger

Resume rule: Read this file COMPLETELY before writing any code.
This project covers exactly ONE paper: CAWM-Mamba: IR-Visible Fusion and Compound Adverse Weather.

## 1. Working Rules
- Work only inside `project_weimaraner/`
- This wave has 33 parallel projects, 33 papers, 33 agents
- Prefix every commit with `[WEIMARANER]`
- Stage only `project_weimaraner/` files
- Do NOT start dataset downloads until download gate is opened
- VERIFY THE PAPER BEFORE BUILDING ANYTHING

## 2. The Paper
- **Title**: CAWM-Mamba: IR-Visible Fusion and Compound Adverse Weather
- **Date**: 2026-04-10
- **ArXiv**: https://arxiv.org/abs/2603.02560
- **Repo**: https://github.com/Feecuin/CAWM-Mamba
- **Compute**: GPU-NEED
- **Defense Score**: 38/50
- **Verification status**: CONDITIONALLY USABLE (RED FLAGS)

## 3. Datasets

### Required for this paper
| Dataset | Size | URL | Format | Phase Needed |
|---------|------|-----|--------|-------------|
| 1.8M Mega UAV | ~1.8M imgs | Internal | YOLO format | Phase 2-3 |
| VisDrone | ~10K imgs | github.com/VisDrone | COCO/YOLO | Phase 2 |
| UAVDT | ~80K frames | uavdt.github.io | MOT/Detection | Phase 2 |
| DroneVehicle | ~28K pairs | github.com/VisDrone/DroneVehicle | RGB-T | Phase 2 |
| SeaDronesSee | varied | seadronessee.cs.uni-tuebingen.de | Detection/Seg | Phase 2 |

### Shared volume check (2026-04-10)
- Mounted: `/Volumes/AIFlowDev/RobotFlowLabs/datasets/`
- Found: `wave10_staging/visdrone`
- Missing/unclear: AWMM-100K, UAVDT, DroneVehicle, SeaDronesSee, internal mega-uav folder mapping

## 4. Hardware
- **Mac Studio M-series**: MLX development
- **GPU Server (Vast.ai)**: CUDA training
- **ZED 2i**: Stereo perception
- **Unitree L2 LiDAR**: 3D fusion

## 5. Infrastructure
- **Datasets**: /Volumes/AIFlowDev/RobotFlowLabs/datasets/
- **ROS2 Bridge**: anima-ros2-bridge
- **Simulator**: anima-Ros2-Gazebo (`docker compose up`)
- **GPU Server**: Vast.ai RTX 4090

## 6. Verification Findings (CTO attention)
1. Upstream scripts import `model.ori_version_526_version` but source file is absent.
2. Upstream scripts are hardcoded to author-local paths (`/public/home/Feecuin1/...`).
3. No reproducible dependency lockfile in upstream repo.
4. Paper states dataset availability on request; AWMM-100K is not directly packaged for download.
5. Independent reproductions/citations are minimal at this time.

## 7. Active Execution Backlog
- [x] Read paper completely
- [x] Check reference repo (clone + structure check)
- [x] Verify claimed metrics are plausible (paper-internal consistency)
- [x] Check for independent reproductions
- [x] Identify required datasets
- [x] Check shared dataset volume for existing data
- [x] Upgrade `scripts/download_data.sh` dataset discovery checks
- [x] Rewrite full `PRD.md`
- [x] Create supporting implementation docs (`docs/*.md`)
- [x] Implement Phase-1 runnable scaffold + tests
- [ ] Run full benchmark training on accessible datasets
- [ ] Implement Phase 3 native MLX graph path and CUDA profiling
- [ ] Implement Phase 4 integration (ROS2 + Simulator + Docker)

## 8. Session Log
| Date | Agent | What happened | Next |
|------|-------|---------------|------|
| 2026-04-10 | ANIMA Research Agent | Project scaffolded, mandatory docs created | Read paper, verify, clone repo |
| 2026-04-10 | WEIMARANER (Codex) | Completed verification triage, identified reproducibility red flags, rewrote PRD/docs, implemented initial CAWM-inspired dual-backend scaffold with tests | Start stage-1 dataset adapters and controlled reproduction experiments |
