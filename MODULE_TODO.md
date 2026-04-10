# WEIMARANER — Design & Implementation TODO

Paper: CAWM-Mamba: IR-Visible Fusion and Compound Adverse Weather (2026-04-10)
ArXiv: https://arxiv.org/abs/2603.02560
Defense Score: 38/50 | Tier: T2

## Paper Verification
- [x] Read paper fully
- [x] Clone reference repo: https://github.com/Feecuin/CAWM-Mamba
- [x] Run repo smoke checks (structure/import path validation)
- [x] Identify reproducibility gaps vs our hardware/runtime
- [x] Document: take / skip / adapt
- [x] Verdict: CONDITIONALLY USABLE (red flags tracked)

## Architecture Design
- [x] Define input/output interfaces
- [x] Map dependencies to other wave modules
- [x] Choose backbone blocks for stage-0 implementation
- [x] Design config schema (Pydantic)
- [x] Write architecture documentation

## Phase 1 — Scaffold (current)
- [x] pyproject.toml dependencies and script entrypoint
- [x] `src/anima_weimaraner/` package architecture
- [x] Config loading (TOML + Pydantic)
- [x] CAWM-inspired modules (WAPM/CFIM/WSSB)
- [x] Pipeline and CLI (`backend`, `smoke`, `train-step`, `parity`)
- [x] Synthetic test fixtures
- [x] Unit test suite
- [ ] Docker setup verification

## Phase 2 — Reproduction
- [ ] Resolve missing upstream source file mismatch (`ori_version_526_version`)
- [ ] Acquire/prepare AWMM-compatible benchmark split
- [ ] Reproduce paper-aligned metrics on accessible subset
- [ ] Compare with paper claims (document deltas)

## Phase 3 — Hardware Adaptation
- [ ] Add native MLX execution path for model blocks
- [ ] CUDA profiling on Vast.ai RTX 4090
- [ ] Backend parity report against policy tolerances
- [ ] Live inference benchmark (latency/FPS/memory)

## Phase 4 — Integration
- [ ] ROS2 node (topic pub/sub)
- [ ] Simulator bridge (Gazebo)
- [ ] Docker container build + runtime checks
- [ ] API endpoints for stack composition
- [ ] Shenzhen demo runbook
