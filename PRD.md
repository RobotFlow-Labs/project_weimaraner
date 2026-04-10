# WEIMARANER PRD
## CAWM-Mamba Adaptation for UAV Defense (Wave-10 WARDOG)

- Module: `project_weimaraner`
- Codename: `WEIMARANER`
- Date: 2026-04-10
- Paper: **CAWM-Mamba: A unified model for infrared-visible image fusion and compound adverse weather restoration**
- ArXiv: https://arxiv.org/abs/2603.02560
- Reference repo: https://github.com/Feecuin/CAWM-Mamba
- Wave policy override: **detector baseline is YOLO26**

## 1. Executive Summary
WEIMARANER delivers a production-ready UAV perception module that fuses infrared + visible streams under adverse and compound weather, then feeds fused output into YOLO26 for downstream detection. The module keeps strict dual-runtime compatibility (`mlx|cuda|cpu`) and supports ANIMA integration targets (ROS2 bridge + simulator + Docker).

This PRD defines the stage-0 to stage-4 plan, starting with verified paper intake and an initial runnable code baseline.

## 2. Problem Statement
UAV operations in fair/demo environments face rain, haze, snow, low visibility, and mixed degradation. Standard visible-only pipelines degrade quickly under these conditions. We need a fusion-first perception stack that:

1. preserves thermal saliency from IR,
2. restores visible structural context,
3. stays computationally feasible for edge-ish deployments,
4. improves detection robustness via fused imagery.

## 3. Scope
### 3.1 In Scope
1. CAWM-style fusion backbone adapted into this repository.
2. YOLO26 adapter and fusion-to-detection pipeline.
3. Dual backend controls (`--backend mlx|cuda|cpu|auto`).
4. Synthetic and unit-test validation harness.
5. Reproducibility documentation and risk tracking.

### 3.2 Out of Scope (Stage-0)
1. Full training reproduction on AWMM-100K (dataset currently not packaged for direct pull in upstream repo).
2. Final ROS2 live deployment and hardware-on-loop benchmarking.
3. Real-time optimization passes (TensorRT/CoreML export).

## 4. Paper Verification Verdict
Status: **CONDITIONALLY USABLE (with red flags)**

### Verified
1. Paper exists on arXiv and matches title/authors.
2. ESWA journal metadata exists (DOI in paper and README).
3. Official GitHub repository exists and contains code/artifacts.
4. Claimed method components (WAPM, CFIM, WSSB, Freq-SSM, CDSM) are present in paper and reflected in code naming.

### Red Flags (must be tracked)
1. Upstream train/test scripts import `model.ori_version_526_version`, but that source `.py` is missing from repo (only pycache remnants exist).
2. Repo is missing a proper environment lock or `requirements.txt`; runtime reproducibility is unclear.
3. Scripts contain hardcoded absolute paths to author-local directories (`/public/home/Feecuin1/...`).
4. AWMM-100K access is not directly packaged in upstream code; paper states “Data will be made available on request.”
5. Independent reproduction evidence is currently weak (no forks with reproduction pipelines; no citations yet at this date).

Action: **Proceed with adaptation, but treat direct reproduction as a risk item requiring CTO visibility.**

## 5. Product Requirements
### 5.1 Functional Requirements
1. Accept paired RGB visible + RGB/IR frames and emit fused image.
2. Provide weather embedding output for downstream adaptive control.
3. Optionally run YOLO26 detection on fused output.
4. Expose CLI for backend resolution, smoke inference, train-step stub, and parity check.
5. Keep configs in TOML and strongly validated by Pydantic models.

### 5.2 Non-Functional Requirements
1. Deterministic synthetic smoke path for CI.
2. Backend API must not break when one backend is unavailable.
3. Clear upgrade path to full CUDA training and MLX inference experimentation.
4. No writes to shared dataset volume.

## 6. Architecture
### 6.1 Dataflow
1. Visible frame -> WAPM -> enhanced visible + weather embedding.
2. IR frame + enhanced visible -> modality stems.
3. CFIM -> aligned cross-modal fusion tensor.
4. Stacked WSSB blocks -> frequency-aware refinement with weather-conditioned gating.
5. Fusion head -> fused RGB image.
6. Optional YOLO26 adapter -> detections.

### 6.2 Module Map
- `src/anima_weimaraner/models/modules.py`: WAPM/CFIM/WSSB building blocks.
- `src/anima_weimaraner/models/cawm_mamba.py`: backbone assembly.
- `src/anima_weimaraner/yolo26_adapter.py`: YOLO26 interface.
- `src/anima_weimaraner/pipeline.py`: end-to-end runtime orchestration.
- `src/anima_weimaraner/cli.py`: operator commands.

## 7. Datasets & Training Plan
### 7.1 Target Datasets
1. Internal 1.8M Mega UAV dataset (primary adaptation target).
2. VisDrone.
3. UAVDT.
4. DroneVehicle.
5. SeaDronesSee.

### 7.2 Reproduction Dataset Gap
- AWMM-100K is referenced by paper but not fully automated in upstream repo.
- Stage-1 requires data access coordination before strict paper metric reproduction.

## 8. Metrics & Success Criteria
### 8.1 Stage-0 Success (this pass)
1. Full PRD and execution docs written.
2. Runnable initial code baseline implemented.
3. Unit tests pass locally.
4. Red flags documented in ledger.

### 8.2 Stage-1/2 Success
1. Reproduction experiment protocol finalized on accessible benchmark splits.
2. Quantitative parity to paper target directionally validated.
3. YOLO26 downstream detection uplift measured vs visible-only baseline.

### 8.3 Stage-3/4 Success
1. MLX and CUDA execution paths validated with parity tolerance policy:
   - fp32 atol <= 1e-4
   - fp16 atol <= 1e-2
2. ROS2 + simulator integration path completed.
3. Dockerized runnable demo.

## 9. Milestones
1. M0 (Done): Verification + architecture docs + code scaffold.
2. M1: Dataset handshake and reproducible train/eval recipe.
3. M2: Baseline reproduction + ablations.
4. M3: YOLO26 adaptation and UAV-focused fine-tuning.
5. M4: ANIMA stack integration and demo hardening.

## 10. Dependencies
1. Ultralytics YOLO26 weights (`yolo26m.pt` and fine-tuned UAV variant).
2. Access to internal 1.8M dataset and selected public UAV datasets.
3. GPU server availability (Vast.ai RTX 4090 class).
4. ROS2 bridge and simulator projects for end-to-end validation.

## 11. Risks & Mitigations
1. Upstream code incompleteness -> maintain independent clean-room implementation path.
2. Dataset availability delays -> start synthetic + public subset validation first.
3. MLX/CUDA behavioral drift -> parity CLI + explicit tolerance thresholds.
4. Overfitting to synthetic weather -> include mixed-domain evaluation in stage-2 plan.

## 12. Acceptance for Handoff
This PRD is accepted for execution when:
1. All stage-0 artifacts exist and tests pass.
2. Ledger includes verification findings and red flags.
3. Team agrees on dataset access sequence and experiment ownership.
