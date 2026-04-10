# Experiment Plan

## Goals
1. Quantify fusion quality improvements under weather degradation.
2. Quantify downstream detection lift with YOLO26 on fused images.
3. Validate robustness across public UAV datasets and internal mega-UAV data.

## Baselines
1. Visible-only YOLO26.
2. Infrared-only YOLO26 (replicated channels).
3. Simple max-fusion + YOLO26.
4. CAWM-inspired fusion + YOLO26 (this module).

## Metrics
1. Fusion proxies: SSIM/gradient consistency on available paired subsets.
2. Detection: mAP@0.5, mAP@[0.5:0.95], per-class AP.
3. Runtime: FPS, latency p50/p95, memory.

## Matrix
1. Weather: clean / haze / rain / snow / mixed.
2. Dataset: VisDrone / UAVDT / DroneVehicle / SeaDronesSee / internal.
3. Backend: mlx / cuda.
4. Resolution: 640 / 960.

## Acceptance Thresholds (initial)
1. +2% absolute mAP@0.5 over visible-only baseline in adverse weather bins.
2. No catastrophic regression (>1% mAP drop) in clean-weather bins.
3. Latency target under 100 ms at demo profile hardware.

## Logging
- Record all runs with config hash, git hash (or file hash fallback), dataset split ID, backend, and seed.
