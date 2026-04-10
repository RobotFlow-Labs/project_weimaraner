# Implementation Roadmap

## Stage-0 (Completed in this pass)
1. Paper/repo reproducibility triage.
2. Full PRD and risk artifacts.
3. Initial CAWM-inspired code scaffold.
4. Synthetic train/eval/smoke pipeline.
5. Unit tests for core behavior.

## Stage-1 (Immediate Next)
1. Add real dataset adapters for VisDrone/UAVDT/DroneVehicle/SeaDronesSee.
2. Build deterministic split manifests.
3. Add experiment tracker schema (runs, configs, metrics).
4. Integrate real weather degradation augmentations for UAV domain transfer.

## Stage-2 (Reproduction & Adaptation)
1. Reconstruct closest runnable baseline from upstream code + paper equations.
2. Run ablations for WAPM/CFIM/WSSB/CDSM toggles.
3. Measure fusion quality + YOLO26 detection uplift.
4. Validate backend parity on both Mac Studio and CUDA server.

## Stage-3 (System Integration)
1. Add ROS2 node wrappers and topic contracts.
2. Add simulator bridge hooks and launch profiles.
3. Build Docker runtime image.
4. Add perf telemetry for latency/FPS/memory.

## Stage-4 (Demo Hardening)
1. Long-run stress tests in mixed weather scenes.
2. Fail-safe fallback path (visible-only YOLO26).
3. Demo scripts and operator runbook.
