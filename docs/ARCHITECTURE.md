# WEIMARANER Architecture (Stage-0)

## Objective
Implement a CAWM-inspired infrared-visible fusion backbone and connect it to YOLO26 detection while preserving dual-runtime controls.

## Components
1. `WeatherAwarePreprocessModule` (WAPM)
   - Enhances visible stream.
   - Emits weather embedding (`B x 48`).
2. `CrossModalFeatureInteractionModule` (CFIM)
   - Aligns IR and visible features.
   - Exchanges saliency and texture cues.
3. `WaveletSpaceStateBlock` (WSSB)
   - Approximate wavelet split: low + high residual.
   - Directional refinement via frequency-selective block.
   - CDSM residual enhancement and weather-guided gate.
4. `CAWMMambaBackbone`
   - Stacks WSSB blocks.
   - Outputs fused RGB image.
5. `YOLO26Adapter`
   - Optional detector over fused image.

## Runtime Topology
1. CLI resolves backend (`auto|mlx|cuda|cpu`).
2. Pipeline executes fusion model.
3. Optional YOLO26 detection stage runs when ultralytics is available.

## Current Backend Policy
- CUDA backend uses `torch_device=cuda`.
- MLX backend is runtime-visible and currently executes PyTorch path on CPU in stage-0.
- Full native MLX graph parity is a stage-2 objective.

## Parity Contract
- fp32 tolerance: `1e-4`
- fp16 tolerance: `1e-2`

## File Layout
- `src/anima_weimaraner/models/modules.py`
- `src/anima_weimaraner/models/cawm_mamba.py`
- `src/anima_weimaraner/pipeline.py`
- `src/anima_weimaraner/yolo26_adapter.py`
- `src/anima_weimaraner/cli.py`
