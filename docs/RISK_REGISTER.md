# Risk Register

| ID | Risk | Severity | Likelihood | Mitigation | Owner |
|---|---|---|---|---|---|
| R1 | Upstream CAWM repo missing source modules required by scripts | High | High | Maintain independent clean implementation; request missing files from authors | WEIMARANER |
| R2 | AWMM-100K not directly downloadable | High | Medium | Use public UAV datasets + internal set first; formal data request track | WEIMARANER + CTO |
| R3 | YOLO26 dependency/version drift | Medium | Medium | Pin model contract in config; adapter tests; fallback visible-only mode | WEIMARANER |
| R4 | MLX/CUDA output divergence | Medium | Medium | Add parity checks with explicit tolerances and regression tests | WEIMARANER |
| R5 | Demo latency misses target | High | Medium | Profile early, prune channels/blocks, add batching and precision controls | WEIMARANER |
| R6 | Public data domain mismatch vs Shenzhen scenario | Medium | High | Use domain adaptation and mixed-weather augmentation on internal dataset | WEIMARANER |

## Escalation Triggers
1. Missing dataset access beyond 3 working days.
2. No reproducible baseline after stage-2 start.
3. Backend parity repeatedly exceeds tolerance in stable settings.
