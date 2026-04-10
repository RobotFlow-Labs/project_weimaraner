# Reproducibility Verification — CAWM-Mamba

Date: 2026-04-10
Owner: WEIMARANER

## Checklist Results
1. Read paper completely: **DONE** (`papers/2603.02560.pdf`, extracted text reviewed).
2. Reference repo exists and runs: **PARTIAL**.
   - Repo exists: `Feecuin/CAWM-Mamba`.
   - Code checkout successful.
   - Direct script execution path is broken by missing source module import.
3. Reported datasets accessible: **PARTIAL**.
   - AWMM-100K referenced but not packaged for direct pull in upstream code.
   - Shared volume has `visdrone` staging data; no clear AWMM-100K folder.
4. Claimed metrics plausible: **PLAUSIBLE BUT UNVERIFIED**.
   - Tables are internally consistent with qualitative claims.
   - No direct end-to-end rerun possible yet because of code/data gaps.
5. Independent reproductions/citations: **WEAK**.
   - Citation count currently zero (date-limited observation).
   - No public fork-based reproductions identified.

## Evidence Summary
### Paper-level
- Method components explicitly described: WAPM, CFIM, WSSB, Freq-SSM, CDSM.
- Training details mention 2x RTX 3090 and staged crop sizes.
- Data availability statement says data will be made available on request.

### Repo-level
- `model/ori_version_526_version.py` missing while train/test scripts import it.
- Hardcoded private paths in scripts (`/public/home/Feecuin1/...`).
- No `requirements.txt` lockfile for deterministic setup.

## Verdict
**Conditionally usable for adaptation; not yet reproducible as-is.**

Proceed with clean-room implementation aligned to paper architecture, and treat direct reproduction as a risk track requiring dataset and source clarification.
