# Post-Review & Camera-Ready Analyses

This directory contains the scripts and summary outputs for the post-hoc descriptive analyses integrated into the camera-ready paper:

- [`audit_arms/`](audit_arms/README.md): compares raw transcripts, inline semantic relations, graph topology, speech-only, and actions-only inputs to the language auditor.
- [`corrector_variants/`](corrector_variants/README.md): tests ungated, shared-gate, early-fusion, language-less retrained, and world-MAP decoding variants of `GRCModel`.
- [`baseline_sensitivity/`](baseline_sensitivity/README.md): offline post-LLM parameter sweeps for adapted CSP4SDG, LaBToM, and BIRD.
- [`baseline_shared_decoder/`](baseline_shared_decoder/README.md): replaces LLM repair on CoT, ReAct, and LLM-Global with the shared quota-constrained decoder.
- `baseline_fidelity/`: ports of the unmodified upstream implementations of **CSP4SDG** (commit `7662c5c`; see [`csp4sdg_official/README.md`](baseline_fidelity/csp4sdg_official/README.md)) and **BIRD** (commit `9ee5d55`; see [`bird_official/README.md`](baseline_fidelity/bird_official/README.md) and [`bird_tuned/README.md`](baseline_fidelity/bird_tuned/README.md)).
- [`posthoc_checks/`](posthoc_checks/README.md): legal-space posterior projection for NLL/Brier, room-clustered bootstrap CIs, confirmed-seat exclusions, unseen-room splits, and 12-player enumeration timing.

All analyses in this folder are descriptive post-hoc checks rather than pre-registered confirmatory comparisons.
