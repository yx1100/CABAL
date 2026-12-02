# Results Overview

This directory retains lightweight, transcript-free artifacts from the paper evaluation:

- `dataset_audit.json`: split provenance and dataset-level statistics.
- `osm_quality.json`: semantic relation-grounding extraction quality audit on 40 sampled speeches.
- `osm_gold_40.jsonl`: transcript-free gold action annotations used by `workflows/evaluate_relation_grounding.py`.
- `confirmation_baselines.json`: aggregate confirmation-set summary and paired baseline comparisons.
- `posthoc/`: summary tables and JSON aggregates from `analyses/corrector_variants`.

Large per-game run dumps, API caches, and intermediate snapshots are excluded from git tracking via `.gitignore`.
