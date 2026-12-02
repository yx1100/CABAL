# CABAL: Language First, Relations Late — Joint Role Inference in Social Deduction Games

Official code and reproducibility package for the AAAI-27 paper **"Language First, Relations Late: Joint Role Inference in Social Deduction Games"**.

CABAL (Constraint-Adjudicated Belief Aggregation from Language) infers the hidden role assignment of every player from a completed social-deduction game record in a fixed order:
1. **Raw-Language Belief Induction** (`belief_induction/`): aggregates probabilistic role beliefs from repeated audits of the uncompressed public record.
2. **Parallel Relational Grounding** (`relational_grounding/`): extracts deterministic mechanical vote relations and optional semantic dialogue relations.
3. **Late Relational Correction** (`relational_correction/`): applies gated residual corrections over the language backbone.
4. **Legal-World Normalization & Decoding** (`legal_world_decoding/`): enforces public role quotas and confirmed identities during normalization and final joint decoding.

## Repository Structure

```text
CABAL/
├── public_record/          # Public timeline rendering, game specs, and rule context
├── belief_induction/       # K-sample raw-language auditor and belief pooling
├── relational_grounding/   # Mechanical vote extraction and semantic relation extractor
├── relational_correction/  # Gated residual corrector and staged training
├── legal_world_decoding/   # Legal-world enumeration, constrained decoding, and metrics
├── baselines/              # Adapted prompting & structured baselines (7 comparators)
├── support/                # Shared DeepSeek / OpenAI-compatible / Ollama API client and caching
├── data_preparation/       # Corpus converters (Werewolf, Avalon-NLU, Mafia-UCB)
├── experiments/            # Frozen config (cabal_config.json), split manifests, and pipeline
├── workflows/              # End-to-end executable experiment stages
├── analyses/               # Post-review ablations, fidelity checks, and statistical scripts
├── scripts/                # Paper figure regeneration scripts and source_data CSVs
└── results/                # Lightweight aggregate summaries and relation-grounding audit data
```

## Installation

Python >= 3.11 is required. Core pipeline dependencies are `torch>=2.0` and `numpy>=1.24`:

```bash
pip install -e .
# Optional: for regenerating figures under scripts/
pip install -e ".[figures]"
```

## Datasets & Redistribution Policy

Consistent with the paper and upstream corpus licenses, **raw transcripts, persistent player identifiers, API caches, and per-game prediction dumps are not redistributed in this repository**.
- **Werewolf** (Wu et al. 2024): Obtain the upstream corpus, then rebuild the 600-game development and 1,100-game confirmation splits matching the locked SHA-256 manifests in `experiments/development_600.json` and `experiments/confirmation_1100.json` using `workflows/prepare_werewolf_split.py` and `workflows/prepare_confirmation_split.py`.
- **Avalon-NLU** (Stepputtis et al. 2023, MIT; upstream commit `5d69036c22cf57be45877182f80b65b93e5d33f6`) and **Mafia-UCB** (Ibraheem, Zhou, and DeNero 2022; no upstream license file—converted dialogue cannot be redistributed): Place the upstream checkouts under `data/raw/external/{avalon_nlu,mafia_ucb}` and run:
  ```bash
  python data_preparation/prepare_cross_game_datasets.py
  ```

## Running Experiments

Set `DEEPSEEK_API_KEY` (or `OPENAI_API_KEY` / `CABAL_API_URL` / `CABAL_MODEL`) only when running online LLM stages (`workflows/ground_relations.py`, `experiments/cabal_pipeline.py`).

1. **Relation grounding (Werewolf dev split)**:
   ```bash
   python workflows/ground_relations.py \
     --data-root data/werewolf_records \
     --manifest experiments/development_600.json \
     --output-dir data/relational_grounding \
     --summary-output results/current/development_grounding.json
   ```

2. **Development cross-validation & member combination** (seeds `42`, `43`, `44`):
   ```bash
   for seed in 42 43 44; do
     python workflows/select_correction.py \
       --manifest experiments/development_600.json \
       --raw-snapshot-cache data/belief_cache/snapshots/dev600_pool4 \
       --osm-dir data/relational_grounding \
       --seeds $seed \
       --output results/current/development_seed${seed}.json
   done

   python workflows/combine_corrector_members.py \
     --input results/current/development_seed42.json \
     --input results/current/development_seed43.json \
     --input results/current/development_seed44.json \
     --manifest experiments/development_600.json \
     --raw-snapshot-cache data/belief_cache/snapshots/dev600_pool4 \
     --osm-dir data/relational_grounding \
     --output results/current/development.json \
     --config-output experiments/cabal_config.json
   ```

3. **Confirmation & cross-game evaluation**:
   ```bash
   python workflows/evaluate_confirmation.py \
     --config experiments/cabal_config.json \
     --test-manifest experiments/confirmation_1100.json \
     --checkpoint-dir data/relational_correction_checkpoints/confirmation_k4 \
     --raw-snapshot-cache data/belief_cache/snapshots/confirmation_pool4 \
     --data-dir data/confirmation_records \
     --osm-dir data/relational_grounding_confirmation \
     --baseline-result results/current/confirmation_runner.json \
     --output results/current/confirmation.json
   ```
   See `workflows/refit_corrector.py`, `workflows/compare_confirmation_baselines.py`, `workflows/evaluate_cross_game_portability.py`, and `workflows/evaluate_relation_grounding.py` for the remaining stages.

## Regenerating Paper Figures

Figures 2, 3, 4, and Supplementary Figure 1 can be regenerated offline directly from `scripts/source_data/*.csv`:

```bash
python scripts/plot_figures.py
```

## Additional Analyses

See [`analyses/README.md`](analyses/README.md) for post-review ablations and baseline fidelity scripts (audit-input arms, gating/early-fusion/world-MAP corrector variants, shared-decoder evaluation, baseline hyperparameter sensitivity, official CSP4SDG/BIRD ports, and post-hoc statistical checks).

## License

Released under the [MIT License](LICENSE).
