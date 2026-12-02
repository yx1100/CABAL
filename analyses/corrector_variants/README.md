# corrector_variants: tests of the late, separately gated corrector design

Post-hoc descriptive analysis for the rebuttal. LLM calls used: **0**. Everything is replayed offline from the retained K=4 snapshots and grounding files.

## What was run

This analysis reuses the core repository modules while injecting `code/residual_corrector.py`, which adds two opt-in constructor flags to `GRCModel`:

- `gating` is `"separate"` (default), `"none"` or `"shared"`.
- `fusion` is `"late"` (default) or `"early"`.

With the defaults, the code path is the same as the locked code. `code/variants.py` trains and evaluates the variants.

**Default check.** I ran `workflows/evaluate_confirmation.py` from the copy on the retained `confirmation_k4` checkpoints. It reproduces the locked `confirmation.json`: every variant and every per-game terminal metric is identical, and NLL/Brier differ by at most 1e-8. Full model: RIA 71.34, exact 21.09.

**Training recipe.** Same as `refit_corrector.py`: dev600 `dev600_pool4` snapshots, `data/relational_grounding`, hidden 32, 2 layers, AdamW with lr 1e-3 and weight decay 1e-4, batch 16, seeds 42/43/44. The staged schedule is 21 mechanical epochs (`without_relations=True`), then 9 epochs where only `osm_*` parameters train.

**Evaluation.** Same as `evaluate_confirmation.py`, on the 1100 confirmation games: average the marginals of the 3 seed models, then run quota/confirmed-role decoding once. Paired comparisons use 10k bootstrap resamples (seed 42) for 95% CIs and a 10k sign-flip permutation test for p. Differences are variant minus reference. The p-values are not Holm-corrected.

| name | definition |
|---|---|
| full | retained locked checkpoints |
| full_retrained | my driver, default flags, retrained in this environment |
| lean_mechanical_only | retained checkpoints with `without_relations=True`, which is exactly the stage-1 model |
| full_test_time_without_dhi | the existing ablation: language removed only at test time |
| V1 `v1_no_language` | staged recipe with `without_dhi=True` in both training stages and at evaluation. The corrector sees the quota prior, vote relations and semantic relations, but no language beliefs. This is the existing flag, so player gates are fixed at 1, as in the existing test-time ablation |
| V2 `v2_ungated` | staged recipe; mechanical and semantic gates fixed at 1, both unary and pairwise |
| V3 `v3_shared_gate` | staged recipe; one gate network (`gate`) whose input is `[x_mech + x_sem, global features]`. Its per-player value scales both branches' residuals and pairwise terms. The gate stays trainable in stage 2 so it can learn from semantic relations; that also lets stage 2 change how the mechanical branch is weighted |
| V4 `v4_early_fusion_{30,21}ep` | one encoder, one residual head and one pairwise set over vote and semantic edges together. Node features are the mechanical ones plus the semantic signal columns; the epistemic columns 2–3 stay excluded, as in the OSM branch. One gate. Trained jointly from scratch in a single stage. **The main V4 result is 30 epochs** (= 21 + 9); 21 epochs is also reported |
| V5 `*__world_map` | no retraining. Average the legal-world posteriors (`exp(assignment_log_probs)`) of the 3 seed models and take the argmax world, instead of quota-decoding the product of averaged marginals. Marginals, and therefore NLL/Brier, are identical by construction |

## Werewolf confirmation (n=1100)

| variant | RIA | Macro-F1 | Wolf-F1 | exact | NLL | Brier |
|---|---|---|---|---|---|---|
| Language+quota (`dhi_only`) | 66.21 | 67.80 | 62.76 | 12.73 | 1.0981 | 0.4681 |
| CABAL full (locked) | 71.34 | 72.54 | 68.30 | 21.09 | 0.6488 | 0.3769 |
| full_retrained | 71.34 | 72.54 | 68.30 | 21.09 | 0.6488 | 0.3769 |
| lean (mechanical only) | 70.49 | 71.69 | 67.91 | 20.00 | 0.6794 | 0.3880 |
| language removed at test only | 54.85 | 52.02 | 55.76 | 5.82 | 1.0482 | 0.5643 |
| V1 retrained without language | 63.55 | 63.67 | 62.24 | 13.45 | 0.8190 | 0.4654 |
| V2 ungated | 70.51 | 71.81 | 67.52 | 20.45 | 0.6542 | 0.3807 |
| V3 shared gate | 71.38 | 72.61 | 68.45 | 21.64 | 0.6486 | 0.3762 |
| V4 early fusion, 30 ep | 70.16 | 71.60 | 66.61 | 19.18 | 0.6675 | 0.3877 |
| V4 early fusion, 21 ep | 70.62 | 71.99 | 67.15 | 19.36 | 0.6660 | 0.3871 |
| V5 world-MAP decoding (full) | 71.66 | 72.80 | 68.64 | 23.73 | 0.6488 | 0.3769 |
| V5 world-MAP decoding (lean) | 70.90 | 72.14 | 68.45 | 21.82 | 0.6794 | 0.3880 |

Paired differences in points: 95% CI, permutation p.

| variant | RIA vs full | exact vs full | RIA vs Language+quota | exact vs Language+quota |
|---|---|---|---|---|
| lean | −0.85 [−1.70, −0.01] p=.050 | −1.09 [−3.09, +0.91] | +4.28 [+3.27, +5.30] | +7.27 [+5.09, +9.45] |
| V1 no language | −7.80 [−9.13, −6.45] p<.001 | −7.64 [−10.18, −5.18] | **−2.67 [−4.21, −1.09] p<.001** | +0.73 [−1.91, +3.45] |
| V2 ungated | **−0.84 [−1.35, −0.33] p=.002** | −0.64 [−1.91, +0.64] | +4.29 [+3.14, +5.44] | +7.73 [+5.18, +10.27] |
| V3 shared gate | +0.04 [−0.28, +0.37] p=.83 | +0.55 [−0.27, +1.45] | +5.17 [+4.02, +6.36] | +8.91 [+6.45, +11.45] |
| V4 early, 30 ep | **−1.18 [−2.14, −0.24] p=.016** | −1.91 [−4.00, +0.18] | +3.95 [+2.77, +5.18] | +6.45 [+4.00, +9.00] |
| V4 early, 21 ep | −0.73 [−1.62, +0.15] p=.11 | −1.73 [−3.73, +0.27] | +4.40 [+3.29, +5.56] | +6.64 [+4.36, +9.00] |
| V5 world-MAP (full) | +0.31 [−0.19, +0.81] p=.24 | **+2.64 [+1.45, +3.91] p<.001** | +5.44 [+4.21, +6.69] | +11.00 [+8.45, +13.55] |

Macro-F1 and Wolf-F1 CIs for every row, plus the world-MAP version of every variant, are in `results/werewolf_tables.md`.

Findings:

1. **Language dominates.** A corrector retrained without language reaches only 63.55 RIA. That is 2.67 points below Language+quota and 7.80 points below full. Retraining recovers 8.7 of the 16.49 points lost by removing language only at test time, so the paper's −16.49 overstates the no-language gap. The retrained gap still shows that relations plus quota cannot replace the language backbone.
2. **Gating helps slightly.** Fixing both gates at 1 costs 0.84 RIA (CI excludes 0) and raises NLL from 0.6488 to 0.6542.
3. **"Separate" gating is not supported on Werewolf.** A single shared gate performs the same as two separate gates: +0.04 RIA [−0.28, +0.37]. The data back "gated" but not "separately gated" as a necessary design choice.
4. **Late fusion beats early fusion at equal epochs.** Single-branch early fusion with the same 30 epochs loses 1.18 RIA (CI excludes 0), with worse NLL. At 21 epochs the loss is 0.73 and the CI includes 0.
5. **World-MAP decoding raises exact match.** Decoding the MAP of the member-averaged legal-world posterior gives +2.64 exact-match points (CI excludes 0) and a non-significant +0.31 RIA. The current decoder is not the best choice for exact match.

## Mafia (44 games, 5-fold OOF, same recipe as `evaluate_cross_game_portability.py`)

| variant | RIA | Macro-F1 | adversary-F1 | exact | NLL | Brier | RIA vs full |
|---|---|---|---|---|---|---|---|
| Language+quota | 86.70 | 78.39 | n/a* | 36.36 | 0.5498 | 0.1747 | −0.83 [−2.46, +0.81] |
| full (locked = retrained) | 87.65 | 79.74 | 67.09 | 40.91 | 0.2552 | 0.1618 | 0 |
| lean | 88.36 | 81.00 | 69.18 | 43.18 | 0.2585 | 0.1638 | +0.82 [−0.40, +2.39] |
| test-time no language | 85.04 | 73.17 | 55.32 | 20.45 | 0.2858 | 0.1902 | −2.88 [−7.19, +1.36] |
| V1 no language | 89.07 | 81.72 | 70.13 | 36.36 | 0.2573 | 0.1631 | +1.45 [−1.71, +4.76] |
| V2 ungated | 87.17 | 78.96 | 65.82 | 36.36 | 0.2627 | 0.1701 | −0.73 [−3.40, +2.21] |
| V3 shared gate | 86.94 | 79.08 | 66.26 | 38.64 | 0.2625 | 0.1703 | −0.68 [−2.95, +1.55] |
| V4 early, 30 ep | 89.31 | 82.88 | 72.39 | 45.45 | 0.2352 | 0.1504 | +1.70 [−1.56, +5.28] |
| V4 early, 21 ep | 89.07 | 82.25 | 71.25 | 45.45 | 0.2537 | 0.1585 | +1.46 [−0.29, +3.49] |

Every CI against full includes 0. With 44 games, the Mafia data neither support nor contradict the design choices. On Mafia, V1 and V4 have higher point estimates than full, so the Werewolf ordering does not carry over. \*The stored Language+quota Mafia rows report adversary-F1 = 0, the same as in the locked `mafia.json`. This looks like an artifact of how that metric was computed for the stored rows, not a real value. All tables are in `results/mafia_tables.md`.

## Deviations and caveats

- **Environment.** Run on CPU PyTorch (single-threaded per job via `OMP_NUM_THREADS=1`).
- **Retraining difference.** Under this torch, the original `refit_corrector.py` (seed 42) differs from the retained checkpoint by up to 0.25 in the pairwise-potential weights. The driver matches that script run to within 1e-3, so the driver reproduces the recipe. The gap does not reach the outputs: `full_retrained` reproduces every locked confirmation metric, and NLL differs by 5e-6. On Mafia the retrained full model also equals the locked 87.65.
- **Full model pooling.** For Werewolf, "full" in `evaluate_confirmation.py` is a log pool with weight 1.0, which equals the uncalibrated output, so all variants are evaluated through the uncalibrated path. Mafia uses `evaluate_grc_runs`, as the original evaluator does.
- **V1 gates.** V1 reuses the existing `without_dhi` flag, so its gates are fixed at 1. A V1 with learned gates was not run.
- **Design choices for V3 and V4.** The V3 gate input and V4 feature set described above are specific choices. Other designs could give different numbers.
- **Statistics.** All numbers are post-hoc, single runs of 3 seeds each, with no multiple-comparison correction.

## Files

- `code/residual_corrector.py`: the flagged model.
- `code/variants.py`: `train` / `evaluate` / `mafia` subcommands.
- `code/run_train.sh`: runs 18 parallel training jobs.
- `code/tables.py`: builds the tables.
- `results/werewolf_variants.json`, `results/mafia_variants.json`: metrics plus paired tests vs full and vs `dhi_only`.
- `*.per_game.json`: per-game terminal metrics.
- `results/original_refit_torch291.json`: output of the original-script refit check.
## Reproduce

```bash
cd analyses/corrector_variants
bash code/run_train.sh
python code/variants.py evaluate --output results/werewolf_variants.json
python code/variants.py mafia --output results/mafia_variants.json
python code/tables.py results/werewolf_variants.json
```
