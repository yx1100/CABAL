# audit_arms: what should the language auditor read?

This is a post-hoc descriptive analysis on the 1100 confirmation games (`cabal/experiments/confirmation_1100.json`). It tests invariant I1, which says the auditor reads the raw public record and never a structured relational summary. It also asks which parts of the record carry the signal.

## Arms
Every arm uses `deepseek-v4.1-flash` (OpenAI-compatible endpoint via `CABAL_API_URL` / `CABAL_MODEL`) with thinking disabled, K=4 samples, temperature 1.0, max_tokens 2048, JSON mode and one schema-repair call. Pooling is the production rule: the mean of the K belief matrices, with `ess = 1 + (n-1)(1 - mean pairwise TV)` (`score_raw_global_audit_pool`). All arms use the same model version, so every arm-vs-arm comparison is within-version.

| Arm | Prompt | user_id prefix |
|---|---|---|
| R raw | production `build_raw_global_audit_prompt` (byte-identical: its v4 cache keys hit the locked `belief_cache/api/confirmation` cache) | `audit-sample-` |
| O raw+OSM | `build_global_audit_prompt`: timeline with inline OSM acts plus the final G_t aggregates (pilot arm "osm") | `osm-audit-` |
| T raw+topology | `build_raw_global_audit_prompt(graph=G_t)`: raw timeline plus G_t aggregates (pilot arm "topology") | `topology-audit-` |
| S speech-only | raw prompt on a filtered view, see below | `speech-audit-` |
| A actions-only | raw prompt on a filtered view, see below | `action-audit-` |
| SC | legacy `baselines/cot.py:infer_cot_sc` (K=4, T=1.0, vote fractions +0.5 smoothing, quota decoding) | `cot-sc-sample-` |

O and T read the retained confirmation OSM outputs in `data/relational_grounding_confirmation`. **These outputs were extracted with deepseek-v4-flash, not v4.1.** Only the audit call runs under v4.1. As in the pilot, the G_t used is the stored one, not a re-normalized replay.

**S removes:** each phase's `votes` list, each phase's `result` (the VOTING/PK_VOTING `{'eliminated': k}` line) and every `elimination` event. **S keeps:** discussion and PK speeches, last words, night-death announcements (`message` and `death` events), `werewolf_suicide` and `hunter_shoot`. Who was voted out can still be inferred from last-words markers and later speech.

**A removes:** each phase's `speeches` list and every `last_words` event. **A keeps:** votes, vote results, eliminations, death announcements, werewolf self-explosion and hunter shots.

S and A use the production raw prompt with one sentence appended to rule 2, saying which material was removed (`ARM_NOTE` in `run_arms.py`). Nothing else in the prompt changes. No arm hit the 24,000-character truncation.

## Read-outs
Evaluation uses the repository modules (`evaluate_arms.py`). For each arm, the locked `confirmation_pool4` snapshot is copied with `dhi_beliefs`, `ess` and `pool_size = n_parsed` replaced. `validated_raw_first_osm_results` then rebuilds the mechanical and OSM snapshot through `build_snapshot`. That rebuild recomputes the belief columns (15+R … 15+2R) and the normalized-entropy column of `node_features` from the new beliefs. The gate reads `ess/pool_size` directly. There are three read-outs:
- **lang**: Language + quota decoding (the `dhi_only` path, `decode_constrained` under quota and publicly confirmed roles).
- **lean**: the retained `confirmation_k4` corrector ensemble (seeds 42/43/44) with `without_relations=True`.
- **full**: the corrector with relations, log-pooled with lean (weight from `cabal_config.json`), which is exactly CABAL "full".

**Parity check.** Run with the unchanged v4 snapshots, this script reproduces `results/current/confirmation.json` exactly: full 71.34 / 72.54 / 68.30 / 21.09, lean 70.49, dhi_only 66.21 (row LOCKED). An offline replay of the whole v4.1 cache reproduced every per-game belief and prediction bit-for-bit, using 0 API calls.

## Results (1100 games; RIA, Macro-F1 and Wolf-F1 pooled; exact match in %; NLL and Brier on marginals)

| Arm | read-out | RIA | Macro-F1 | Wolf-F1 | Exact | NLL | Brier |
|---|---|---|---|---|---|---|---|
| LOCKED (v4) | lang / lean / full | 66.21 / 70.49 / 71.34 | 67.80 / 71.69 / 72.54 | 62.76 / 67.91 / 68.30 | 12.73 / 20.00 / 21.09 | 1.098 / .679 / .649 | .468 / .388 / .377 |
| R raw | lang / lean / full | **65.88** / 70.05 / 70.56 | 67.85 / 71.44 / 71.86 | 61.82 / 67.06 / 68.18 | 12.27 / 18.91 / 19.64 | .862 / .673 / .645 | .460 / .392 / .380 |
| O raw+OSM | lang / lean / full | 63.99 / 66.71 / 68.23 | 65.50 / 67.84 / 69.05 | 60.36 / 64.33 / 66.24 | 10.27 / 14.73 / 16.55 | .918 / .739 / .710 | .489 / .425 / .412 |
| T raw+topology | lang / lean / full | 64.75 / 68.73 / 69.97 | 66.72 / 70.12 / 71.07 | 60.27 / 65.64 / 67.30 | 10.73 / 16.91 / 19.36 | .876 / .692 / .670 | .468 / .403 / .392 |
| S speech-only | lang / lean / full | 64.24 / 69.22 / 70.33 | 66.28 / 70.84 / 71.64 | 58.91 / 65.73 / 67.18 | 9.18 / 16.36 / 18.73 | .872 / .681 / .653 | .467 / .399 / .385 |
| A actions-only | lang / lean / full | 35.38 / 46.55 / 57.34 | 28.77 / 40.40 / 55.17 | 47.18 / 56.21 / 60.06 | 0.09 / 1.45 / 7.55 | 1.472 / 1.244 / 1.019 | .724 / .639 / .546 |
| SC (v4.1) | — | 67.13 | 68.51 | 64.27 | 15.27 | .942 | .469 |

Locked CoT-SC under v4 scored 67.40 RIA.

### Paired differences (RIA points, left minus right; 10k paired bootstrap seed 42, 95% CI; sign-flip permutation p)

| Comparison | lang | lean | full |
|---|---|---|---|
| R − O | +1.89 [+0.78, +2.99] p=.001 | +3.34 [+2.32, +4.38] p<.001 | +2.32 [+1.42, +3.24] p<.001 |
| R − T | +1.13 [+0.08, +2.22] p=.039 | +1.32 [+0.37, +2.30] p=.008 | +0.59 [−0.25, +1.41] p=.17 |
| R − S | +1.64 [+0.65, +2.67] p=.002 | +0.83 [−0.13, +1.78] p=.10 | +0.22 [−0.64, +1.09] p=.62 |
| R − A | +30.49 [+29.07, +31.93] | +23.51 [+22.09, +24.91] | +13.21 [+11.92, +14.48] (all p<.001) |
| R − SC | −1.25 [−2.43, −0.04] p=.046 | +2.92 [+1.58, +4.27] p<.001 | +3.42 [+2.05, +4.85] p<.001 |
| R(v4.1) − LOCKED(v4) | −0.33 [−1.52, +0.87] p=.58 | −0.44 [−1.61, +0.72] p=.46 | −0.79 [−1.89, +0.28] p=.16 |

For R − O, Macro-F1, NLL and Brier all favor R in every read-out; for example, lang NLL is −0.056 [−0.066, −0.046]. For corrected R (full) vs SC: Macro-F1 +3.35 [+1.96, +4.79], Wolf-F1 +3.91 [+2.03, +5.82], exact +4.36 [+1.64, +7.18], NLL −0.297, Brier −0.088. `tables.txt` holds the paired CIs for every metric, and `results.json` holds per-game rows for every arm and read-out.

## Interpretation
1. **I1 is supported.** Adding OSM structure to the audit prompt lowers accuracy (R − O = +1.9 RIA under lang). Adding the relational tally alone also lowers it (R − T = +1.1). Calibration gets worse in both cases. The 100-game dev pilot pointed the same way (−2.3 and −1.7) but was inconclusive; at n=1100 both gaps are significant.
2. **Speech carries almost all of the signal.** Removing speech costs 30 RIA points, and the audit then falls near the quota prior. Removing votes costs 1.6 RIA under lang, and the gap shrinks to +0.2 (not significant) after correction. The corrector's mechanical vote channel recovers what the auditor loses. This matches the design: votes enter late through the vote graph.
3. **SC vs Language-only.** Before correction, SC is slightly ahead of the raw audit (−1.25, borderline). Its pooled audit has much better NLL (−0.08). Corrected CABAL beats SC by +3.4 RIA.
4. **v4 vs v4.1.** R under v4.1 is statistically indistinguishable from the locked v4 audit. The v4.1 numbers are therefore a fair within-version re-run.

## Caveats
- The correctors were trained on development audits from the R-style (raw) prompt under v4. The lean and full read-outs for O, T, S and A are therefore off-distribution for the corrector, and this favors R. The lang read-out has no such bias and is the clean test of I1.
- O and T use OSM extracted under v4 (cross-version input), as noted above.
- Paired CIs are per-game means. Pooled Macro-F1 and Wolf-F1 in the main table follow the paper's aggregation. No multiplicity correction was applied across the 18 comparisons. The R − O, R − A and corrected R − SC gaps stay significant under Holm correction; the borderline cases are R − T under lang (p=.039) and R − SC under lang (p=.046).

## LLM usage
26,989 calls to `deepseek-v4.1-flash` (OpenAI-compatible endpoint via `CABAL_API_URL` / `CABAL_MODEL`) in total: a 30-game pilot of all six arms (733 calls, about 24.4 calls/game) and the full run (26,256 calls). There were 0 failed or unparsed games. Mean prompt length was R 10.3k, O 12.3k, T 11.2k, S 9.8k and A 1.5k characters. 4–5 games per arm had only 3 of 4 samples parse. The full run used 32 concurrent requests; it took about 2.5 h.

## Reproduce
```
# LLM stage (requires CABAL_API_KEY / CABAL_API_URL; cache makes reruns free)
python -B run_arms.py --arms R,O,T,SC,S,A --workers 32          # writes out/*.jsonl, cache/
# Offline bit-exact replay from cached responses
python -B run_arms.py --offline --out-dir replay
python -B evaluate_arms.py --arm-dir out --output results.json
```
Files: `run_arms.py`, `evaluate_arms.py`, `out/*.jsonl` (per-game pooled beliefs and the per-sample beliefs), `cache/` (v4.1 responses), `results.json`, `tables.txt`, `subset_550_seed2030.json` (prepared but unused, since all arms ran on all 1100 games), `logs/`.
