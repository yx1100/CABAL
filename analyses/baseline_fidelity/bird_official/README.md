# bird_official: BIRD re-run with the authors' official code (post-hoc, descriptive)

## What was run
Official repo: CogComp/BIRD, commit `9ee5d55` (2025-03-03), copied to `official_code/`.
LLM: `deepseek-v4.1-flash` via OpenAI-compatible endpoint (thinking disabled) in place of Llama-3.1-70B/vLLM.
Games: fixed random subset of 300 confirmation games, `random.Random(2030).sample(sorted(ids of cabal/experiments/confirmation_1100.json), 300)`. Pilot = first 30 of that list. The pilot cost 19.5 calls/game for inference, the per-game work is long-context, so the pilot check used a 300-game subset before running the full 1100-game set in `bird_tuned/`.

Werewolf in BIRD's data format (`data/werewolf_roles.json`, `make_scenarios.py`): five one-vs-rest scenarios, one per role. They share one generic scenario text (9-player game, public record only, claims may be lies, deaths do not reveal roles). Statement: "The target player is {a werewolf / the seer / the witch / the hunter / a villager}." Opposite statement: "... is not ...". The additional condition for player k is "The target player is Pk; the public game record above is everything known about Pk". The record is the same public timeline every adapted baseline receives (`baselines/base.py:build_game_context`: speeches, last words, votes, eliminations, announced deaths, with no hidden roles).

Pipeline:
1. `run.scenario_analysis` was run unmodified. It covers abductive sentences (2x2 calls at temperature 1), factor structuring, extension, reranking and value completion (temperature 0.15), then factor-outcome mapping (3 samples at temperature 0.7, 2/3 vote) and pruning. Per role it ran once at the scenario level. The resulting factors per role were werewolf 3, seer 4, witch 3, hunter 5, villager 6.
2. `run.scenario_train` was run unmodified to learn the CPT. Settings: 128 LLM-labelled complete-information samples at temperature 0.7 with max_tokens 256, SGD lr 1e-2, 20 epochs, batch 4, MSE + 10 x margin loss. The valid samples per role were 126/124/123/105/109 of 128. No game labels are used anywhere, from either the development or the confirmation set. BIRD's CPT is trained only on LLM coarse labels.
3. Inference used the official condition-to-factor entailment: the official system prompt and few-shot turns (captured verbatim from `scenario_inference.py`), 3 samples at temperature 0.7, values shuffled per call, a 2/3 majority vote, and official self-reflection at temperature 0.15.
4. Deduction used the official `calculate_prob_for_sent` (`evaluation/evaluation_probability_calculation.py`): the CPT output is averaged over all complete factor assignments that contain the implied values. If no value is implied, the cell is Unknown and gets p=0.5.
5. The 5 one-vs-rest P(statement) values per player were normalised, publicly confirmed roles were set to one-hot, and the assignment was decoded with `decode_constrained` (quota plus confirmed roles). We report two normalisations: `plain` (p_r / sum, the primary result) and `prior` (p_r * quota_r, a sensitivity check).

We also re-ran our adapted BIRD (`baselines/bird.py`, unchanged) under v4.1 on the same 300 games.

## Deviations from official code (all forced by the task or the endpoint)
| # | Change | Why |
|---|---|---|
| 1 | `utils/utils.py` replaced. It sends the same messages to an OpenAI-compatible `chat/completions` endpoint instead of a Llama chat template to vLLM completions, with the same temperature and max_tokens. Responses are cached, and repeated identical prompts get distinct cache entries via an occurrence counter. `random` and `torch` are seeded (2030) in `run_official.py`. | Uses the shared API backbone. The seeding makes an exact offline replay possible. |
| 2 | Entailment calls are batched. One call per (game, role scenario) covers all 9 target players and all factor lists of that scenario, with JSON output and max_tokens 4096. Official code makes one call per (condition sentence, factor). The rules, few-shot turns, number of samples, temperatures, 2/3 vote, retries (5) and reflection are unchanged. | Unbatched cost would be about 3 samples x ~21 factors x 9 players, i.e. roughly 600+ long-context calls per game. Batched cost is about 20 per game. |
| 3 | The reflection call is batched per (game, role). The condition sentence is the record plus a pointer to Pk, so the record is included once. | Same reason as #2. |
| 4 | Reflected values not copied verbatim are dropped. Official code would leave them in, which makes the whole condition Unknown. | This is lenient toward BIRD. |
| 5 | Five binary scenarios are combined by normalisation and quota decoding. BIRD itself is binary. | The task requires role marginals. |
No hyperparameter of BIRD was tuned. The factor scenarios were written once, before any results were seen.

## Results (300 games, post-hoc descriptive)
| Method | RIA | Macro-F1 | Wolf-F1 | Exact | NLL | Brier |
|---|---|---|---|---|---|---|
| BIRD official (plain norm) | 43.96 | 38.42 | 42.89 | 1.33 | 1.442 | 0.722 |
| BIRD official (quota-prior norm) | 44.04 | 38.56 | 43.33 | 2.00 | 1.346 | 0.684 |
| BIRD adapted, v4.1 rerun | 34.44 | 27.91 | 38.33 | 0.33 | 1.414 | 0.719 |
| BIRD adapted, v4 locked (same games) | 38.41 | 34.91 | 41.78 | 0.33 | 1.404 | 0.715 |
| CABAL full, v4 locked (same games) | 71.89 | 73.13 | 68.89 | 22.33 | 0.626 | 0.364 |

For reference, a uniform random legal assignment has an expected RIA of 21/81 = 25.9%. Macro-F1 and Wolf-F1 in the table are pooled over players. The paired tests below use per-game values.

Paired differences, with per-game 10k bootstrap 95% CI (seed 42) and sign-flip permutation p:
- **Official BIRD (plain) - CABAL full** (cross-version, v4.1 vs v4): RIA -27.9 [-30.5, -25.3]; Macro-F1 -34.7 [-37.6, -31.7]; Wolf-F1 -26.0 [-29.6, -22.3]; Exact -21.0 [-26.0, -16.3]; NLL +0.816; Brier +0.358. All p = 1e-4.
- Adapted BIRD v4.1 - CABAL full: RIA -37.4 [-40.3, -34.6]. All metrics p = 1e-4.
- **Official - adapted, both v4.1:** RIA +9.5 [+7.0, +12.1] (p = 1e-4); Macro-F1 +10.5 (p = 1e-4); Wolf-F1 +4.6 (p = 0.016); Exact +1.0 (p = 0.38); NLL +0.028 (worse, p = 1e-4); Brier +0.004 (p = 0.20).
- Adapted v4.1 - adapted v4: RIA -4.0 [-6.2, -1.7] (p = 6e-4). Under v4.1, 87/300 adapted games fall back to uniform beliefs because the entailment JSON fails to parse (`no_valid_factor_observations`). Under v4 none of the 300 did.

Diagnostics: 60.4% of the (player, role) cells are Unknown (p=0.5). By role: werewolf 88%, seer 45%, witch 93%, hunter 75%, villager 2%. The cause is that BIRD's strict entailment rule plus the 2/3 vote seldom maps a public record onto abstract abductive factors. Many of those factors also refer to facts that are hidden during play (for example, "later confirmed as villager"). Most of the signal therefore comes from the seer and villager scenarios.

## LLM calls (0 errors)
Factor generation 162; CPT labelling 1,270 (199/214/222/337/298); entailment and reflection 5,879 (pilot 585 + 5,294), i.e. 19.6 per game; adapted v4.1 304. Total about 7,600 calls. The adapted pilot used another 34.

## Reproduce
Online stage (fills `cache/`): run `make_scenarios.py data`. Then run `run_official.py run.scenario_analysis ...` and `run_official.py run.scenario_train ... --start i --end i+1` for i in 0..4. Set `BIRD_CACHE_DIR=cache/official`. Then run `infer_werewolf.py llm --workers 18` and `adapted_v41.py`.

Offline replay & evaluation (with `BIRD_OFFLINE=1`): the CPT replay into `replay/` matched the online run (max |Δpara| = 1.2e-7), and `adapted_v41.py --offline` gave identical predictions. Then run `infer_werewolf.py eval` and `compare.py`, which writes `out/summary.json`. Set `CABAL_ROOT` and `OFFICIAL_BIRD_ROOT` as needed.

Files: `out/eval_rows.json` (per-game official BIRD raw p, marginals, predictions), `out/mappings/` (raw entailment and reflection responses), `out/*_w_factors*.json` (official factor and CPT artifacts), `out/summary.json`.

## Update 2026-10-27: all 1100 games
The same pipeline and artifacts were run on the remaining 800 confirmation games (`infer_werewolf.py llm --subset 1100`, 0 failed games; output `out/eval_rows_1100.json`). The 300-game subset was used only because of the same-day deadline.
- 1100 games, plain normalisation: Unknown 60.3%, RIA 44.21, Macro-F1 39.38, Wolf-F1 41.82, Exact 1.00, NLL 1.443.
- vs CABAL full (cross-version): RIA -27.13 [-28.52, -25.72], Exact -20.09; p = 1e-4.
- vs adapted BIRD, v4 locked (cross-version): RIA +6.55 [+5.24, +7.88].
- About 16.5k more inference calls. A variant with a Werewolf-specific scenario text is in `../bird_tuned`.
