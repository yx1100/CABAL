# csp4sdg_official: the official CSP4SDG code under our protocol

Post-hoc, descriptive rebuttal analysis. Question: is our adapted CSP4SDG baseline
(Werewolf RIA 48.02, exact 3.36) a faithful, well-tuned version of CSP4SDG?
Approach: run the authors' released code (`official_baselines/CSP4SDG` (clone upstream repo at commit `7662c5c`, or set `CSP_OFFICIAL`), git `7662c5c`,
"Camera Ready Version") with only the LLM endpoint/model swapped, then score it with the paper's metrics.

LLM: `deepseek-v4.1-flash` (OpenAI-compatible endpoint with `thinking` disabled),
temperature 0 as in the official code, openai==0.28.1 in an isolated uv env (`.venv`).
The original uses gpt-4o-mini (code) / gpt-4.1-mini (paper text says this).
Upstream `CSP4SDG` commit `7662c5c` is unmodified.

## What was run

| part | data | LLM stage (cached) | solver (16 proc) | scoring |
|---|---|---|---|---|
| (a) Mafia-UCB | all 44 games (= the 44 used in our paper) | official `build_mafia_constraints.process_game` + official `prompt_head.txt`, one call per official "day" | official `mafia_batch_csp_exp.run_game` (all days, all views) | official `compute_mafia_csp_metrics.py` + our metrics on the objective view, final day |
| (a) Avalon-NLU | all 20 games (= our 20) | official `avalon_llm.process_game(use_ig=True)`, one call per quest | official `avalon_batch_csp_exp.run_game` | official `compute_csp_metrics.py` + our metrics, objective view, final quest |
| (b) Werewolf port | 1100 confirmation games | official Mafia extractor `process_game` + new werewolf `prompt_head.txt`, one call per game-day | official `sdg_framework.SDGModel` + new `werewolf_batch_csp_exp.py` (official style), objective view, final day | our metrics |
| (c) adapted v4.1 | same 1100 games | `baselines/csp4sdg.py` unchanged (1 call/game) | same code, offline cache replay | our metrics |

Our metrics: RIA (pooled per-seat accuracy; "gm" = per-game mean), Macro-F1, Wolf/adversary-F1,
game exact match, NLL and Brier of the posterior marginals, legality of the MAP world
(`legal_world_decoding/decoding_metrics.py`, unchanged). Prediction = the official MAP world
(`best`), probabilities = the official posterior marginals. Paired differences per game:
bootstrap 10k resamples seed 42 (95% CI), sign-flip permutation p (10k, seed 42).

## Deviations from the official code (complete list)

1. **LLM endpoint/model** (`llm_shim.py`): `openai.ChatCompletion.create` is wrapped to target
   the configured endpoint/model (`CABAL_API_URL` / `CABAL_MODEL`), disable thinking mode, and cache each response on disk
   keyed by the request body. Messages and temperature are the official ones. Transient-error retry and
   an abort switch were added in the shim; no endpoint error occurred.
2. **Drivers instead of the batch `__main__`s.** The released batch scripts only loop over
   `{Truth,Lie}/` folders, built from the authors' manual Truth/Lie annotation, which is not released.
   We call the official per-game functions on every game with `cond="ALL"` (threads for the LLM stage,
   multiprocessing for the solver). The official `build_mafia_game_data.py` also needs unreleased
   `*_verdict.json` files (its README usage is also out of date), so `mafia/run_extract.py` calls its helper
   functions (`read_csv/build_players/load_rows/add_deaths/segment/rows_to_transcript`) directly.
3. **Mafia bug fix (needed to run at all):** `build_players` turns the Dallinger network "source" node
   (empty name -> `str(nan)`) into a player `"nan"` with role `mafioso`, adding a phantom mafioso to every game.
   We drop non-player nodes before calling it.
4. **Avalon:** the official `process_game` writes next to the raw file, so raw games were copied into this
   workspace first. Nothing else changed (0 extraction failures).
5. **Werewolf (new, game-specific files only):** `werewolf/werewolf_board.py`, `werewolf/prompt_head.txt`,
   `werewolf/build_werewolf_game_data.py`, `werewolf/werewolf_batch_csp_exp.py`. Details below.
6. **Compute saving (allowed by the coordinator):** for Werewolf only the objective view at the final day is
   solved (the official code solves every day and every private role view; those do not enter our metric).
   For Mafia/Avalon the official `run_game` was run in full.
7. **Extra analyses, reported separately and never mixed into the "official" rows:**
   `public` (Mafia night rows removed), `clean` (paper's name normalisation), `count_unknown`
   (Mafia quota not taken from labels), `pidorder` (tie-break probe). See the Mafia section.

## Findings about the official pipeline that matter for comparison

* **Mafia transcripts include private night chat.** `load_rows` keeps every `info.csv` text/vote row, including
  the 382 mafia-only night-chat lines and 195 night kill votes. Variant `as_released` keeps them (official);
  variant `public` drops night-phase chat/vote rows (`drop_night_rows`), which is the public record CABAL and
  all paper baselines receive.
* **Mafia quota comes from the labels.** `mafia_board.build_schema` counts the true roles, so the solver knows the
  exact mafioso count (CABAL and our baselines only know "1 or 2").
* **Mafia MAP ties are broken by a label-dependent order.** With only hard constraints all legal worlds tie, and the
  MAP is the first enumerated world. The role order in the schema follows the true role of the first listed
  player, and the combinations follow `node.csv` order. Re-ordering the same players by node id (Dallinger
  creates mafia nodes first) raises Strict exact match from 54.5% to 81.8% with identical posteriors
  (`pidorder` probe). So Strict/+Assert MAP numbers on Mafia (and the paper's 0.90 Strict MAP accuracy) are
  tie-break artefacts. With `count_unknown` (worlds = union of 1- and 2-mafioso worlds, enumerated in a
  label-free order) Strict exact is 0%.
* **Mafia hard evidence is partly wrong.** Each official "day" holds two `Death:` lines (night kill + day
  exile), but the prompt says every death is a bystander. 10/140 extracted hard facts (`public`) mark an exiled
  mafioso as bystander, so the true role gets probability 0. This is why every official Mafia NLL is > 1.
* **Released Mafia code does not normalise names.** The LLM sometimes writes first names ("Cory"); the official
  solver then raises and returns an empty posterior for that day and all later days (5/44 final-day failures in
  +HypIG). The paper says IDs are normalised; `clean` applies only that step (`mafia/clean_names.py`: 6 names mapped,
  1 constraint dropped). `clean` removes all failures.
* **Mafia +HypIG = +HypM** in the released code: the Mafia extractor never sets `auto_weight`, so both use the prompt
  weights. Avalon sets `auto_weight=True` on every hypothesis, as the paper describes.
* **Official metric quirk:** `compute_mafia_csp_metrics.py` uses `post.get(p,{}).get(r, 1.0)`, so a true role with zero
  posterior mass counts as marginal accuracy 1.0 (the Avalon script uses 0.0).
* **Game sets.** Mafia: the paper and our study both use all 44 public games. Avalon: the paper says 21 games, the public
  release (and our study) has 20. The paper reports Truth (n = 42 Mafia, 19 Avalon) and Lie (2 + 2) splits by manual
  annotation; the game lists are not released, so we report all games pooled. The paper averages over days/quests;
  our metrics use the final day/quest.

## (b) Werewolf port grounded in the official code

* Solver: official `Mafia/sdg_framework.py` unchanged (SDGModel, A_base = 10000, beta_IG = 1, binary-entropy IG,
  `evaluate_hard_only` for Strict, `evaluate_advanced` otherwise), the official five settings, official MAP
  (`map_world`, copied verbatim from the Mafia script).
* Board (`werewolf_board.py`): 3 werewolf / 1 seer / 1 witch / 1 hunter / 3 villager; good = all non-werewolf roles.
* Extraction: the official Mafia extractor `build_mafia_constraints.process_game` is reused unchanged (one call per
  game-day, `{PLAYERS}` injection, regex JSON parse, 4 retries, empty constraints on failure). Only the prompt is new:
  `werewolf/prompt_head.txt` keeps the official Mafia layout (HARD evidence / SOFT hypotheses / VALID ENUMS /
  OUTPUT JSON), adds the Avalon assertion types for explicit role claims and check results
  (`assert_role_is`, `assert_role_in`), the official vote rule (vote Px -> Py => `hypo_role_in(Px, Py, werewolf)`,
  weight 0.2) and the official chat weights (0.5). It states that chat lines are Chinese ASR transcripts.
* Transcripts (`build_werewolf_game_data.py`): one block per game-day from the public phases only: night deaths, speeches,
  PK speeches, votes, exile, last words, self-explosion, hunter shot.
* As in Avalon (`batch_avalon_llm(use_ig=True)`), every hypothesis gets `auto_weight=True`, so +HypIG / +TurnIG use IG weights
  and +HypM uses the prompt weights.
* The paper's post-processing step (normalise IDs, type-check, de-duplicate within a day) is applied in the solver (`clean`).

**Hard-evidence decision (checked on all 1100 games).** Of 3075 night deaths, 710 are werewolves (witch poison), so a
night victim is never treated as non-werewolf (unlike the official Mafia rule). Exiles reveal no role. Self-explosion
(309 events) => werewolf. The hunter-shot event never records the shooter (`player_id` is null in all 219 events; in 104/219 either
nobody was exiled in that phase or the exiled player is not the hunter), so no hunter fact is available. Hence:
`audited` (main) = hard evidence only from self-explosions, which plays the role of the paper's manual hard-constraint
audit; `raw` = LLM evidence as extracted. LLM evidence audit: 529 extracted facts; 308/309 self-explosions recovered;
195 hunter facts invented from shots (shooter not recorded), most of them wrong; 4 games end with contradictory hard
evidence (official solver returns an empty posterior; scored as failures).

Pilot (20 games): 2.6 calls/game, 0 errors, constraints sane (votes -> 0.2 hypotheses for 96% of vote lines; both
self-explosions recovered). Full run: 3171 game-days, 2757 unique calls (2.5-2.9/game), 1 day returned empty after the
official 4 retries; 17294 assertions and 47367 hypotheses in total.

## Results (objective view, final day/quest; RIA/F1/exact in %; post-hoc descriptive)

Delta columns: setting minus CABAL (per-game paired; bootstrap 95% CI; sign-flip p). Werewolf CABAL = `confirmation.json`
variants.full (v4); Mafia/Avalon CABAL = `cabal` rows in `mafia.json` / `avalon.json` (v4). All CABAL comparisons are
cross-version (official port uses v4.1).

| run | setting | RIA | Macro-F1 | Wolf/adv-F1 | exact | NLL | Brier | fail | dRIA vs CABAL | dExact vs CABAL |
|---|---|---|---|---|---|---|---|---|---|---|
| Werewolf audited (main) | Strict | 27.55 | 21.01 | 37.42 | 0.09 | 1.425 | 0.719 | 0 | -43.80 [-45.3,-42.3] p=0.0001 | -21.00 p=0.0001 |
| Werewolf audited (main) | +Assert | 46.85 | 44.56 | 48.00 | 2.55 | 3.035 | 0.718 | 0 | -24.49 [-26.1,-22.9] p=0.0001 | -18.55 p=0.0001 |
| Werewolf audited (main) | +HypIG | 49.66 | 47.56 | 52.79 | 2.73 | 3.028 | 0.715 | 0 | -21.69 [-23.2,-20.1] p=0.0001 | -18.36 p=0.0001 |
| Werewolf audited (main) | +HypM | 49.66 | 47.58 | 52.39 | 2.73 | 3.029 | 0.715 | 0 | -21.69 [-23.2,-20.2] p=0.0001 | -18.36 p=0.0001 |
| Werewolf audited (main) | +TurnIG | 47.67 | 45.33 | 49.27 | 2.73 | 3.028 | 0.716 | 0 | -23.68 [-25.3,-22.1] p=0.0001 | -18.36 p=0.0001 |
| Werewolf raw LLM evidence | Strict | 27.57 | 20.98 | 37.46 | 0.09 | 2.578 | 0.744 | 4 | -43.78 [-45.3,-42.3] p=0.0001 | -21.00 p=0.0001 |
| Werewolf raw LLM evidence | +Assert | 46.05 | 43.48 | 47.12 | 2.18 | 4.161 | 0.751 | 4 | -25.29 [-26.9,-23.7] p=0.0001 | -18.91 p=0.0001 |
| Werewolf raw LLM evidence | +HypIG | 48.86 | 46.51 | 51.73 | 2.45 | 4.154 | 0.747 | 4 | -22.48 [-24.1,-20.9] p=0.0001 | -18.64 p=0.0001 |
| Werewolf raw LLM evidence | +HypM | 48.65 | 46.35 | 51.03 | 2.36 | 4.155 | 0.748 | 4 | -22.70 [-24.3,-21.1] p=0.0001 | -18.73 p=0.0001 |
| Werewolf raw LLM evidence | +TurnIG | 46.83 | 44.24 | 48.21 | 2.45 | 4.154 | 0.749 | 4 | -24.52 [-26.1,-22.9] p=0.0001 | -18.64 p=0.0001 |
| Mafia as_released (official) | Strict | 88.12 | 81.89 | 71.26 | 50.00 | 1.669 | 0.336 | 0 | +0.48 [-5.8,+6.9] p=0.886 | +9.09 p=0.582 |
| Mafia as_released (official) | +Assert | 88.12 | 81.89 | 71.26 | 50.00 | 1.669 | 0.336 | 0 | +0.48 [-5.8,+6.9] p=0.886 | +9.09 p=0.582 |
| Mafia as_released (official) | +HypIG | 76.01 | 69.99 | 54.76 | 31.82 | 1.579 | 0.318 | 3 | -11.51 [-18.6,-4.6] p=0.0016 | -9.09 p=0.47 |
| Mafia as_released (official) | +HypM | 76.01 | 69.99 | 54.76 | 31.82 | 1.579 | 0.318 | 3 | -11.51 [-18.6,-4.6] p=0.0016 | -9.09 p=0.47 |
| Mafia as_released (official) | +TurnIG | 81.95 | 74.63 | 60.47 | 31.82 | 1.587 | 0.327 | 1 | -5.46 [-12.2,+1.3] p=0.126 | -9.09 p=0.554 |
| Mafia public | Strict | 89.07 | 83.34 | 73.56 | 54.55 | 1.242 | 0.317 | 0 | +1.59 [-4.5,+7.8] p=0.618 | +13.64 p=0.345 |
| Mafia public | +Assert | 89.07 | 83.34 | 73.56 | 54.55 | 1.242 | 0.317 | 0 | +1.59 [-4.5,+7.8] p=0.618 | +13.64 p=0.345 |
| Mafia public | +HypIG | 63.66 | 54.45 | 31.71 | 15.91 | 1.170 | 0.314 | 5 | -23.30 [-31.0,-16.0] p=0.0001 | -25.00 p=0.008 |
| Mafia public | +HypM | 63.66 | 54.45 | 31.71 | 15.91 | 1.170 | 0.314 | 5 | -23.30 [-31.0,-16.0] p=0.0001 | -25.00 p=0.008 |
| Mafia public | +TurnIG | 82.90 | 76.09 | 62.79 | 34.09 | 1.162 | 0.311 | 1 | -4.40 [-11.1,+2.3] p=0.212 | -6.82 p=0.69 |
| Mafia public+clean | Strict | 89.07 | 83.34 | 73.56 | 54.55 | 1.242 | 0.317 | 0 | +1.59 [-4.5,+7.8] p=0.618 | +13.64 p=0.345 |
| Mafia public+clean | +Assert | 89.07 | 83.34 | 73.56 | 54.55 | 1.242 | 0.317 | 0 | +1.59 [-4.5,+7.8] p=0.618 | +13.64 p=0.345 |
| Mafia public+clean | +HypIG | 72.92 | 58.71 | 34.48 | 15.91 | 1.235 | 0.312 | 0 | -14.58 [-19.6,-9.5] p=0.0001 | -25.00 p=0.008 |
| Mafia public+clean | +HypM | 72.92 | 58.71 | 34.48 | 15.91 | 1.235 | 0.312 | 0 | -14.58 [-19.6,-9.5] p=0.0001 | -25.00 p=0.008 |
| Mafia public+clean | +TurnIG | 84.80 | 76.82 | 63.22 | 34.09 | 1.235 | 0.312 | 0 | -2.58 [-8.2,+3.2] p=0.385 | -6.82 p=0.69 |
| Mafia public+clean+count_unknown (leak-free) | Strict | 82.66 | 67.00 | 44.27 | 0.00 | 1.240 | 0.316 | 0 | -5.40 [-11.1,+0.4] p=0.0716 | -40.91 p=0.0001 |
| Mafia public+clean+count_unknown (leak-free) | +Assert | 82.66 | 67.00 | 44.27 | 0.00 | 1.240 | 0.316 | 0 | -5.40 [-11.1,+0.4] p=0.0716 | -40.91 p=0.0001 |
| Mafia public+clean+count_unknown (leak-free) | +HypIG | 72.68 | 58.17 | 33.53 | 15.91 | 1.234 | 0.311 | 0 | -14.91 [-19.9,-9.9] p=0.0001 | -25.00 p=0.008 |
| Mafia public+clean+count_unknown (leak-free) | +HypM | 72.68 | 58.17 | 33.53 | 15.91 | 1.234 | 0.311 | 0 | -14.91 [-19.9,-9.9] p=0.0001 | -25.00 p=0.008 |
| Mafia public+clean+count_unknown (leak-free) | +TurnIG | 80.05 | 64.42 | 40.85 | 4.55 | 1.234 | 0.311 | 0 | -7.17 [-12.2,-1.9] p=0.0097 | -36.36 p=0.0001 |
| Avalon (official) | Strict | 17.50 | 15.50 | 27.50 | 0.00 | 1.523 | 0.762 | 0 | -24.17 [-35.0,-13.3] p=0.0008 | -5.00 p=1 |
| Avalon (official) | +Assert | 31.67 | 29.00 | 80.00 | 0.00 | 2.399 | 0.702 | 0 | -10.00 [-24.2,+3.3] p=0.213 | -5.00 p=1 |
| Avalon (official) | +HypIG | 29.17 | 27.50 | 72.50 | 0.00 | 2.397 | 0.697 | 0 | -12.50 [-25.8,+0.8] p=0.116 | -5.00 p=1 |
| Avalon (official) | +HypM | 29.17 | 27.50 | 72.50 | 0.00 | 2.398 | 0.698 | 0 | -12.50 [-25.8,+0.8] p=0.116 | -5.00 p=1 |
| Avalon (official) | +TurnIG | 31.67 | 29.00 | 80.00 | 0.00 | 2.399 | 0.702 | 0 | -10.00 [-24.2,+3.3] p=0.213 | -5.00 p=1 |

References (same metrics): Werewolf CABAL full 71.34 / exact 21.09 / NLL 0.649 / Brier 0.377; adapted CSP4SDG v4 (paper)
48.02 / 3.36 / 1.715 / 0.675; **adapted CSP4SDG v4.1 (task c, same model as the port) 51.61 / 4.82 / 2.241 / 0.686**
(Macro-F1 49.65, Wolf-F1 52.73). Mafia (game-mean RIA): CABAL 87.72 / 40.91 / 0.255 / 0.162; adapted v4 89.61 / 20.45 / 0.523 / 0.246.
Avalon: CABAL 41.67 / 5.00 / 1.450 / 0.749; adapted v4 27.50 / 0.00 / 2.454 / 0.816.

### Official port vs adapted CSP4SDG on Werewolf (1100 games, paired)

| port setting (audited) | vs adapted v4.1 (same model) | vs adapted v4 (paper row, cross-version) |
|---|---|---|
| +HypIG (best) | RIA -1.95 [-3.37,-0.56] p=0.008; exact -2.09 [-3.45,-0.73] p=0.005; NLL +0.79 | RIA +1.64 [+0.12,+3.12] p=0.03; exact -0.64 p=0.45; NLL +1.31 |
| +HypM | same as +HypIG to 2 decimals | same |
| +Assert | RIA -4.76 p<0.001; exact -2.27 p=0.002 | RIA -1.17 p=0.15 |
| +TurnIG | RIA -3.94 p<0.001; exact -2.09 p=0.005 | RIA -0.35 p=0.66 |

Adapted v4.1 vs adapted v4 (version effect): RIA +3.59 [+2.04,+5.10], exact +1.45 [-0.09,+3.00] p=0.07.

### Official numbers (official metric scripts; mean over all days/quests, objective view, marginal / MAP accuracy)

| | Strict | +Assert | +HypIG | +HypM | +TurnIG |
|---|---|---|---|---|---|
| Paper, Mafia Obj (Truth, gpt-4.1-mini) | 0.70/0.90 | 0.70/0.90 | 0.73/0.76 | 0.73/0.76 | 0.72/0.79 |
| Ours, Mafia as_released (all 44) | 0.71/0.89 | 0.71/0.89 | 0.73/0.78 | 0.73/0.78 | 0.72/0.77 |
| Ours, Mafia public | 0.71/0.90 | 0.71/0.90 | 0.73/0.75 | 0.73/0.75 | 0.72/0.79 |
| Paper, Avalon Obj (Truth) | 0.28/0.24 | 0.33/0.29 | 0.34/0.30 | 0.33/0.31 | 0.34/0.29 |
| Ours, Avalon (all 20) | 0.23/0.17 | 0.29/0.24 | 0.29/0.25 | 0.29/0.25 | 0.29/0.25 |

The Mafia reproduction matches the paper within 0.02; Avalon is 0.04-0.06 lower (different LLM; Truth split unavailable).
Files: `results/official_metrics_*.{json,csv}`.

## Interpretation

* Werewolf: the official code, ported with only game-specific files, peaks at RIA 49.66 / exact 2.73 (+HypIG). This is
  1.6 points above our paper's adapted row (48.02, v4) and 2.0 points below the adapted code under the same v4.1 model
  (51.61). The adapted baseline is therefore not a weakened CSP4SDG; if anything it is slightly stronger. Both stay
  ~20 RIA / ~18 exact points below CABAL full. The official posteriors are poorly calibrated (NLL ~3.0) because
  A_base = 10000 turns every assertion into a near-hard constraint.
* Mafia: no official setting beats CABAL on RIA except Strict/+Assert, whose MAP is the tie-break artefact described
  above (identical posteriors, no LLM information; exact drops to 0% once the count/order leak is removed). Every
  official Mafia NLL (>1.1) is far above CABAL's 0.255 because of the "every death is a bystander" evidence.
  Leak-free main row (public + clean + count_unknown, +TurnIG best): RIA 80.05 vs CABAL 87.72 (-7.2, p=0.01).
* Avalon: best official RIA 31.67 (+Assert/+TurnIG) vs CABAL 41.67 (-10.0, CI [-24.2,+3.3], n=20) and adapted v4 27.50.

## Reproduce

```
# Mac (LLM stage, fills ./cache; re-runs are cache hits)
.venv/bin/python mafia/run_extract.py public ; .venv/bin/python mafia/run_extract.py as_released
python mafia/clean_names.py mafia/constraints_public/ALL mafia/constraints_public_clean/ALL   # likewise as_released
.venv/bin/python avalon/run_extract.py 20
python werewolf/build_werewolf_game_data.py werewolf/games/ALL ; .venv/bin/python werewolf/run_extract.py 16
(cd adapted_v41 && PYTHONDONTWRITEBYTECODE=1 python run.py extract 8)
# Offline CSP solver & scoring (set OFFICIAL_CSP4SDG_ROOT and CABAL_ROOT as needed)
python solve_official.py mafia mafia/constraints_<v>/ALL results/mafia_<v>.jsonl [count_unknown] 16
python solve_official.py avalon avalon/constraints/ALL results/avalon.jsonl x 16
PYTHONPATH=<official>/Mafia:. python werewolf/werewolf_batch_csp_exp.py werewolf/games/ALL werewolf/constraints/ALL \
    werewolf/results/ww_<audited|raw>.jsonl <audited|raw> final_only 16
python adapted_v41/run.py solve adapted_v41/solve_v41.json 16
# scoring
python score.py <werewolf|mafia|avalon> <results.jsonl> scores/<name>.json [csp4sdg_adapted_v41=scores/adapted_v41_per_game.json]
python adapted_v41/score.py adapted_v41/solve_v41.json scores/adapted_v41_summary.json scores/adapted_v41_per_game.json
```
The pid-order probe is `mafia/constraints_public_clean_pidorder` (same constraints, player list sorted by node id).

## LLM calls (`deepseek-v4.1-flash`, 0 errors)

Unique requests: Mafia 233 (both variants), Avalon 87, Werewolf port 2757 (incl. 52 pilot), adapted v4.1 1101
(1100 games + 1 truncation retry). Total ~4180. Caches: `cache/` (52 MB) and `adapted_v41/cache/`.

## Open issues

* Paper's Truth/Lie game lists are unpublished; Avalon has 20 public games vs 21 in the paper.
* Werewolf port prompt is ours (written to mirror the official prompts); a different prompt could move the port by a
  few points. The adapted-vs-port gap (about 2 RIA) is small relative to the gap to CABAL (about 20 RIA).
* Mafia/Avalon CABAL and adapted rows are v4; only the Werewolf comparison has a same-model (v4.1) adapted control.

