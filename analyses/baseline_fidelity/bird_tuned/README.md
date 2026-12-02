# bird_tuned: official BIRD with a Werewolf-specific scenario text (post-hoc, descriptive)

## Why
On the 300-game run (`../bird_official`), 60.4% of (player, role) cells were Unknown. BIRD's own abductive step generated factor values that are long conjunctions of behaviours and often rely on facts hidden during play ("protects a player later confirmed to be the seer"). BIRD's strict entailment plus 2/3 vote almost never maps a public record onto such values, so the cell falls back to p = 0.5.

## What changed (one input, chosen on development games only)
BIRD's dataset entry has a free-text `scenario`. We appended one paragraph to it (`make_scenarios.py`): every factor and value must describe one concrete behaviour of the target player that can be checked in that game's public record (role claim, reported checks, votes, accusations, counter-claims, last words), and must not rely on information hidden during the game or revealed after it. Everything else is the official pipeline and the same settings as `../bird_official`: `run.scenario_analysis` and `run.scenario_train` unmodified (128 LLM-labelled samples, 20 epochs, batch 4, lr 1e-2), the same batched entailment and reflection, the same deduction and decoding. No game labels are used.

One fix inside the official output: the official analysis for the seer scenario left one value ("Another player explicitly counter-claims the seer role ...") in `structured_factors` without an entry in `factor_outcome_mapping`, which crashes `scenario_train.get_initial_prob`. We dropped that value, which is what the official pruning step is meant to do.

## Development pilot (40 games of development_600, seed 2030 sample; confirmation games never seen)
| Scenario text | Unknown cells | RIA | Macro-F1 | Exact | NLL |
|---|---|---|---|---|---|
| original (`../bird_official`) | 61.0% | 43.89 | 39.67 | 0.00 | 1.411 |
| observable-factor (this dir) | 33.9% | 52.22 | 55.00 | 2.50 | 1.157 |

Paired RIA difference +8.33 [+1.94, +14.44]. The text was written once and not iterated further, so the confirmation run below is its first use on held-out games.

## Confirmation results (1100 games)
Both scenario texts cover all 1100 confirmation games under v4.1. The tuned run paused once after 166 games due to an HTTP 429 rate limit and resumed with the same cache, settings and game order, so no game was re-selected. Full output: `results_1100.txt`.

| Method | n | Unknown | RIA | Macro-F1 | Wolf-F1 | Exact | NLL |
|---|---|---|---|---|---|---|---|
| BIRD official, original text | 1100 | 60.3% | 44.21 | 39.38 | 41.82 | 1.00 | 1.443 |
| BIRD official, observable-factor text | 1100 | 34.8% | 49.95 | 50.73 | 40.64 | 2.18 | 1.189 |
| BIRD adapted, v4 locked | 1100 | - | 37.67 | 34.48 | 40.88 | 0.27 | - |
| CABAL full, v4 locked | 1100 | - | 71.34 | 72.54 | 68.30 | 21.09 | 0.649 |

Paired (bootstrap 10k seed 42, sign-flip p):
- Tuned - original text (both v4.1): RIA +5.74 [+4.37, +7.12] p = 1e-4; Macro-F1 +11.36 [+9.85, +12.91]; Wolf-F1 -1.18 (p = 0.21); Exact +1.18 (p = 0.041).
- Tuned - CABAL (cross-version): RIA -21.39 [-22.90, -19.87]; Macro-F1 -21.81; Wolf-F1 -27.67; Exact -18.91 [-21.36, -16.55]; all p = 1e-4.
- Original text - CABAL (cross-version): RIA -27.13 [-28.52, -25.72]; Exact -20.09; all p = 1e-4.
- Tuned - adapted v4 locked (cross-version): RIA +12.28 [+10.93, +13.68].

## LLM calls (`deepseek-v4.1-flash`)
Factor generation 151; CPT labelling 1,255 (169/212/302/237/335); development pilots 775 (original) + 825 (tuned); confirmation inference about 21 per game (tuned run: 17,981 new calls after the pause plus the calls before it, which are in `logs/conf_tuned_1100*.log`; 0 failed games).

## Reproduce
Stage 1 (fills `cache/`): `python make_scenarios.py data`; `run_official.py run.scenario_analysis --model_name deepseek-v4.1-flash --dataset_name werewolf_roles --dataset_file_dic data/ --save_file_dic out/`; `run_official.py run.scenario_train ... --start i --end i+1` for i in 0..4 (BIRD_CACHE_DIR=cache/official); `BIRD_SPLIT=dev infer_werewolf.py llm --subset 40 --map_dir dev_tuned/mappings` (and with `BIRD_ARTIFACTS=../bird_official` for the original text); `infer_werewolf.py llm --subset 1100 --map_dir conf_tuned/mappings`.
Stage 2 (offline): `infer_werewolf.py eval ...`, `summarize.py`, `compare_1100.py <official eval rows> <tuned eval rows>` with `CABAL_ROOT` set.
