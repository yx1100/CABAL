# baseline_shared_decoder: CoT / ReAct / LLM-Global through the shared quota decoder (post-hoc, descriptive)

## What was run
The locked runs of CoT, ReAct and LLM-Global (`results/current/confirmation_baselines_runner.json`, deepseek-v4-flash) legalize an illegal hard answer with one LLM repair call, then project onto a legal world if the repair also fails. The paper says every method shares one decoder, which is not accurate for these three.

`shared_decoder.py` replays the locked v4 API cache offline (`data/belief_cache/api/confirmation`, 0 new LLM calls) with the baseline code unchanged except one function: `require_or_repair_assignment` is replaced. A legal raw answer is kept as it is. An illegal or incomplete raw answer gets no repair call; it becomes a smoothed one-hot belief (0.9 on the role the raw answer names, the rest spread evenly, uniform for a player with no valid role) and goes through `decode_constrained` with the public quota and publicly confirmed roles. That is the decoder CABAL and CoT-SC use. The baselines output hard answers only, so this belief carries no ranking among the roles the answer did not name.

Sanity check: every game whose raw answer was legal reproduces the locked prediction exactly (CoT 1035/1035, LLM-Global 1046/1046, ReAct 1026/1026).

## Results (1100 confirmation games; paired bootstrap 10k, seed 42; sign-flip permutation p)
| Method | Re-decoded games | RIA shared | vs locked RIA | vs CABAL full RIA | Exact shared | vs CABAL Exact |
|---|---|---|---|---|---|---|
| CoT | 65 (all quota mismatch) | 64.37 | -0.21 [-0.43, -0.00] | -6.97 [-8.41, -5.57] | 12.82 | -8.27 [-11.00, -5.55] |
| LLM-Global | 54 (48 quota, 6 public-fact conflict) | 61.35 | +0.33 [+0.14, +0.54] | -9.99 [-11.43, -8.61] | 8.09 | -13.00 [-15.64, -10.36] |
| ReAct (n=1072) | 46 (21 quota, 18 public-fact, 7 incomplete) | 62.41 | -0.38 [-0.63, -0.17] | -8.93 [-10.35, -7.47] | 11.19 | -9.98 [-12.69, -7.28] |

All comparisons against CABAL have p = 1e-4. Macro-F1 and Wolf-F1 move by the same small amounts (`stats.txt`).

ReAct: 28 games miss the replay cache (multi-turn trajectories that the locked cache does not hold; 15 of them were repaired games in the locked run). They are excluded rather than re-queried, because the locked model is a paid endpoint. The 2 games that failed in the locked run now decode normally.

## Reading
Replacing LLM repair by the shared decoder changes the three baselines by -0.38 to +0.33 RIA. Their gap to CABAL stays between 7.0 and 10.0 RIA. The decoder difference does not explain the main comparison.

## Reproduce
`python shared_decoder.py run ../.. out.json` (about 1 minute, 15 processes), then `python shared_decoder.py stats out.json ../..`.
