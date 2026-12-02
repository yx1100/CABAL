"""Offline checks cited in the rebuttal: confirmed seats, lean paired stats, 12-player timing.

Reads locked result files and processed records only. No LLM calls.
"""
import glob
import json
import os
import sys
import time

CABAL = sys.argv[1]
CURRENT = sys.argv[2]
RECORDS = sys.argv[3] if len(sys.argv) > 3 else os.path.join(CABAL, 'data/confirmation_records')
sys.dont_write_bytecode = True
sys.path.insert(0, CABAL)
import torch

from legal_world_decoding.decoding_metrics import (paired_bootstrap_ci,
                                                   paired_permutation_test)
from relational_correction.residual_corrector import _legal_assignments

from baselines.base import public_confirmed_roles

conf = json.load(open(os.path.join(CURRENT, "confirmation.json")))
sc_rows = json.load(open(os.path.join(CURRENT, "confirmation_runner.json")))["baseline_results"]["cot-sc"]["per_game"]
base = json.load(open(os.path.join(CURRENT, "confirmation_baselines_runner.json")))
base = base.get("baseline_results") or base

games = {}
for path in glob.glob(os.path.join(RECORDS, "*.json")):
    game = json.load(open(path))
    games[game["game_id"]] = game
truth = {g: {int(p["id"]): p["role"] for p in game["config"]["players"]} for g, game in games.items()}
fixed = {g: public_confirmed_roles(game) for g, game in games.items()}
print("games with confirmed seats", sum(bool(v) for v in fixed.values()),
      "confirmed seats", sum(len(v) for v in fixed.values()),
      "of", sum(len(v) for v in truth.values()))


def seat_stats(name, rows):
    seats = correct = u_seats = u_correct = wrong_fixed = 0
    per_game = {}
    for row in rows:
        if not row.get("prediction"):
            continue
        gid = row["game_id"]
        pred = {int(k): v for k, v in row["prediction"].items()}
        hits = misses = 0
        for player, role in truth[gid].items():
            ok = pred.get(player) == role
            seats += 1
            correct += ok
            if player in fixed[gid]:
                wrong_fixed += pred.get(player) != fixed[gid][player]
            else:
                u_seats += 1
                u_correct += ok
                hits += ok
                misses += not ok
        per_game[gid] = hits / (hits + misses)
    print(f"{name:16s} RIA all {100 * correct / seats:.2f} unconfirmed {100 * u_correct / u_seats:.2f} "
          f"wrong confirmed {wrong_fixed}")
    return per_game


full_rows = conf["variants"]["full"]["per_game"]
lean_rows = conf["variants"]["without_osm"]["per_game"]
full_u = seat_stats("CABAL", full_rows)
lean_u = seat_stats("lean", lean_rows)
sc_u = seat_stats("SC", sc_rows)
for name, value in base.items():
    seat_stats(name, value["per_game"])

ids = sorted(full_u)
boot = paired_bootstrap_ci([full_u[g] for g in ids], [sc_u[g] for g in ids])
print("CABAL-SC unconfirmed seats", {k: (round(100 * v, 2) if isinstance(v, float) else v) for k, v in boot.items() if k != "n_resamples"})


def metric(rows, key):
    return {r["game_id"]: float(r["terminal_metrics"][key]) for r in rows
            if r.get("terminal_metrics") and r.get("status", "success") == "success"}


for label, left, right in (("CABAL-SC", full_rows, sc_rows), ("lean-SC", lean_rows, sc_rows),
                           ("lean-CoT", lean_rows, base["cot"]["per_game"]),
                           ("full-lean", full_rows, lean_rows)):
    for key in ("ria", "game_exact_match"):
        a, b = metric(left, key), metric(right, key)
        common = sorted(set(a) & set(b))
        x, y = [a[g] for g in common], [b[g] for g in common]
        ci = paired_bootstrap_ci(x, y)
        p = paired_permutation_test(x, y)
        print(f"{label:9s} {key:17s} n={len(common)} diff {100 * ci['mean_difference']:+.2f} "
              f"[{100 * ci['ci_95'][0]:+.2f}, {100 * ci['ci_95'][1]:+.2f}] p={p['p_value']:.4f}")


def bench(n_players, counts, n_edges):
    start = time.time()
    assignments = torch.tensor(_legal_assignments(n_players, counts), dtype=torch.long)
    enum_seconds = time.time() - start
    roles, worlds = len(counts), len(assignments)
    torch.manual_seed(0)
    logits = torch.randn(n_players, roles, requires_grad=True)
    potentials = torch.randn(n_edges, roles * roles, requires_grad=True)
    pair_index = torch.randint(0, n_players, (2, n_edges))
    weights = torch.rand(n_edges)
    start = time.time()
    scores = logits.unsqueeze(0).expand(worlds, -1, -1).gather(
        2, assignments.unsqueeze(-1)).squeeze(-1).sum(-1)
    role_pairs = assignments[:, pair_index[0]] * roles + assignments[:, pair_index[1]]
    values = potentials.unsqueeze(0).expand(worlds, -1, -1).gather(
        2, role_pairs.unsqueeze(-1)).squeeze(-1)
    scores = scores + (values * weights).sum(-1) / weights.sum().sqrt()
    log_probs = scores.log_softmax(0)
    probs = log_probs.exp()
    marginals = torch.stack([(probs[:, None] * (assignments == r)).sum(0) for r in range(roles)], -1)
    forward_seconds = time.time() - start
    start = time.time()
    (-log_probs[0]).backward()
    backward_seconds = time.time() - start
    assert abs(float(marginals.sum()) - n_players) < 1e-2
    print(f"players={n_players} counts={counts} worlds={worlds} edges={n_edges} "
          f"enumerate {enum_seconds:.2f}s forward {forward_seconds:.3f}s backward {backward_seconds:.3f}s "
          f"threads={torch.get_num_threads()}")


bench(9, (3, 1, 1, 1, 3), 60)
bench(12, (4, 1, 1, 1, 1, 4), 60)
