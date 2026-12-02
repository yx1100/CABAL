"""Offline: project SC / BIRD / language-only beliefs onto the legal-world posterior.

Replays the locked deepseek-v4-flash API cache with offline=True, so a cache miss
raises instead of calling any API. Writes nothing into the cache or the repo.
"""
import itertools
import json
import os
import sys
from collections import Counter

import numpy as np

LEGACY, CURRENT, OUT = sys.argv[1:4]
os.chdir(LEGACY)
sys.path.insert(0, LEGACY)
sys.dont_write_bytecode = True

from public_record import game_data as common
from support.api_client import configure_runtime, runtime_diagnostics
from baselines.base import public_confirmed_roles
from baselines.bird import infer_bird
from baselines.cot import infer_cot_sc

configure_runtime(cache_dir="data/belief_cache/api/confirmation", offline=True)

ROLES = ("werewolf", "seer", "witch", "hunter", "villager")
COUNTS = (3, 1, 1, 1, 3)
INDEX = {r: i for i, r in enumerate(ROLES)}


def legal_worlds():
    rows = sorted(set(itertools.permutations(
        [i for i, c in enumerate(COUNTS) for _ in range(c)])))
    return np.array(rows, dtype=np.int64)


W = legal_worlds()
assert len(W) == 10080
SEATS = np.arange(9)


def scores(q, y):
    q = np.clip(q, 0, 1)
    q = q / q.sum(1, keepdims=True)
    nll = -np.log(np.maximum(1e-15, q[SEATS, y])).mean()
    onehot = np.eye(5)[y]
    brier = ((q - onehot) ** 2).sum(1).mean()
    return nll, brier


def project(b, fixed, T):
    logb = np.log(np.maximum(b, 1e-12))
    mask = np.ones(len(W), dtype=bool)
    for seat, role in fixed.items():
        mask &= W[:, seat] == role
    worlds = W[mask]
    logp = logb[SEATS, worlds].sum(1) / T
    logp -= logp.max()
    p = np.exp(logp)
    p /= p.sum()
    q = np.zeros((9, 5))
    for i in range(9):
        q[i] = np.bincount(worlds[:, i], weights=p, minlength=5)
    return q


def seatwise_temper(b, T):
    logb = np.log(np.maximum(b, 1e-12)) / T
    logb -= logb.max(1, keepdims=True)
    q = np.exp(logb)
    return q / q.sum(1, keepdims=True)


TEMPS = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 24]

locked = json.load(open(os.path.join(CURRENT, "confirmation_runner.json")))
sc_rows = locked["baseline_results"]["cot-sc"]["per_game"]
gids = sorted(r["game_id"] for r in sc_rows)
conf = json.load(open(os.path.join(CURRENT, "confirmation.json")))
dhi_rows = {r["game_id"]: r for r in conf["variants"]["dhi_only"]["per_game"]}
print("dhi_only row keys", list(next(iter(dhi_rows.values())).keys()), flush=True)

methods = {"SC": {}, "BIRD": {}, "language_only": {}}
truth_y, fixed_map = {}, {}
fail = Counter()
for n, gid in enumerate(gids):
    game = common.load_game(f"data/confirmation_records/{gid}.json")
    view = common.public_game_view(game)
    speeches = common.extract_public_evidence(game)
    truth = common.true_hypothesis(game)
    pids = sorted(truth)
    y = np.array([INDEX[truth[p]] for p in pids])
    truth_y[gid] = y
    fixed_map[gid] = {pids.index(int(p)): INDEX[r]
                      for p, r in public_confirmed_roles(view).items()}
    for name, fn in (("SC", infer_cot_sc), ("BIRD", infer_bird)):
        try:
            res = fn(view, speeches, "offline")
        except Exception as error:
            fail[name + ":" + type(error).__name__] += 1
            continue
        beliefs = res.get("beliefs")
        if not beliefs:
            fail[name + ":no_beliefs"] += 1
            continue
        beliefs = {int(k): v for k, v in beliefs.items()}
        methods[name][gid] = np.array(
            [[beliefs[p][r] for r in ROLES] for p in pids], dtype=float)
    rp = dhi_rows[gid].get("role_probabilities")
    if rp is not None:
        methods["language_only"][gid] = np.array(rp, dtype=float)
    if (n + 1) % 200 == 0:
        print(n + 1, dict(fail), flush=True)

print("failures", dict(fail))
diag = runtime_diagnostics()
print("api_calls", diag["api_calls"], "cache_hits", diag["cache_hits"], flush=True)
assert diag["api_calls"] == 0

summary = {}
for name, rows in methods.items():
    if not rows:
        print(name, "no rows")
        continue
    base = np.array([scores(b, truth_y[g]) for g, b in rows.items()]).mean(0)
    grid = {}
    for T in TEMPS:
        leg = np.array([scores(project(b, fixed_map[g], T), truth_y[g])
                        for g, b in rows.items()]).mean(0)
        sea = np.array([scores(seatwise_temper(b, T), truth_y[g])
                        for g, b in rows.items()]).mean(0)
        grid[T] = {"legal": leg.tolist(), "seatwise": sea.tolist()}
    best_nll = min(grid, key=lambda t: grid[t]["legal"][0])
    best_brier = min(grid, key=lambda t: grid[t]["legal"][1])
    best_seat = min(grid, key=lambda t: grid[t]["seatwise"][0])
    summary[name] = {"n": len(rows), "as_scored": base.tolist(), "grid": grid,
                     "best_T_nll": best_nll, "best_T_brier": best_brier}
    print(f"\n{name}: n={len(rows)} as-scored NLL {base[0]:.3f} Brier {base[1]:.3f}")
    print(f"  legal T=1: NLL {grid[1]['legal'][0]:.3f} Brier {grid[1]['legal'][1]:.3f}")
    print(f"  legal best NLL T={best_nll}: NLL {grid[best_nll]['legal'][0]:.3f} Brier {grid[best_nll]['legal'][1]:.3f}")
    print(f"  legal best Brier T={best_brier}: NLL {grid[best_brier]['legal'][0]:.3f} Brier {grid[best_brier]['legal'][1]:.3f}")
    print(f"  seat-only best NLL T={best_seat}: NLL {grid[best_seat]['seatwise'][0]:.3f} Brier {grid[best_seat]['seatwise'][1]:.3f}")

for key in ("full", "without_osm"):
    rows = conf["variants"][key]["per_game"]
    v = np.array([scores(np.array(r["role_probabilities"], dtype=float), truth_y[r["game_id"]])
                  for r in rows if r.get("role_probabilities") is not None]).mean(0)
    print(f"\nCABAL {key}: NLL {v[0]:.3f} Brier {v[1]:.3f}")

json.dump(summary, open(OUT, "w"))
