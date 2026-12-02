"""Room-clustered bootstrap for CABAL vs each baseline on the locked confirmation set."""
import json
import os
import sys
from collections import defaultdict

import numpy as np

CURRENT = sys.argv[1]
conf = json.load(open(os.path.join(CURRENT, "confirmation.json")))
sc = json.load(open(os.path.join(CURRENT, "confirmation_runner.json")))["baseline_results"]
base = json.load(open(os.path.join(CURRENT, "confirmation_baselines_runner.json")))
base = base.get("baseline_results") or base
methods = {"SC": sc["cot-sc"]["per_game"]}
methods.update({k: v["per_game"] for k, v in base.items()})


def table(rows, ok=lambda r: True):
    return {r["game_id"]: r["terminal_metrics"] for r in rows
            if r.get("terminal_metrics") and r.get("status", "success") == "success"}


full = table(conf["variants"]["full"]["per_game"])
lean = table(conf["variants"]["without_osm"]["per_game"])


def room(game_id):
    return game_id.rsplit("_", 1)[-1]


def clustered(a, b, metric, n=10000, seed=42):
    ids = sorted(set(a) & set(b))
    groups = defaultdict(list)
    for g in ids:
        groups[room(g)].append(float(a[g][metric]) - float(b[g][metric]))
    sums = np.array([sum(v) for v in groups.values()])
    sizes = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), (n, len(sums)))
    means = sums[picks].sum(1) / sizes[picks].sum(1)
    # game-level interval for comparison
    diffs = np.array([float(a[g][metric]) - float(b[g][metric]) for g in ids])
    gm = diffs[rng.integers(0, len(diffs), (n, len(diffs)))].mean(1)
    return (len(ids), len(sums), 100 * diffs.mean(),
            100 * np.percentile(means, 2.5), 100 * np.percentile(means, 97.5),
            100 * np.percentile(gm, 2.5), 100 * np.percentile(gm, 97.5))


for label, a in (("CABAL", full), ("lean", lean)):
    for name, rows in methods.items():
        b = table(rows)
        for metric in ("ria", "game_exact_match"):
            n, rooms, d, lo, hi, glo, ghi = clustered(a, b, metric)
            print(f"{label:6s}-{name:16s} {metric:17s} n={n} rooms={rooms} diff {d:+.2f} "
                  f"room-clustered [{lo:+.2f},{hi:+.2f}] game-level [{glo:+.2f},{ghi:+.2f}]")
