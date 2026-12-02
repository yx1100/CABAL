"""Paired comparisons on the 1100 confirmation games: official / tuned BIRD vs CABAL and locked adapted BIRD."""
import json, os, sys
import numpy as np

CUR = os.environ.get("CABAL_RESULTS", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../results/current")))
K = ("ria", "macro_f1", "wolf_f1", "game_exact_match")


def rows(path, norm="plain"):
    return {r["game_id"]: {**r[norm]["terminal_metrics"], "nll": r[norm]["nll"], "unknown": r["unknown_cells"] / 45}
            for r in json.load(open(path))}


def locked(per_game):
    return {r["game_id"]: r["terminal_metrics"] for r in per_game}


def test(a, b, key):
    ids = sorted(set(a) & set(b)); d = np.array([100 * (a[g][key] - b[g][key]) for g in ids])
    rng = np.random.default_rng(42)
    boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    perm = (rng.choice([-1, 1], (10000, len(d))) * d).mean(1)
    p = ((np.abs(perm) >= abs(d.mean())).sum() + 1) / 10001
    return f"{d.mean():+6.2f} [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}] p={p:.2g} (n={len(ids)})"


methods = {"official": rows(sys.argv[1]), "tuned": rows(sys.argv[2])}
cabal = locked(json.load(open(f"{CUR}/confirmation.json"))["variants"]["full"]["per_game"])
adapted = locked(json.load(open(f"{CUR}/confirmation_baselines_runner.json"))["baseline_results"]["bird-adapted"]["per_game"])
for name, m in methods.items():
    print(f"\n## BIRD {name}: n={len(m)} unknown={100*np.mean([r['unknown'] for r in m.values()]):.1f}% "
          + " ".join(f"{k}={100*np.mean([r[k] for r in m.values()]):.2f}" for k in K)
          + f" nll={np.mean([r['nll'] for r in m.values()]):.3f}")
    for k in K:
        print(f"  {k:16s} vs CABAL {test(m, cabal, k)}   vs adapted(v4 locked) {test(m, adapted, k)}")
for k in K:
    print(f"tuned - official {k:16s} {test(methods['tuned'], methods['official'], k)}")
ids = list(methods["official"])
print("\nCABAL full (same games):", " ".join(f"{k}={100*np.mean([cabal[g][k] for g in ids]):.2f}" for k in K))
print("adapted v4 locked (same games):", " ".join(f"{k}={100*np.mean([adapted[g][k] for g in ids]):.2f}" for k in K))
