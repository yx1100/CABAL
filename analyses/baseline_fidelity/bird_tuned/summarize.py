"""Mean metrics and Unknown-cell rate of one or two BIRD eval_rows files (paired on game ids)."""
import json, sys
import numpy as np

def load(p):
    return {r["game_id"]: r for r in json.load(open(p))}

def show(name, rows):
    n = len(rows)
    unk = sum(r["unknown_cells"] for r in rows.values()) / (45 * n)
    for norm in ("plain", "prior"):
        t = [r[norm]["terminal_metrics"] for r in rows.values()]
        print(f"{name:10s} {norm:5s} n={n} unknown={100*unk:5.1f}%  RIA={100*np.mean([x['ria'] for x in t]):6.2f}"
              f"  macroF1={100*np.mean([x['macro_f1'] for x in t]):6.2f}  exact={100*np.mean([x['game_exact_match'] for x in t]):5.2f}"
              f"  NLL={np.mean([r[norm]['nll'] for r in rows.values()]):.3f}")

a = load(sys.argv[1]); show("A", a)
if len(sys.argv) > 2:
    b = load(sys.argv[2]); show("B", b)
    ids = sorted(set(a) & set(b)); rng = np.random.default_rng(42)
    d = np.array([100 * (b[g]["plain"]["terminal_metrics"]["ria"] - a[g]["plain"]["terminal_metrics"]["ria"]) for g in ids])
    boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    print(f"B-A RIA (plain) {d.mean():+.2f} [{np.percentile(boot,2.5):+.2f}, {np.percentile(boot,97.5):+.2f}] n={len(ids)}")
