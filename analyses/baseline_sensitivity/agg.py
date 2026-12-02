import os, sys, json, glob, random
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("CABAL_ROOT", os.path.normpath(os.path.join(HERE, "../..")))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from public_record import game_data as common
C = json.load(open("results/current/confirmation.json"))["variants"]["full"]["per_game"]
cab = {}
for g in C:
    t = common.true_hypothesis(common.load_game(f"data/confirmation_records/{g['game_id']}.json"))
    cab[g["game_id"]] = sum(g["prediction"][str(p)] == t[p] for p in t) / len(t)
print("CABAL RIA %.4f n=%d" % (sum(cab.values())/len(cab), len(cab)))
default = {"csp": {"wA": 1e4, "hs": 1}, "labtom": {"beta": 1.5}, "bird": {"levels": "used", "lr": .05, "epochs": 250, "batch": None}}
out = {}
for m in ("csp", "labtom", "bird"):
    byc = {}
    for f in glob.glob(os.path.join(HERE, f"parts/{m}_*_*.json")):
        d = json.load(open(f)); k = json.dumps(d["cfg"], sort_keys=True); byc.setdefault(k, []).extend(d["rows"])
    rows = []
    for k, r in byc.items():
        assert len(r) == 1100 and len({x[0] for x in r}) == 1100, (m, k, len(r))
        n = len(r); rows.append((sum(x[1] for x in r)/n, sum(x[2] for x in r)/n, sum(x[3] for x in r)/n, sum(x[4] for x in r)/n, k, r))
    rows.sort(reverse=True)
    dk = json.dumps(default[m], sort_keys=True)
    print(f"\n== {m}: {len(rows)} configs; RIA range {rows[-1][0]*100:.2f}-{rows[0][0]*100:.2f}; exact range {min(x[1] for x in rows)*100:.2f}-{max(x[1] for x in rows)*100:.2f}")
    for ria, ex, nll, br, k, _ in rows:
        print(f"  {'*' if k==dk else ' '} {k:60s} RIA {ria*100:6.2f} exact {ex*100:5.2f} NLL {nll:.3f} Brier {br:.3f}")
    best = rows[0]; per = {x[0]: x[1] for x in best[5]}
    gids = sorted(cab); diffs = [cab[g] - per[g] for g in gids]; mean = sum(diffs)/len(diffs)
    rng = random.Random(42); bs = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs)/len(diffs) for _ in range(10000))
    print(f"  CABAL - best {m}: {mean*100:+.2f} pp RIA, 95% CI [{bs[250]*100:.2f}, {bs[9749]*100:.2f}]; best exact {best[1]*100:.2f}")
    out[m] = {"best": best[4], "best_ria": best[0], "best_exact": best[1], "gap": mean, "ci": [bs[250], bs[9749]],
              "range_ria": [rows[-1][0], rows[0][0]], "n_cfg": len(rows)}
json.dump(out, open(os.path.join(HERE, "sweep_summary.json"), "w"), indent=1)
