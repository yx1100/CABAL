"""Offline checks for the AI-review response. Reads locked results only; no LLM calls."""
import glob, json, os, random, re, sys
from pathlib import Path
V = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[2])
CURRENT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(V, "results/current")
sys.dont_write_bytecode = True
sys.path.insert(0, V)
from baselines.base import public_confirmed_roles
cur = CURRENT.rstrip("/") + "/"
c = json.load(open(cur + "confirmation.json"))["variants"]
sc = json.load(open(cur + "confirmation_runner.json"))["baseline_results"]["cot-sc"]["per_game"]
def m(rows, k):
    return {r["game_id"]: float(r["terminal_metrics"][k]) for r in rows if r.get("terminal_metrics")}
R = {n: m(c[n]["per_game"], "ria") for n in ("full", "without_osm", "dhi_only")}
X = {n: m(c[n]["per_game"], "game_exact_match") for n in ("full", "without_osm", "dhi_only")}
R["sc"], X["sc"] = m(sc, "ria"), m(sc, "game_exact_match")
room = lambda g: g.rsplit("_", 1)[1]
dev = json.load(open(os.path.join(V, "experiments/development_600.json")))
dev_rooms = {g["room_id"] for g in dev["games"]}
ids = sorted(R["full"])
seen = [g for g in ids if room(g) in dev_rooms]
un = [g for g in ids if room(g) not in dev_rooms]
print("dev rooms", len(dev_rooms), "seen", len(seen), "unseen", len(un))
def pct(v, q):
    return sorted(v)[int(q * len(v))]
def boot(d, n=10000, seed=42):
    r = random.Random(seed); N = len(d)
    v = [sum(d[r.randrange(N)] for _ in range(N)) / N for _ in range(n)]
    return 100 * sum(d) / N, 100 * pct(v, .025), 100 * pct(v, .975)
def perm_interaction(a, b, n=10000, seed=42):
    r = random.Random(seed); obs = sum(a) / len(a) - sum(b) / len(b); pool = a + b; hit = 1
    for _ in range(n):
        r.shuffle(pool)
        hit += abs(sum(pool[:len(a)]) / len(a) - sum(pool[len(a):]) / len(b)) >= abs(obs)
    return 100 * obs, hit / (n + 1)
for label, L, Rr in (("full-dhi", "full", "dhi_only"), ("lean-dhi", "without_osm", "dhi_only"), ("full-sc", "full", "sc")):
    for metric, T in (("ria", R), ("exact", X)):
        ds = [T[L][g] - T[Rr][g] for g in seen]; du = [T[L][g] - T[Rr][g] for g in un]
        print(label, metric, "seen %+.2f [%+.2f,%+.2f]" % boot(ds), "unseen %+.2f [%+.2f,%+.2f]" % boot(du),
              "seen-unseen %+.2f p=%.3f" % perm_interaction(ds, du))
for n in R:
    print(n, "ria seen %.2f unseen %.2f exact seen %.2f unseen %.2f" % tuple(100 * sum(T[n][g] for g in s) / len(s) for T in (R, X) for s in (seen, un)))
games = {}
for p in glob.glob(V + "/../Datasets/Processed_Records/confirmation_records/*.json"):
    g = json.load(open(p)); games[g["game_id"]] = g
fixed = {g: public_confirmed_roles(games[g]) for g in ids}
free = [g for g in ids if not fixed[g]]; withf = [g for g in ids if fixed[g]]
print("no confirmed", len(free), "with", len(withf))
for name, s in (("no-F", free), ("F", withf)):
    print(name, {n: (round(100 * sum(R[n][g] for g in s) / len(s), 2), round(100 * sum(X[n][g] for g in s) / len(s), 2)) for n in R})
print("no-F full-sc ria %+.2f [%+.2f,%+.2f]" % boot([R["full"][g] - R["sc"][g] for g in free]))
print("no-F full-sc exact %+.2f [%+.2f,%+.2f]" % boot([X["full"][g] - X["sc"][g] for g in free]))
