import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sweep
from multiprocessing import Pool
if __name__ == "__main__":
    which = sys.argv[1]; idxs = [int(x) for x in sys.argv[2].split(",")]
    cfgs = {"csp": [{"wA": a, "hs": h} for a in (1.5, 3, 10, 1e2, 1e4, 1e6) for h in (1, 5, 30)],
            "labtom": [{"beta": b} for b in (0.5, 2**-.5, 1, 2**.5, 1.5, 2, 2**1.5, 4)],
            "bird": [{"levels": lv, "lr": lr, "epochs": ep, "batch": bs}
                     for lv in ("used", "orig") for (lr, ep, bs) in ((.05, 250, None), (.01, 20, 4), (.01, 250, None), (.1, 500, None))]}[which]
    R = json.load(open(os.path.join(sweep.ROOT, "results/current/confirmation_baselines_runner.json")))
    gids = sorted(g["game_id"] for g in R["baseline_results"]["csp4sdg-adapted"]["per_game"])
    lo, hi = (int(x) for x in (sys.argv[3].split(":") if len(sys.argv) > 3 else ("0", "1100"))); gids = gids[lo:hi]
    chunks = [gids[i::4] for i in range(4)]
    t0 = time.time()
    with Pool(4) as pool:
        for i in idxs:
            res = []
            for m, key, out in pool.imap_unordered(sweep.run_chunk, [(which, cfgs[i], ch) for ch in chunks]):
                res.extend(out)
            json.dump({"cfg": cfgs[i], "rows": res}, open(os.path.join(HERE, f"parts/{which}_{i}_{lo}.json"), "w"))
            k = len(res)
            print(which, i, cfgs[i], "n=%d RIA %.4f exact %.4f t=%.0fs" % (k, sum(r[1] for r in res)/k, sum(r[2] for r in res)/k, time.time()-t0), flush=True)
