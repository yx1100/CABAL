import os, sys, json, math, time, itertools
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("CABAL_ROOT", os.path.normpath(os.path.join(HERE, "../..")))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from public_record import game_data as common
from support.api_client import configure_runtime
from legal_world_decoding import evaluate_probabilities
import baselines.csp4sdg as C, baselines.labtom as L, baselines.bird as B
from baselines.base import enumerate_legal_worlds, game_spec, get_player_ids, get_roles
from baselines.solver import marginalize

def csp(game, sp, wA, hs):
    players, roles = get_player_ids(game), get_roles(game)
    cons = C.extract_constraints(game, sp, "offline")
    hard = [c for c in cons if c["type"] in {"evidence", "phenomenon"}]
    W, P = enumerate_legal_worlds(game)
    kept = [(w, p) for w, p in zip(W, P) if all(C._predicate(c)(w) for c in hard)]
    worlds = [w for w, _ in kept] or W; priors = [p for _, p in kept] or P
    good = set(roles) - set(game_spec(game).adversary_roles)
    A = [C._conditional(c, good) for c in cons if c["type"] == "assertion"]
    H = [C._conditional(c, good) for c in cons if c["type"] == "hypothesis"]
    hw = [C._binary_entropy(sum(h(w) for w in worlds) / len(worlds)) for h in H]
    ls = [math.log(max(p, 1e-300)) + sum(a(w) for a in A) * math.log(wA)
          + math.log1p(hs * sum(x for h, x in zip(H, hw) if h(w))) for w, p in zip(worlds, priors)]
    pk = max(ls); raw = [math.exp(v - pk) for v in ls]; t = sum(raw); pr = [v / t for v in raw]
    bel = marginalize(worlds, pr, players, roles)
    return worlds[max(range(len(worlds)), key=pr.__getitem__)], bel

_orig_fit = B._fit_cpt
def make_fit(lr, epochs, batch):
    import torch
    def fit(factors, mapping, rows, epochs_=None, lr_=None, roles=B.ALL_ROLES_EN, **kw):
        if batch is None:
            return _orig_fit(factors, mapping, rows, epochs=epochs, lr=lr, roles=roles)
        # mini-batch variant (BIRD paper: batch size 4); same loss as the adapted fit
        g = torch.Generator().manual_seed(42)
        full = list(rows); state = {}
        def step_rows(sub):
            return _orig_fit(factors, mapping, sub, epochs=1, lr=lr, roles=roles)
        # re-implement loop with persistent parameters
        value_index, directions, initial = {}, [], []
        for f in factors:
            for v in f["values"]:
                value_index[(f["name"], v)] = len(initial); ri, rd = [], []
                for r in roles:
                    d = mapping[f["name"]][v][r]
                    ri.append({"supports": .75, "opposes": .25, "neutral": .5}[d])
                    rd.append({"supports": 1., "opposes": -1., "neutral": 0.}[d])
                initial.append(ri); directions.append(rd)
        if not initial or not full: return {}
        it = torch.tensor(initial, dtype=torch.float64).T.contiguous()
        prm = torch.nn.Parameter(torch.logit(it.clamp(.05, .95)))
        dt = torch.tensor(directions, dtype=torch.float64).T
        si = torch.tensor([[value_index[(f["name"], v)] for f, v in zip(factors, c)] for c, _ in full], dtype=torch.long)
        tg = torch.tensor([t for _, t in full], dtype=torch.float64)
        opt = torch.optim.Adam([prm], lr=lr); mask = dt != 0
        for _ in range(epochs):
            perm = torch.randperm(len(full), generator=g)
            for s in range(0, len(full), batch):
                idx = perm[s:s + batch]; opt.zero_grad()
                pred = torch.sigmoid(prm[:, si[idx]].sum(dim=2)).T
                mse = torch.mean((pred - tg[idx]) ** 2); vals = torch.sigmoid(prm)
                mg = torch.relu(.05 - dt[mask] * (vals[mask] - .5)).mean() if bool(mask.any()) else torch.zeros((), dtype=torch.float64)
                (mse + .1 * mg).backward(); opt.step()
        lr_ = torch.sigmoid(prm).detach().clamp(.01, .99); cpt = {}
        for f in factors:
            cpt[f["name"]] = {v: {r: float(lr_[ri, value_index[(f["name"], v)]]) for ri, r in enumerate(roles)} for v in f["values"]}
        return cpt
    return fit

LV_USED = dict(B.LEVELS)
LV_ORIG = {"very_unlikely": 0.0, "unlikely": .2, "somewhat_unlikely": .4, "neutral": .5,
           "somewhat_likely": .6, "likely": .8, "very_likely": 1.0}

def run_chunk(task):
    method, cfg, gids = task
    configure_runtime(cache_dir="data/belief_cache/api/confirmation", offline=True)
    if method == "bird":
        B.reset_bird_model_cache(); B.LEVELS.clear(); B.LEVELS.update(LV_ORIG if cfg["levels"] == "orig" else LV_USED)
        B._fit_cpt = make_fit(cfg["lr"], cfg["epochs"], cfg["batch"])
    out = []
    for gid in gids:
        game = common.load_game(f"data/confirmation_records/{gid}.json")
        sp = common.extract_public_evidence(game); pv = common.public_game_view(game)
        truth = common.true_hypothesis(game); pids = sorted(truth)
        if method == "csp": pred, bel = csp(pv, sp, cfg["wA"], cfg["hs"])
        elif method == "labtom":
            r = L.infer_labtom(pv, sp, "offline", rationality=cfg["beta"]); pred, bel = r["predictions"], r["beliefs"]
        else:
            r = B.infer_bird(pv, sp, "offline"); pred, bel = r["predictions"], r["beliefs"]
        ctx = common.public_game_context(game)
        pm = evaluate_probabilities(bel, truth, pids, roles=ctx.role_names, adversary_role=ctx.spec.adversary_role)
        corr = sum(pred[p] == truth[p] for p in pids)
        out.append((gid, corr / len(pids), float(corr == len(pids)), pm.get("nll"), pm.get("brier")))
    return method, json.dumps(cfg, sort_keys=True), out

if __name__ == "__main__":
    which = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    R = json.load(open(os.path.join(ROOT, "../cabal/results/current/confirmation_baselines_runner.json")))
    gids = sorted(g["game_id"] for g in R["baseline_results"]["csp4sdg-adapted"]["per_game"])[:n]
    cfgs = {"csp": [{"wA": a, "hs": h} for a in (1.5, 3, 10, 1e2, 1e4, 1e6) for h in (1, 5, 30)],
            "labtom": [{"beta": b} for b in (0.5, 2**-.5, 1, 2**.5, 1.5, 2, 2**1.5, 4)],
            "bird": [{"levels": lv, "lr": lr, "epochs": ep, "batch": bs}
                     for lv in ("used", "orig") for (lr, ep, bs) in ((.05, 250, None), (.01, 20, 4), (.01, 250, None), (.1, 500, None))]}[which]
    chunks = [gids[i::4] for i in range(4)]
    tasks = [(which, c, ch) for c in cfgs for ch in chunks]
    res = {}
    t0 = time.time()
    with Pool(4) as pool:
        for m, key, out in pool.imap_unordered(run_chunk, tasks):
            res.setdefault(key, []).extend(out)
            print(f"done {key} {len(res[key])} t={time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(os.path.join(HERE, f"sweep_{which}.json"), "w"))
    for key, rows in res.items():
        k = len(rows); print(which, key, "RIA %.4f exact %.4f nll %.3f" % (sum(r[1] for r in rows)/k, sum(r[2] for r in rows)/k,
              sum(r[3] for r in rows if r[3] is not None)/k))
