"""Aggregate metrics and paired comparisons on the evaluated game subset."""
import argparse, json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_werewolf import CABAL, ROLES  # noqa: E402
sys.path.insert(0, CABAL)
from legal_world_decoding.decoding_metrics import (  # noqa: E402
    evaluate_terminal, evaluate_probabilities, aggregate_terminal_evaluations,
    paired_bootstrap_ci, paired_permutation_test)

COUNTS = {"werewolf": 3, "seer": 1, "witch": 1, "hunter": 1, "villager": 3}
KEYS = ("ria", "macro_f1", "wolf_f1", "game_exact_match", "nll", "brier")


def truth_of(gid):
    game = json.load(open(os.path.join(CABAL, "data/confirmation_records", gid + ".json")))
    return {p["id"]: p["role"] for p in game["config"]["players"]}


def per_game(pred, truth, probs=None, nll=None, brier=None):
    ev = evaluate_terminal({int(k): v for k, v in pred.items()}, truth, COUNTS)
    if probs is not None:
        pm = evaluate_probabilities(probs, truth, sorted(truth))
        nll, brier = pm["nll"], pm["brier"]
    return ev, {**{k: ev["terminal_metrics"][k] for k in KEYS[:4]}, "nll": nll, "brier": brier}


def summarize(name, evs, rows):
    agg = aggregate_terminal_evaluations(evs)["terminal_metrics"]
    out = {k: agg[k] for k in ("ria", "macro_f1", "wolf_f1", "game_exact_match")}
    out["nll"] = sum(r["nll"] for r in rows) / len(rows)
    out["brier"] = sum(r["brier"] for r in rows) / len(rows)
    out["n_games"] = len(rows)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_rows", default=os.path.join(HERE, "out/eval_rows.json"))
    ap.add_argument("--adapted_rows", default=os.path.join(HERE, "out/adapted_v41_rows.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "out/summary.json"))
    a = ap.parse_args()
    official = json.load(open(a.eval_rows))
    ids = [r["game_id"] for r in official]
    truths = {g: truth_of(g) for g in ids}
    methods = {}
    for norm in ("plain", "prior"):
        methods[f"bird_official_{norm}"] = {r["game_id"]: per_game(r[norm]["prediction"], truths[r["game_id"]], r[norm]["probs"]) for r in official}
    if os.path.exists(a.adapted_rows):
        ad = {r["game_id"]: r for r in json.load(open(a.adapted_rows))}
        methods["bird_adapted_v41"] = {g: per_game(ad[g]["prediction"], truths[g],
                                                   [[ad[g]["beliefs"][str(p)][r] for r in ROLES] for p in sorted(truths[g])])
                                       for g in ids}
    locked = json.load(open(os.path.join(CABAL, "results/current/confirmation_baselines_runner.json")))
    lk = {r["game_id"]: r for r in locked["baseline_results"]["bird-adapted"]["per_game"]}
    methods["bird_adapted_v4_locked"] = {g: per_game(lk[g]["prediction"], truths[g], None,
                                                     lk[g]["probabilistic_metrics"]["nll"], lk[g]["probabilistic_metrics"]["brier"]) for g in ids}
    conf = json.load(open(os.path.join(CABAL, "results/current/confirmation.json")))
    cf = {r["game_id"]: r for r in conf["variants"]["full"]["per_game"]}
    methods["cabal_full_v4_locked"] = {g: per_game(cf[g]["prediction"], truths[g], None,
                                                   cf[g]["probabilistic_metrics"]["nll"], cf[g]["probabilistic_metrics"]["brier"]) for g in ids}
    summary = {name: summarize(name, [m[g][0] for g in ids], [m[g][1] for g in ids]) for name, m in methods.items()}
    pairs = [("bird_official_plain", "cabal_full_v4_locked"), ("bird_adapted_v41", "cabal_full_v4_locked"),
             ("bird_official_plain", "bird_adapted_v41"), ("bird_adapted_v41", "bird_adapted_v4_locked")]
    paired = {}
    for x, y in pairs:
        if x not in methods or y not in methods:
            continue
        paired[f"{x} - {y}"] = {}
        for k in KEYS:
            va = [methods[x][g][1][k] for g in ids]; vb = [methods[y][g][1][k] for g in ids]
            bs = paired_bootstrap_ci(va, vb); pt = paired_permutation_test(va, vb)
            paired[f"{x} - {y}"][k] = {"diff": bs["mean_difference"], "ci95": bs["ci_95"], "p": pt["p_value"]}
    unknown = sum(r["unknown_cells"] for r in official) / (len(official) * 45)
    json.dump({"n_games": len(ids), "game_ids": ids, "summary": summary, "paired": paired,
               "official_unknown_cell_rate": unknown}, open(a.out, "w"), indent=1)
    for name, s in summary.items():
        print(f"{name:26s} " + " ".join(f"{k}={s[k]:.4f}" for k in KEYS))
    for name, d in paired.items():
        print(name, " ".join(f"{k}:{v['diff']:+.4f}[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]p={v['p']:.4f}" for k, v in d.items()))
    print("official unknown (p=0.5) cell rate", round(unknown, 4))
