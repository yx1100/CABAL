"""Score official CSP4SDG output with the paper's metrics (objective view, FINAL day/quest).

Prediction = official MAP world ("best"); probabilities = official posterior
marginals.  A setting whose official solver raised (empty posterior / MAP,
e.g. contradictory hard constraints) is scored as a failure: MAP counts as all
wrong, probabilities fall back to the public role-count prior.

Usage: python score.py <werewolf|mafia|avalon> <results.jsonl> <out.json> [compare_json_key ...]
Env: CABAL_ROOT = repository root.
"""

import csv
import importlib.util
import json
import os
import sys

sys.dont_write_bytecode = True
CABAL_ROOT = os.environ.get("CABAL_ROOT", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")))
_spec = importlib.util.spec_from_file_location(
    "dm", os.path.join(CABAL_ROOT, "legal_world_decoding/decoding_metrics.py"))
dm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dm)

SETTINGS = ["Strict", "+Assert", "+HypIG", "+HypM", "+TurnIG"]
SPEC = {
    "werewolf": dict(roles=("werewolf", "seer", "witch", "hunter", "villager"), adv="werewolf"),
    "mafia": dict(roles=("mafioso", "bystander"), adv="mafioso"),
    "avalon": dict(roles=("merlin", "percival", "morgana", "assassin", "servant"), adv=("morgana", "assassin")),
}
CABAL_JSON = {"werewolf": "confirmation.json", "mafia": "mafia.json", "avalon": "avalon.json"}


def mafia_pid_map(uuid):
    path = os.path.join(CABAL_ROOT, "data/raw/external/mafia_ucb/dataset/mafia_dataset", f"{uuid}-data", "node.csv")
    with open(path, newline="", encoding="utf-8-sig") as f:
        nodes = [r for r in csv.DictReader(f) if r["type"] in ("mafioso", "bystander")]
    nodes.sort(key=lambda r: int(r["id"]))  # same id mapping as data_preparation/cross_game_datasets.py
    return {r["property1"]: i + 1 for i, r in enumerate(nodes)}


def game_key(game, rec):
    stem = rec["file"].replace("_constraints.json", "")
    if game == "werewolf":
        return rec["game_id"], {p: int(p[1:]) for p in rec["players"]}
    if game == "mafia":
        return f"game_mafia_{stem}", mafia_pid_map(stem)
    return f"game_avalon_{stem}", {p: int(p.split("-")[1]) for p in rec["players"]}


def norm_role(game, r):
    r = r.lower()
    if game == "avalon" and r.startswith("servant"):
        return "servant"
    if game == "mafia" and r == "mafia":
        return "mafioso"
    return r


def quota(game, n):
    if game == "werewolf":
        return {"werewolf": 3, "seer": 1, "witch": 1, "hunter": 1, "villager": 3}, None
    if game == "avalon":
        return {"merlin": 1, "percival": 1, "morgana": 1, "assassin": 1, "servant": 2}, None
    opts = [{"mafioso": k, "bystander": n - k} for k in (1, 2)]
    return opts[0], opts


def score_records(game, path):
    roles, adv = SPEC[game]["roles"], SPEC[game]["adv"]
    out = {s: {"per_game": [], "failures": 0} for s in SETTINGS}
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        gid, pid = game_key(game, rec)
        truth = {pid[p]: norm_role(game, r) for p, r in rec["players"].items()}
        n = len(truth)
        counts, options = quota(game, n)
        prior_opts = options or [counts]
        prior = {r: sum(o.get(r, 0) for o in prior_opts) / len(prior_opts) / n for r in roles}
        days = rec.get("days") or rec.get("quests")
        last = days[max(days, key=int)]["objective"]
        for s in SETTINGS:
            post, best = last[s]["posterior"], last[s]["best"]
            failed = not post or not best
            pred = {pid[p]: norm_role(game, r) for p, r in best.items()}
            probs = {}
            for p, i in pid.items():
                row = post.get(p) or prior
                probs[i] = [float(row.get(r, 0.0)) for r in roles]
            ids = sorted(truth)
            term = dm.evaluate_terminal(pred, truth, counts, roles, adv, options)
            prob = dm.evaluate_probabilities([probs[i] for i in ids], truth, ids, roles=roles, adversary_role=adv)
            out[s]["per_game"].append({"game_id": gid, "terminal": term, "prob": prob, "failed": failed})
            out[s]["failures"] += failed
    return out


def summarize(rows):
    agg = dm.aggregate_terminal_evaluations([r["terminal"] for r in rows])
    pagg = dm.aggregate_probability_evaluations([r["prob"] for r in rows])
    t = agg["terminal_metrics"]
    return {"n": len(rows), "ria": t["ria"], "macro_f1": t["macro_f1"], "wolf_f1": t["wolf_f1"],
            "ria_game_mean": t["ria_game_mean"], "exact": t["game_exact_match"], "valid": t["valid_assignment_rate"],
            "nll": pagg.get("nll"), "brier": pagg.get("brier")}


def per_game_values(rows):
    return {r["game_id"]: {"ria": r["terminal"]["terminal_metrics"]["ria"],
                           "exact": r["terminal"]["terminal_metrics"]["game_exact_match"],
                           "nll": r["prob"]["nll"], "brier": r["prob"]["brier"]} for r in rows}


def ref_per_game(entry):
    return {r["game_id"]: {"ria": r["terminal_metrics"]["ria"],
                           "exact": r["terminal_metrics"]["game_exact_match"],
                           "nll": r["probabilistic_metrics"].get("nll"),
                           "brier": r["probabilistic_metrics"].get("brier")} for r in entry["per_game"]}


def compare(mine, ref):
    common = sorted(set(mine) & set(ref))
    res = {"n_pairs": len(common)}
    for m in ("ria", "exact", "nll", "brier"):
        ids = [g for g in common if mine[g][m] is not None and ref[g][m] is not None]
        if not ids:
            continue
        a, b = [mine[g][m] for g in ids], [ref[g][m] for g in ids]
        boot = dm.paired_bootstrap_ci(a, b)
        perm = dm.paired_permutation_test(a, b)
        res[m] = {"diff": boot["mean_difference"], "ci95": boot["ci_95"], "p": perm["p_value"]}
    return res


def references(game, extra):
    path = os.path.join(CABAL_ROOT, "cabal/results/current", CABAL_JSON[game])
    d = json.load(open(path))
    if game == "werewolf":
        refs = {"cabal_full": ref_per_game(d["variants"]["full"])}
        b = json.load(open(os.path.join(CABAL_ROOT, "cabal/results/current/confirmation_baselines_runner.json")))
        refs["csp4sdg_adapted_v4"] = ref_per_game(b["baseline_results"]["csp4sdg-adapted"])
    else:
        refs = {"cabal": ref_per_game(d["cabal"]),
                "csp4sdg_adapted_v4": ref_per_game(d["baselines"]["csp4sdg-adapted"])}
    for spec in extra:  # name=path to a per_game json written by adapted_v41/score
        name, p = spec.split("=", 1)
        refs[name] = json.load(open(p))
    return refs


if __name__ == "__main__":
    game, path, out_path = sys.argv[1:4]
    scored = score_records(game, path)
    refs = references(game, sys.argv[4:])
    result = {"game": game, "source": path, "settings": {}}
    for s, v in scored.items():
        mine = per_game_values(v["per_game"])
        result["settings"][s] = {"summary": summarize(v["per_game"]), "failures": v["failures"],
                                 "vs": {k: compare(mine, ref) for k, ref in refs.items()},
                                 "per_game": mine}
    result["references"] = {k: {"n": len(r), **{m: sum(x[m] for x in r.values() if x[m] is not None) /
                                               max(1, sum(x[m] is not None for x in r.values()))
                                               for m in ("ria", "exact", "nll", "brier")}}
                            for k, r in refs.items()}
    json.dump(result, open(out_path, "w"), indent=1)
    for s in SETTINGS:
        sm = result["settings"][s]["summary"]
        print(f"{s:8s} n={sm['n']} RIA={sm['ria']:.4f} MF1={sm['macro_f1']:.4f} WF1={sm['wolf_f1']:.4f} "
              f"exact={sm['exact']:.4f} NLL={sm['nll']:.3f} Brier={sm['brier']:.3f} valid={sm['valid']:.3f} "
              f"fail={result['settings'][s]['failures']}")
    for k, r in result["references"].items():
        print("ref", k, json.dumps({m: round(v, 4) for m, v in r.items()}))
