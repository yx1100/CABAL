"""Re-decode CoT / ReAct / LLM-Global through the shared quota decoder.

Offline replay of the locked v4 API cache. The only change: when a raw hard
answer is incomplete or illegal, the LLM repair call is replaced by
decode_constrained over a smoothed one-hot belief built from the raw answer
(the decoder every probabilistic method uses). Legal raw answers are kept.
Usage: python shared_decoder.py run <cabal_root> <out.json> | stats <out.json> <confirmation.json>
"""
import json, os, sys
from multiprocessing import Pool

HIT = 0.9  # mass on the role the raw answer names; the rest is spread evenly


def _patched(predictions, game, method, api_key, messages, llm_call):
    from baselines.base import (BaselineOutputError, get_player_ids, get_roles,
                                public_confirmed_roles,
                                require_complete_legal_assignment)
    from legal_world_decoding import decode_constrained
    try:
        return require_complete_legal_assignment(predictions, game, method), {
            "shared_decoder": False}
    except BaselineOutputError as error:
        reason = error.diagnostics["reason"]
    roles, pids = list(get_roles(game)), get_player_ids(game)
    rest = (1 - HIT) / (len(roles) - 1)
    beliefs = [[(HIT if predictions.get(p) == r else rest) if predictions.get(p) in roles
                else 1 / len(roles) for r in roles] for p in pids]
    legal = decode_constrained(beliefs, pids, game["role_counts"],
                               fixed_roles=public_confirmed_roles(game), roles=roles,
                               role_count_options=game.get("role_count_options"))
    return legal, {"shared_decoder": True, "raw_failure": reason,
                   "raw_parsed_players": len(set(predictions) & set(pids))}


def run_chunk(task):
    root, method, gids = task
    os.chdir(root); sys.path.insert(0, root)
    from public_record import game_data as common
    from support.api_client import configure_runtime
    import baselines.cot, baselines.direct, baselines.react
    for module in (baselines.cot, baselines.direct, baselines.react):
        module.require_or_repair_assignment = _patched
    from baselines import BASELINE_MAP
    from legal_world_decoding.decoding_metrics import evaluate_terminal
    configure_runtime(cache_dir="data/belief_cache/api/confirmation", offline=True)
    rows = []
    for gid in gids:
        game = common.load_game(f"data/confirmation_records/{gid}.json")
        view, speeches = common.public_game_view(game), common.extract_public_evidence(game)
        truth = common.true_hypothesis(game)
        try:
            result = BASELINE_MAP[method](view, speeches, "offline")
        except Exception as error:  # cache miss or parse failure: report, never guess
            rows.append({"game_id": gid, "status": "failed", "error": repr(error)[:300]})
            continue
        pred = {int(k): v for k, v in result["predictions"].items()}
        metrics = evaluate_terminal(pred, truth, view["role_counts"],
                                    role_count_options=view["role_count_options"])
        rows.append({"game_id": gid, "status": "success",
                     "prediction": {str(k): v for k, v in pred.items()},
                     "diagnostics": result["diagnostics"],
                     "terminal_metrics": {k: metrics["terminal_metrics"][k] for k in
                                          ("ria", "macro_f1", "wolf_f1", "game_exact_match")}})
    return method, rows


def run(root, out):
    locked = json.load(open(os.path.join(root, "../cabal/results/current/confirmation_baselines_runner.json")))
    gids = sorted(r["game_id"] for r in locked["baseline_results"]["cot"]["per_game"])
    tasks = [(root, m, gids[i::5]) for m in ("cot", "react", "llm-global") for i in range(5)]
    result = {}
    with Pool(15) as pool:
        for method, rows in pool.imap_unordered(run_chunk, tasks):
            result.setdefault(method, []).extend(rows)
            print(method, len(result[method]), flush=True)
    json.dump(result, open(out, "w"), ensure_ascii=False)


def _boot(diff, n=10000, seed=42):
    import numpy as np
    rng = np.random.default_rng(seed); d = np.asarray(diff)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    signs = rng.choice([-1, 1], (n, len(d)))
    p = ((np.abs((signs * d).mean(1)) >= abs(d.mean())).sum() + 1) / (n + 1)
    return d.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), p


def stats(out, root_current):
    new = json.load(open(out))
    base = os.path.join(root_current, "results/current")
    locked = json.load(open(f"{base}/confirmation_baselines_runner.json"))["baseline_results"]
    cabal = {r["game_id"]: r["terminal_metrics"] for r in
             json.load(open(f"{base}/confirmation.json"))["variants"]["full"]["per_game"]}
    keys = ("ria", "macro_f1", "wolf_f1", "game_exact_match")
    for method, rows in new.items():
        ok = {r["game_id"]: r for r in rows if r["status"] == "success"}
        old = {r["game_id"]: r for r in locked[method]["per_game"] if r["status"] == "success"}
        changed = [g for g in ok if ok[g]["diagnostics"].get("shared_decoder")]
        # sanity: legal raw answers must reproduce the locked prediction exactly
        same = sum(ok[g]["prediction"] == old[g]["prediction"] for g in ok
                   if g in old and not ok[g]["diagnostics"].get("shared_decoder"))
        kept = sum(1 for g in ok if g in old and not ok[g]["diagnostics"].get("shared_decoder"))
        print(f"\n## {method}: n={len(ok)} failed={len(rows)-len(ok)} re-decoded={len(changed)} "
              f"legal-raw reproduce locked {same}/{kept}")
        for k in keys:
            mean_new = 100 * sum(ok[g]["terminal_metrics"][k] for g in ok) / len(ok)
            common_old = [g for g in ok if g in old]
            d_lock = _boot([100 * (ok[g]["terminal_metrics"][k] - old[g]["terminal_metrics"][k]) for g in common_old])
            d_cab = _boot([100 * (ok[g]["terminal_metrics"][k] - cabal[g][k]) for g in ok])
            sub = _boot([100 * (ok[g]["terminal_metrics"][k] - old[g]["terminal_metrics"][k]) for g in changed if g in old]) if changed else None
            print(f"{k:16s} shared={mean_new:6.2f}  vs locked {d_lock[0]:+.2f} [{d_lock[1]:+.2f},{d_lock[2]:+.2f}] p={d_lock[3]:.3g}"
                  f"  vs CABAL {d_cab[0]:+.2f} [{d_cab[1]:+.2f},{d_cab[2]:+.2f}] p={d_cab[3]:.3g}"
                  + (f"  | re-decoded games only {sub[0]:+.2f} (n={len([g for g in changed if g in old])})" if sub else ""))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(os.path.abspath(sys.argv[2]), sys.argv[3])
    else:
        stats(sys.argv[2], sys.argv[3])
