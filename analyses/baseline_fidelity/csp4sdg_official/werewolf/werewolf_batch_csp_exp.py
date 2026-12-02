"""
batch CSP inference for the Werewolf confirmation corpus, written in the style
of the official Mafia/mafia_batch_csp_exp.py and Avalon_NLU/avalon_batch_csp_exp.py.
The solver is the official sdg_framework.SDGModel, unchanged.

Objective view only (the paper's comparison is leak-free); the five official
settings are evaluated after every game-day with cumulative evidence,
assertions and hypotheses, exactly as in the official scripts.

evidence mode
  audited : hard evidence = verified public mechanics only (werewolf
            self-explosion; hunter shot when the shooter is recorded, which
            never happens in this corpus).  This plays the role of the
            paper's manual hard-constraint audit.
  raw     : hard evidence exactly as extracted by the LLM.

Usage:
  python werewolf_batch_csp_exp.py <games_dir> <constraints_dir> <out.jsonl> <audited|raw> [final_only] [nproc]
"""

import json, math, sys
from copy import deepcopy
from multiprocessing import Pool
from pathlib import Path

from sdg_framework import SDGModel
from werewolf_board import SCHEMA, ROLE_COUNTS, role_is, role_not, wolf_at_least, is_good_pred, is_wolf_pred

ROLES = set(ROLE_COUNTS)
SETS = {"werewolf", "good"}


# ---------- MAP (official) ----------
def map_world(model: SDGModel):
    best, score = {}, -math.inf
    for w in model._worlds():
        m = sum(1 for s in model.mul_soft if s.func(w))
        s = sum(sa.weight for sa in model.add_soft if sa.func(w))
        val = m * math.log(model.A_base) + math.log(1 + s)
        if val > score:
            best, score = w, val
    return best


# ---------- post-processing described in the paper (normalise / type-check / dedupe) ----------
def clean(items, players, kind):
    out, seen, dropped = [], set(), 0
    for c in items or []:
        try:
            t, a = c["type"], c["args"]
            if kind == "evidence":
                ok = t in ("role_is", "role_not") and a["player"] in players and a["role"] in ROLES
            elif kind == "assertions":
                ok = a["speaker"] in players and (
                    (t == "assert_role_is" and a["role"] in ROLES) or
                    (t == "assert_role_in" and a["target"] in players and a["set"] in SETS))
            else:
                ok = (t == "hypo_role_in" and a["speaker"] in players
                      and a["target"] in players and a["set"] in SETS)
        except (KeyError, TypeError):
            ok = False
        key = json.dumps(c, sort_keys=True)
        if not ok or key in seen:
            dropped += 1
            continue
        seen.add(key)
        out.append(c)
    return out, dropped


def build_pred(c):
    t, a = c["type"], c["args"]
    if t == "role_is":
        return role_is(a["player"], a["role"])
    if t == "role_not":
        return role_not(a["player"], a["role"])
    if t == "wolf_at_least":
        return wolf_at_least(a["team"], a.get("min", 1))
    raise ValueError(t)


def add_assert(model, c):
    t, a = c["type"], c["args"]
    if t == "assert_role_is":
        model.add_assertion(a["speaker"], role_is(a["speaker"], a["role"]))
    elif t == "assert_role_in":
        pred = is_wolf_pred(a["target"]) if a["set"] == "werewolf" else is_good_pred(a["target"])
        model.add_assertion(a["speaker"], pred)


def add_hypo(model, c):
    a = c["args"]
    w = c.get("weight", 0.2)
    aw = c.get("auto_weight", False)
    pred = is_wolf_pred(a["target"]) if a["set"] == "werewolf" else is_good_pred(a["target"])
    model.add_hypothesis(a["speaker"], pred, weight=w, auto_weight=aw)


SETTINGS = [
    ("Strict",   False, False, False, False),
    ("+Assert",  True,  False, False, False),
    ("+HypIG",   True,  True,  True,  False),
    ("+HypM",    True,  True,  False, False),
    ("+TurnIG",  True,  True,  True,  True),
]


def run_game(args):
    game_fp, cons_fp, mode, final_only = args
    game = json.loads(Path(game_fp).read_text(encoding="utf-8"))
    data = json.loads(Path(cons_fp).read_text(encoding="utf-8"))
    role_of = {p["name"]: p["role"] for p in game["players"]}
    players = list(role_of)
    verified = game["verified_evidence"]

    record = {"file": Path(cons_fp).name, "game_id": game["game_id"], "cond": "ALL",
              "players": role_of, "days": {}, "stats": {}}
    hard_acc, assert_acc, hypo_acc = [], [], []
    days = sorted(data["days"], key=lambda d: d["day"])
    stats = {"dropped": 0, "llm_evidence": [], "verified_evidence": verified}
    for i, day in enumerate(days):
        idx = day["day"]
        ev, d1 = clean(day.get("evidence"), players, "evidence")
        ass, d2 = clean(day.get("assertions"), players, "assertions")
        hyp, d3 = clean(day.get("hypotheses"), players, "hypotheses")
        stats["dropped"] += d1 + d2 + d3
        stats["llm_evidence"] += [{"round": idx, **c} for c in ev]
        # IG weighting is requested for every hypothesis, as batch_avalon_llm(use_ig=True) does.
        hyp = [{**c, "auto_weight": True} for c in hyp]
        if mode == "audited":
            ev = [{"type": c["type"], "args": c["args"]} for c in verified if c["round"] == idx]
        hard_acc.extend(ev)
        assert_acc.extend(ass)
        hypo_acc.extend(hyp)
        if final_only and i < len(days) - 1:
            continue

        base = SDGModel(players, deepcopy(SCHEMA))
        for c in hard_acc:
            base.add_evidence(build_pred(c))
        out = {}
        for title, ua, uh, auto, only_today in SETTINGS:
            model = deepcopy(base)
            if ua:
                for c in assert_acc:
                    add_assert(model, c)
            if uh:
                for c in (hyp if only_today else hypo_acc):
                    add_hypo(model, c if auto else {**c, "auto_weight": False})
            post = {}
            try:
                post, _, _ = model.evaluate_advanced() if (ua or uh) else model.evaluate_hard_only()
            except Exception:
                pass
            try:
                best = map_world(model)
            except Exception:
                best = {}
            out[title] = {"posterior": post, "best": best}
        record["days"][idx] = {"objective": out}
    stats.update(n_assert=len(assert_acc), n_hypo=len(hypo_acc), n_hard=len(hard_acc), n_days=len(days))
    record["stats"] = stats
    return record


if __name__ == "__main__":
    games_dir, cons_dir, out_fp, mode = sys.argv[1:5]
    final_only = len(sys.argv) > 5 and sys.argv[5] == "final_only"
    nproc = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    tasks = [(Path(games_dir) / fp.name.replace("_constraints", ""), fp, mode, final_only)
             for fp in sorted(Path(cons_dir).glob("*_constraints.json"))]
    with open(out_fp, "w", encoding="utf-8") as fout, Pool(nproc) as pool:
        for k, rec in enumerate(pool.imap_unordered(run_game, tasks, chunksize=2), 1):
            fout.write(json.dumps(rec) + "\n")
            if k % 50 == 0:
                print("done", k, flush=True)
    print("Done. Results ->", out_fp)
