"""Score the v4.1 adapted CSP4SDG replay with the same metrics; writes summary +
per-game values (usable as a reference in ../score.py: name=<this per_game file>).
Usage: python score.py <solve.json> <summary.json> <per_game.json>"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import score as S  # noqa: E402

rows_in, out_sum, out_pg = sys.argv[1:4]
roles = S.SPEC["werewolf"]["roles"]
counts, _ = S.quota("werewolf", 9)
rows = []
for r in json.load(open(rows_in)):
    truth = {int(k): v for k, v in r["truth"].items()}
    pred = {int(k): v for k, v in r["pred"].items()}
    ids = sorted(truth)
    rows.append({"game_id": r["game_id"], "failed": False,
                 "terminal": S.dm.evaluate_terminal(pred, truth, counts, roles, "werewolf"),
                 "prob": S.dm.evaluate_probabilities(r["probs"], truth, ids, roles=roles, adversary_role="werewolf")})
mine = S.per_game_values(rows)
refs = S.references("werewolf", [])
summary = {"summary": S.summarize(rows), "vs": {k: S.compare(mine, v) for k, v in refs.items()},
           "references": {k: {m: sum(x[m] for x in v.values()) / len(v) for m in ("ria", "exact", "nll", "brier")}
                          for k, v in refs.items()}}
json.dump(summary, open(out_sum, "w"), indent=1)
json.dump(mine, open(out_pg, "w"))
print(json.dumps(summary["summary"]), json.dumps(summary["references"]))
