#!/usr/bin/env python3
"""Evaluate audit arms on confirmation.

For each arm the locked confirmation_pool4 snapshot is copied with the arm's pooled
beliefs, ESS and pool size; validated_raw_first_osm_results then rebuilds the
mechanical + OSM snapshot with build_snapshot, so belief columns and the entropy
column of node_features are recomputed from the new beliefs. Three read-outs:
  lang   Language + quota decoding (dhi_only path, decode_constrained with public roles)
  lean   retained corrector, without_relations=True (CABAL 'without_osm')
  full   retained corrector full, log-pooled with lean (CABAL 'full')
LOCKED = unchanged v4 snapshots (parity check against results/current/confirmation.json).

Usage: python evaluate_arms.py --arm-dir out --output results.json [--arms R,O,T,S,A]
"""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import torch

CABAL = Path(os.environ.get("CABAL", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(CABAL))

from experiments.cabal_pipeline import evaluate_probability_pool  # noqa: E402
from experiments.relational_correction_protocol import (  # noqa: E402
    _dhi_summary, _evaluate_fixed_predictions, _snapshot_games, load_manifest,
    merge_snapshot_caches, validated_raw_first_osm_results)
from legal_world_decoding import (aggregate_probability_evaluations,  # noqa: E402
                                  aggregate_terminal_evaluations,
                                  evaluate_probabilities, evaluate_terminal,
                                  paired_bootstrap_ci, paired_permutation_test)
from public_record import game_data as common  # noqa: E402
from relational_correction import load_grc_checkpoint, predict_grc_ensemble  # noqa: E402

TERMINAL = ("ria", "macro_f1", "wolf_f1", "game_exact_match")
PROBABILITY = ("nll", "brier")


def load_jsonl(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            rows[row["game_id"]] = row  # last write wins
    return rows


def evaluate_snapshots(models, snapshots, sources, ids, args, osm_weight):
    results = validated_raw_first_osm_results(
        ids, snapshots, sources, args.data_dir, args.osm_dir)
    games = _snapshot_games(results, unlabelled=True)
    full_pred = predict_grc_ensemble(models, games)
    lean_pred = predict_grc_ensemble(
        models, games, forward_options={"without_relations": True})
    lean = _evaluate_fixed_predictions(lean_pred, results)
    full = evaluate_probability_pool(
        _evaluate_fixed_predictions(full_pred, results), lean, results, osm_weight)
    return {"lang": _dhi_summary(results), "lean": lean, "full": full}


def evaluate_sc(rows, ids, data_dir):
    terminal, probability, per_game = [], [], []
    for gid in ids:
        game = common.load_game(str(Path(data_dir) / f"{gid}.json"))
        context = common.public_game_context(game)
        truth = common.true_hypothesis(game)
        pred = {int(k): v for k, v in rows[gid]["prediction"].items()}
        beliefs = {int(k): v for k, v in rows[gid]["beliefs"].items()} or None
        t = evaluate_terminal(pred, truth, context.role_count_map, context.role_names,
                              context.spec.adversary_role, context.role_count_option_maps)
        p = evaluate_probabilities(beliefs, truth, sorted(truth), roles=context.role_names,
                                   adversary_role=context.spec.adversary_role)
        terminal.append(t)
        probability.append(p)
        per_game.append({"game_id": gid, "terminal_metrics": t["terminal_metrics"],
                         "probabilistic_metrics": p})
    summary = aggregate_terminal_evaluations(terminal)
    summary["probabilistic_metrics"] = aggregate_probability_evaluations(probability)
    summary["per_game"] = per_game
    return summary


def per_game(summary, metric):
    out = {}
    for row in summary["per_game"]:
        source = row["terminal_metrics"] if metric in TERMINAL else row["probabilistic_metrics"]
        out[row["game_id"]] = source[metric]
    return out


def paired(left, right, ids):
    """left - right on the given games, every reported metric."""
    result = {}
    for metric in TERMINAL + PROBABILITY:
        a, b = per_game(left, metric), per_game(right, metric)
        x, y = [a[g] for g in ids], [b[g] for g in ids]
        result[metric] = {"bootstrap": paired_bootstrap_ci(x, y),
                          "permutation_p": paired_permutation_test(x, y)["p_value"]}
    return result


def headline(summary, ids=None):
    rows = [r for r in summary["per_game"] if ids is None or r["game_id"] in ids]
    out = {"n_games": len(rows)}
    for metric in TERMINAL:
        out[metric] = sum(r["terminal_metrics"][metric] for r in rows) / len(rows)
    for metric in PROBABILITY:
        out[metric] = sum(r["probabilistic_metrics"][metric] for r in rows) / len(rows)
    out["macro_f1_pooled"] = summary["terminal_metrics"]["macro_f1"] if ids is None else None
    out["wolf_f1_pooled"] = summary["terminal_metrics"]["wolf_f1"] if ids is None else None
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-dir", required=True)
    parser.add_argument("--arms", default="R,O,T,S,A")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--data-dir", default=str(CABAL / "data/confirmation_records"))
    parser.add_argument("--osm-dir", default=str(CABAL / "data/relational_grounding_confirmation"))
    parser.add_argument("--snapshots", default=str(
        CABAL / "data/belief_cache/snapshots/confirmation_pool4"))
    parser.add_argument("--checkpoint-dir", default=str(
        CABAL / "data/relational_correction_checkpoints/confirmation_k4"))
    args = parser.parse_args()
    config = json.load(open(CABAL / "experiments/cabal_config.json"))["grc"]
    _, all_ids, _ = load_manifest(CABAL / "experiments/confirmation_1100.json",
                                  require_test_purpose=True)
    models = [load_grc_checkpoint(Path(args.checkpoint_dir) / f"refit_seed_{s}.pt")[0]
              for s in config["seeds"]]
    snapshots, sources = merge_snapshot_caches([args.snapshots], all_ids)
    arm_dir = Path(args.arm_dir)
    arms = {}
    for arm in args.arms.split(","):
        path = arm_dir / f"{arm}.jsonl"
        if path.exists():
            arms[arm] = load_jsonl(path)
    have_sc = (arm_dir / "SC.jsonl").exists()
    sc_rows = load_jsonl(arm_dir / "SC.jsonl") if have_sc else {}
    ids_all = [g for g in all_ids if all(g in rows for rows in arms.values())
               and (not have_sc or g in sc_rows)]
    if args.limit:
        ids_all = ids_all[:args.limit]
    weight = config["osm_correction_weight"]

    out = {"purpose": "post-hoc rebuttal analysis: audit evidence arms",
           "n_games_common": len(ids_all), "readouts": {}, "summary": {}, "coverage": {}}
    readouts = {"LOCKED": evaluate_snapshots(models, snapshots, sources, all_ids
                                             if not args.limit else ids_all, args, weight)}
    for arm, rows in arms.items():
        ids = [g for g in all_ids if g in rows][:args.limit] if args.limit else \
            [g for g in all_ids if g in rows]
        out["coverage"][arm] = len(ids)
        changed = {}
        for gid in ids:
            row = rows[gid]
            snap = snapshots[gid]
            beliefs = torch.tensor(row["beliefs"], dtype=snap.dhi_beliefs.dtype)
            assert beliefs.shape == snap.dhi_beliefs.shape
            changed[gid] = replace(snap, dhi_beliefs=beliefs, ess=float(row["ess"]),
                                   pool_size=int(row["n_parsed"]))
        readouts[arm] = evaluate_snapshots(models, changed, sources, ids, args, weight)
    if have_sc:
        ids = [g for g in all_ids if g in sc_rows]
        out["coverage"]["SC"] = len(ids)
        readouts["SC"] = {"sc": evaluate_sc(sc_rows, ids, args.data_dir)}

    for name, block in readouts.items():
        out["summary"][name] = {k: headline(v) for k, v in block.items()}
    # Paired comparisons on the games both sides cover.
    comparisons = {}

    def common_ids(*blocks):
        sets = [set(r["game_id"] for r in b["per_game"]) for b in blocks]
        return [g for g in all_ids if all(g in s for s in sets)]

    if "R" in readouts:
        for other in ("O", "T", "S", "A"):
            if other in readouts:
                for ro in ("lang", "lean", "full"):
                    left, right = readouts["R"][ro], readouts[other][ro]
                    ids = common_ids(left, right)
                    comparisons[f"R-{other}:{ro}"] = {"n": len(ids), **paired(left, right, ids)}
        for ro in ("lang", "lean", "full"):
            left, right = readouts["R"][ro], readouts["LOCKED"][ro]
            ids = common_ids(left, right)
            comparisons[f"R(v4.1)-LOCKED(v4):{ro}"] = {"n": len(ids), **paired(left, right, ids)}
        if "SC" in readouts:
            for ro in ("lang", "lean", "full"):
                left, right = readouts["R"][ro], readouts["SC"]["sc"]
                ids = common_ids(left, right)
                comparisons[f"R:{ro}-SC"] = {"n": len(ids), **paired(left, right, ids)}
    out["paired"] = comparisons
    out["per_game"] = {name: {ro: [{"game_id": r["game_id"],
                                    "terminal_metrics": r["terminal_metrics"],
                                    "probabilistic_metrics": r["probabilistic_metrics"]}
                                   for r in v["per_game"]]
                              for ro, v in block.items()}
                       for name, block in readouts.items()}
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"summary": out["summary"], "coverage": out["coverage"]}, indent=1))
    for key, value in comparisons.items():
        b = value["ria"]["bootstrap"]
        print(f"{key:28s} n={value['n']} dRIA={b['mean_difference']*100:+.2f} "
              f"CI=[{b['ci_95'][0]*100:+.2f},{b['ci_95'][1]*100:+.2f}] p={value['ria']['permutation_p']:.4f}")


if __name__ == "__main__":
    main()
