#!/usr/bin/env python3
"""Development-only CV for the Raw-DHI + OSM residual intervention.

This command is deliberately API-free and has no fixed-test argument.  It is
used to decide whether the structured OSM graph adds value while holding the
Raw-DHI beliefs, folds, optimiser and random seeds constant.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from legal_world_decoding import paired_bootstrap_ci, paired_permutation_test
from experiments.relational_correction_protocol import (
    load_manifest,
    merge_snapshot_caches,
    validated_raw_first_osm_results,
)
from experiments.cabal_pipeline import (_grc_training_snapshots,
                                evaluate_grc_runs,
                                evaluate_probability_pool)
from relational_correction import cross_validate_grc


OSM_CORRECTION_WEIGHTS = (0.0, 0.1, 0.2, 0.25, 1 / 3, 0.5, 0.75, 1.0)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _paired(full, without_osm):
    full_rows = {row["game_id"]: row["terminal_metrics"]
                 for row in full["per_game"]}
    raw_rows = {row["game_id"]: row["terminal_metrics"]
                for row in without_osm["per_game"]}
    if set(full_rows) != set(raw_rows):
        raise ValueError("OSM and no-OSM predictions cover different games")
    output = {}
    for metric in ("ria", "macro_f1", "wolf_f1"):
        game_ids = sorted(full_rows)
        left = [full_rows[game_id][metric] for game_id in game_ids]
        right = [raw_rows[game_id][metric] for game_id in game_ids]
        output[metric] = {
            "full_minus_without_osm": sum(a - b for a, b in zip(left, right))
            / len(left),
            "bootstrap": paired_bootstrap_ci(left, right),
            "permutation": paired_permutation_test(left, right),
        }
    return output


def run(args):
    manifest, game_ids, manifest_hash = load_manifest(args.manifest)
    purpose = str(manifest.get("purpose", "")).lower()
    if "development" not in purpose or "test" in purpose:
        raise ValueError("manifest must be development-only")
    folds = manifest["folds"]
    if args.per_fold_limit is not None:
        folds = [fold[:args.per_fold_limit] for fold in folds]
        game_ids = [game_id for fold in folds for game_id in fold]
    snapshots, sources = merge_snapshot_caches([args.raw_snapshot_cache],
                                                game_ids)
    started = time.time()
    rows = validated_raw_first_osm_results(
        game_ids, snapshots, sources, args.data_dir, args.osm_dir)
    games = {row["game_id"]: _grc_training_snapshots(row) for row in rows}
    runs = cross_validate_grc(
        games, folds=len(folds), seeds=tuple(args.seeds),
        epochs=args.epochs, lr=args.lr, hidden_dim=args.hidden_dim,
        n_layers=args.n_layers, dropout=args.dropout,
        smoothing=args.smoothing, fold_game_ids=folds,
        selection_metric=args.selection_metric, batch_size=args.batch_size,
        staged_osm=True)
    run_info = [{key: value for key, value in run.items() if key != "model"}
                for run in runs]
    base_summaries = {
        "full": evaluate_grc_runs(runs, rows),
        "without_osm": evaluate_grc_runs(
            runs, rows, forward_options={"without_relations": True}),
    }
    calibration_rows = []
    for weight in OSM_CORRECTION_WEIGHTS:
        summary = evaluate_probability_pool(
            base_summaries["full"], base_summaries["without_osm"],
            rows, weight)
        calibration_rows.append({
            "weight": weight,
            "ria": summary["terminal_metrics"]["ria"],
            "macro_f1": summary["terminal_metrics"]["macro_f1"],
            "summary": summary,
        })
    # Primary development objective is RIA.  The ordered grid makes ties
    # choose the smallest correction, limiting semantic overreach.
    selected = max(calibration_rows, key=lambda row: row["ria"])
    summaries = {
        "full": selected["summary"],
        "uncalibrated_full": base_summaries["full"],
        "without_osm": base_summaries["without_osm"],
    }
    for name in summaries:
        summaries[name]["runs"] = run_info
    for name in ("full", "uncalibrated_full", "without_osm"):
        print(name, json.dumps({
            "terminal_metrics": summaries[name]["terminal_metrics"],
            "probabilistic_metrics": summaries[name]["probabilistic_metrics"],
        }, ensure_ascii=False), flush=True)

    payload = {
        "result_schema_version": 1,
        "purpose": "development_only_osm_residual_screen",
        "api_calls": 0,
        "manifest": {
            "path": os.path.abspath(args.manifest),
            "sha256": manifest_hash,
            "n_games": len(game_ids),
            "per_fold_limit": args.per_fold_limit,
        },
        "raw_snapshot_cache": {
            "path": os.path.abspath(args.raw_snapshot_cache),
            "file_count": len(snapshots),
        },
        "inputs": {
            "data_dir": os.path.abspath(args.data_dir),
            "osm_dir": os.path.abspath(args.osm_dir),
        },
        "config": {
            "epochs": args.epochs,
            "seeds": list(args.seeds),
            "lr": args.lr,
            "hidden_dim": args.hidden_dim,
            "n_layers": args.n_layers,
            "dropout": args.dropout,
            "smoothing": args.smoothing,
            "batch_size": args.batch_size,
            "selection_metric": args.selection_metric,
            "full_training": "mechanical_then_frozen_osm_residual",
            "osm_probability_fusion": "logarithmic_pool",
            "osm_correction_weight_grid": list(OSM_CORRECTION_WEIGHTS),
            "selected_osm_correction_weight": selected["weight"],
        },
        "elapsed_seconds": time.time() - started,
        "variants": summaries,
        "paired_comparisons": _paired(
            summaries["full"], summaries["without_osm"]),
        "uncalibrated_paired_comparisons": _paired(
            summaries["uncalibrated_full"], summaries["without_osm"]),
        "osm_correction_selection": [{
            "weight": row["weight"], "ria": row["ria"],
            "macro_f1": row["macro_f1"],
        } for row in calibration_rows],
        "input_hashes": {
            "manifest": _sha256(args.manifest),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temporary, output)
    print(f"saved {output}", flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(
        description="API-free development CV for the OSM residual")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--raw-snapshot-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data/werewolf_records"))
    parser.add_argument("--osm-dir", default=str(PROJECT_ROOT / "data/relational_grounding"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--per-fold-limit", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=.1)
    parser.add_argument("--smoothing", type=float, default=.05)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--selection-metric", choices=("ria", "loss"),
                        default="ria")
    args = parser.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or not args.seeds
            or (args.per_fold_limit is not None
                and args.per_fold_limit < 1)):
        parser.error("epochs, batch size and seeds must be positive/non-empty")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")
    run(args)


if __name__ == "__main__":
    main()
