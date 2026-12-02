#!/usr/bin/env python3
"""API-free formal OOF evaluation for a small external game dataset.

OSM, one-call Raw-DHI and baselines are prepared once.  This stage validates
their exact coverage, trains the configured staged GRC recipe out of fold, reuses
the same models for all structural ablations, and writes paired statistics.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from legal_world_decoding import (aggregate_probability_evaluations,
                        aggregate_terminal_evaluations, holm_correction,
                        paired_bootstrap_ci, paired_permutation_test)
from experiments.relational_correction_protocol import (grc_recipe_from_config,
                                         merge_snapshot_caches,
                                         validated_raw_first_osm_results)
from experiments.cabal_pipeline import (evaluate_grc_runs,
                                evaluate_probability_pool,
                                summarize_dhi_without_quota)
from relational_correction import cross_validate_fixed_staged_grc
from support.provenance import compact_provenance, source_provenance


EXPECTED_BASELINES = (
    "llm-global", "cot", "cot-sc", "csp4sdg-adapted", "labtom-adapted",
    "react", "bird-adapted",
)
METRICS = ("ria", "macro_f1", "wolf_f1")


def _read(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _validate_manifest(path):
    value = _read(path)
    if value.get("dataset") not in ("avalon_nlu", "mafia_ucb"):
        raise ValueError("cross-game formal evaluation supports Avalon or Mafia")
    rows = value.get("games")
    folds = value.get("folds")
    if not isinstance(rows, list) or not rows or not isinstance(folds, list):
        raise ValueError("dataset manifest lacks games or folds")
    ids = [row.get("game_id") for row in rows]
    flattened = [game_id for fold in folds for game_id in fold]
    if (len(folds) != 5 or len(ids) != len(set(ids))
            or sorted(ids) != sorted(flattened)):
        raise ValueError("manifest must provide five exact game-level folds")
    if value.get("n_games") != len(ids):
        raise ValueError("manifest game count mismatch")
    return value, ids


def _validate_baselines(baselines, game_ids):
    """Check exact successful baseline coverage for the supplied games."""
    expected = set(game_ids)
    if not isinstance(baselines, dict) or set(baselines) != set(EXPECTED_BASELINES):
        raise ValueError("baseline result must contain all configured baselines")
    for name, result in baselines.items():
        entries = result.get("per_game", ())
        if ({row.get("game_id") for row in entries} != expected
                or any(row.get("status") != "success" for row in entries)
                or result.get("successful_games") != len(game_ids)):
            raise ValueError(f"baseline {name} lacks exact successful coverage")
    return baselines


def _dhi_summary(results):
    evaluations = [{"terminal_metrics": row["terminal_metrics"],
                    "role_metrics": row["role_metrics"]}
                   for row in results]
    summary = aggregate_terminal_evaluations(evaluations)
    summary["probabilistic_metrics"] = aggregate_probability_evaluations(
        [row["probabilistic_metrics"] for row in results])
    summary["per_game"] = [{
        "game_id": row["game_id"],
        "prediction": row["prediction"],
        "terminal_metrics": row["terminal_metrics"],
        "probabilistic_metrics": row["probabilistic_metrics"],
    } for row in results]
    return summary


def _paired(reference, alternatives):
    reference_rows = {row["game_id"]: row["terminal_metrics"]
                      for row in reference["per_game"]}
    output = {}
    for name, alternative in alternatives.items():
        rows = {row["game_id"]: row["terminal_metrics"]
                for row in alternative["per_game"]}
        if set(rows) != set(reference_rows):
            raise ValueError(f"paired coverage mismatch: {name}")
        output[name] = {}
        for metric in METRICS:
            ids = sorted(rows)
            left = [reference_rows[game_id][metric] for game_id in ids]
            right = [rows[game_id][metric] for game_id in ids]
            output[name][metric] = {
                "bootstrap": paired_bootstrap_ci(left, right),
                "permutation": paired_permutation_test(left, right),
            }
    # One correction family per metric avoids mixing different estimands.
    for metric in METRICS:
        names = list(output)
        corrected = holm_correction([
            output[name][metric]["permutation"]["p_value"] for name in names])
        for name, value in zip(names, corrected):
            output[name][metric]["holm"] = value
    return output


def _source_efficiency(payload):
    """Read efficiency from either a runner output or a prior cross result."""
    if isinstance(payload.get("efficiency"), dict):
        return payload["efficiency"]
    dhi_rows = payload.get("game_results", ())
    return {
        "dhi": {
            "api_calls": sum(row["efficiency"]["api_calls"] for row in dhi_rows),
            "prompt_tokens": sum(row["efficiency"]["prompt_tokens"]
                                 for row in dhi_rows),
            "completion_tokens": sum(row["efficiency"]["completion_tokens"]
                                     for row in dhi_rows),
            "estimated_cost_cny": sum(
                row["efficiency"]["estimated_cost_cny"] or 0
                for row in dhi_rows),
        },
        "baselines": {
            name: result.get("efficiency", {})
            for name, result in payload["baseline_results"].items()
        },
        "runtime": payload.get("config", {}).get("api_runtime"),
    }


def run(args):
    started = time.perf_counter()
    manifest, game_ids = _validate_manifest(args.manifest)
    provenance = compact_provenance(source_provenance(ROOT))
    baseline_payload = _read(args.baseline_result)
    baselines = _validate_baselines(
        baseline_payload.get("baseline_results")
        or baseline_payload.get("baselines"), game_ids)
    snapshots, sources = merge_snapshot_caches(
        [args.raw_snapshot_cache], game_ids)
    results = validated_raw_first_osm_results(
        game_ids, snapshots, sources, args.data_dir, args.osm_dir)
    games = {row["game_id"]: [row["final_grc_snapshot"]]
             for row in results}
    runs = cross_validate_fixed_staged_grc(
        games, fold_game_ids=manifest["folds"],
        mechanical_epochs=args.mechanical_epochs,
        osm_epochs=args.osm_epochs, seeds=tuple(args.seeds),
        checkpoint_dir=args.checkpoint_dir,
        lr=args.lr, hidden_dim=args.hidden_dim, n_layers=args.n_layers,
        dropout=args.dropout, smoothing=args.smoothing,
        batch_size=args.batch_size)
    run_rows = [{key: value for key, value in row.items() if key != "model"}
                for row in runs]

    uncalibrated = evaluate_grc_runs(runs, results)
    without_osm = evaluate_grc_runs(
        runs, results, forward_options={"without_relations": True})
    full = evaluate_probability_pool(
        uncalibrated, without_osm, results, args.osm_correction_weight)
    edge_shuffle = evaluate_grc_runs(
        runs, results, forward_options={"shuffle_relations_seed": 2027})
    without_dhi = evaluate_grc_runs(
        runs, results, forward_options={"without_dhi": True})
    dhi_only = _dhi_summary(results)
    dhi_without_quota = summarize_dhi_without_quota(results)
    variants = {
        "full": full,
        "without_osm": without_osm,
        "edge_shuffle": edge_shuffle,
        "without_dhi": without_dhi,
        "dhi_only": dhi_only,
        "dhi_without_quota": dhi_without_quota,
        "uncalibrated_full": uncalibrated,
    }
    baseline_summaries = {name: {
        key: value for key, value in result.items()
        if key in ("n_games", "terminal_metrics", "role_metrics",
                   "probabilistic_metrics", "per_game", "efficiency",
                   "attempted_games", "successful_games", "success_rate")
    } for name, result in baselines.items()}

    source_efficiency = _source_efficiency(baseline_payload)
    osm_efficiency = dict(source_efficiency.get("osm", {}))
    dhi_efficiency = dict(source_efficiency.get("dhi", {}))
    payload = {
        "result_schema_version": 1,
        "purpose": "cross_game_oof_evaluation",
        "dataset": manifest["dataset"],
        "evaluation_status": "completed",
        "source_provenance": provenance,
        "protocol": {
            "evaluation": "fixed_five_fold_oof",
            "hyperparameter_source": "werewolf_development_only",
            "no_cross_game_tuning": True,
            "folds": manifest["folds"],
            "n_games": len(game_ids),
            "small_sample_warning": (
                "External validation dataset is small; report confidence "
                "intervals and do not treat a non-significant comparison as "
                "equivalence."),
        },
        "config": {
            "seeds": list(args.seeds),
            "mechanical_epochs": args.mechanical_epochs,
            "osm_epochs": args.osm_epochs,
            "osm_correction_weight": args.osm_correction_weight,
            "lr": args.lr, "hidden_dim": args.hidden_dim,
            "n_layers": args.n_layers, "dropout": args.dropout,
            "smoothing": args.smoothing, "batch_size": args.batch_size,
            "training": "fixed_mechanics_then_frozen_osm_residual",
            "seed_aggregation": "mean_probabilities_then_quota_decode",
        },
        "inputs": {
            "dataset_manifest": {"path": os.path.abspath(args.manifest),
                                 "source_commit": manifest["source_commit"]},
            "configuration": {"path": os.path.abspath(args.config)},
            "baseline_result": {"path": os.path.abspath(args.baseline_result)},
            "raw_snapshot_cache": os.path.abspath(args.raw_snapshot_cache),
            "osm_dir": os.path.abspath(args.osm_dir),
            "data_dir": os.path.abspath(args.data_dir),
        },
        "cabal": full,
        "baselines": baseline_summaries,
        "ablations": {name: variants[name] for name in (
            "without_osm", "edge_shuffle", "without_dhi", "dhi_only",
            "dhi_without_quota")},
        "diagnostics": {"uncalibrated_full": uncalibrated},
        "baseline_comparisons": _paired(full, baseline_summaries),
        "ablation_comparisons": _paired(full, {
            name: variants[name] for name in (
                "without_osm", "edge_shuffle", "without_dhi", "dhi_only",
                "dhi_without_quota")}),
        "efficiency": {
            "osm": osm_efficiency,
            "dhi": dhi_efficiency,
            "baselines": source_efficiency.get("baselines", {}),
            "runtime": source_efficiency.get("runtime"),
        },
        "training_runs": run_rows,
        "elapsed_seconds_offline_evaluation": time.perf_counter() - started,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temporary, output)
    print(json.dumps({
        "dataset": payload["dataset"],
        "n_games": len(game_ids),
        "cabal": full["terminal_metrics"],
        "without_osm": without_osm["terminal_metrics"],
        "api_cost_cny": (osm_efficiency.get("estimated_cost_cny", 0.0)
                         + dhi_efficiency.get("estimated_cost_cny", 0.0)),
    }, ensure_ascii=False, indent=2))
    print(f"saved {output}")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--osm-dir", required=True)
    parser.add_argument("--raw-snapshot-cache", required=True)
    parser.add_argument(
        "--baseline-result", required=True,
        help="runner output or prior cross result containing baseline rows")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--config", required=True,
                        help="method JSON supplying grc.{mechanical_"
                             "epochs, osm_epochs, osm_correction_weight}")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=.1)
    parser.add_argument("--smoothing", type=float, default=.05)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    recipe = grc_recipe_from_config(args.config)
    args.mechanical_epochs = recipe["mechanical_epochs"]
    args.osm_epochs = recipe["osm_epochs"]
    args.osm_correction_weight = recipe["osm_correction_weight"]
    if (not args.seeds or len(args.seeds) != len(set(args.seeds))
            or min(args.hidden_dim, args.n_layers, args.batch_size) < 1):
        parser.error("invalid GRC configuration")
    run(args)


if __name__ == "__main__":
    main()
