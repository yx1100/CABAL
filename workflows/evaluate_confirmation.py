#!/usr/bin/env python3
"""API-free evaluation of a configured OSM residual method on confirmation."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.relational_correction_protocol import (
    _dhi_summary, _evaluate_fixed_predictions, _paired_comparisons,
    _snapshot_games,
    load_manifest, merge_snapshot_caches,
    validated_raw_first_osm_results,
)
from experiments.cabal_pipeline import (evaluate_probability_pool,
                                summarize_dhi_without_quota)
from legal_world_decoding import holm_correction
from relational_correction import load_grc_checkpoint, predict_grc_ensemble


def _read(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _validated_baselines(payload, expected_game_ids):
    baselines = payload.get("baseline_results")
    if not isinstance(baselines, dict) or not baselines:
        raise ValueError("baseline result contains no baseline_results")
    expected = set(expected_game_ids)
    for name, result in baselines.items():
        rows = result.get("per_game", [])
        observed = [row.get("game_id") for row in rows]
        if (len(observed) != len(expected)
                or len(set(observed)) != len(observed)
                or set(observed) != expected):
            raise ValueError(
                f"baseline {name} does not cover the confirmation set exactly")
        failed = [row for row in rows
                  if row.get("status", "success") != "success"]
        if failed:
            raise ValueError(
                f"baseline {name} contains {len(failed)} failed games")
    return baselines


def _with_holm(comparisons):
    """Attach one Holm family per metric across one comparison family.

    Applied separately to the ablation family and the baseline family: they
    are different estimands and must not share a multiplicity correction.
    """
    for metric in ("ria", "macro_f1", "wolf_f1"):
        names = sorted(comparisons)
        corrected = holm_correction([
            comparisons[name][metric]["permutation"]["p_value"]
            for name in names
        ])
        for name, correction in zip(names, corrected):
            comparisons[name][metric]["holm"] = correction
    return comparisons


def run(args):
    configuration = _read(args.config)
    test_manifest, test_ids, _ = load_manifest(
        args.test_manifest, require_test_purpose=True)
    models, checkpoint_rows = [], []
    config = configuration["grc"]
    for seed in config["seeds"]:
        path = Path(args.checkpoint_dir) / f"refit_seed_{seed}.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload.get("seed") != seed
                or payload.get("mechanical_epochs")
                != config["mechanical_epochs"]
                or payload.get("osm_epochs") != config["osm_epochs"]
                or payload.get("training")
                != "fixed_mechanics_then_frozen_osm_residual"):
            raise ValueError(f"checkpoint does not match configuration: {path}")
        model, _ = load_grc_checkpoint(path)
        models.append(model)
        checkpoint_rows.append({"seed": seed, "path": str(path.resolve())})

    snapshots, sources = merge_snapshot_caches(
        [args.raw_snapshot_cache], test_ids)
    results = validated_raw_first_osm_results(
        test_ids, snapshots, sources, args.data_dir, args.osm_dir)
    test_games = _snapshot_games(results, unlabelled=True)
    if any(snapshot.labels is not None for rows in test_games.values()
           for snapshot in rows):
        raise RuntimeError("test labels crossed the model boundary")

    full_predictions = predict_grc_ensemble(models, test_games)
    backbone_predictions = predict_grc_ensemble(
        models, test_games, forward_options={"without_relations": True})
    uncalibrated = _evaluate_fixed_predictions(full_predictions, results)
    without_osm = _evaluate_fixed_predictions(backbone_predictions, results)
    full = evaluate_probability_pool(
        uncalibrated, without_osm, results,
        config["osm_correction_weight"])
    variants = {
        "full": full,
        "without_osm": without_osm,
        "uncalibrated_full": uncalibrated,
        "dhi_only": _dhi_summary(results),
        "dhi_without_quota": summarize_dhi_without_quota(results),
    }
    for name, options in {
            "edge_shuffle": {"shuffle_relations_seed": 2027},
            "without_dhi": {"without_dhi": True},
    }.items():
        predictions = predict_grc_ensemble(
            models, test_games, forward_options=options)
        variants[name] = _evaluate_fixed_predictions(predictions, results)

    output = {
        "schema_version": 1,
        "purpose": "confirmation_result",
        "api_calls": 0,
        "configuration": {"path": str(Path(args.config).resolve())},
        "confirmation_manifest": {"path": str(Path(args.test_manifest).resolve()),
                                  "n_games": len(test_ids)},
        "test_labels_cross_model_boundary": False,
        "checkpoints": checkpoint_rows,
        "variants": variants,
        # The ablation family gets its own Holm correction, matching the
        # baseline family below and the cross-game evaluator.  Leaving it
        # uncorrected made the werewolf and Avalon/Mafia ablation tables
        # report p-values on different footings.
        "paired_comparisons": _with_holm(_paired_comparisons(
            full, {name: value for name, value in variants.items()
                   if name != "full"})),
    }
    if args.baseline_result:
        baseline_payload = _read(args.baseline_result)
        baselines = _validated_baselines(baseline_payload, test_ids)
        output["baseline_result"] = {
            "path": str(Path(args.baseline_result).resolve()),
        }
        output["baselines"] = {
            name: {
                "n_games": result["n_games"],
                "terminal_metrics": result["terminal_metrics"],
                "probabilistic_metrics": result["probabilistic_metrics"],
            }
            for name, result in baselines.items()
        }
        output["baseline_paired_comparisons"] = _with_holm(
            _paired_comparisons(full, baselines))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temporary, destination)
    print(json.dumps({
        "full": full["terminal_metrics"],
        "without_osm": without_osm["terminal_metrics"],
        "paired": output["paired_comparisons"]["without_osm"],
        "baselines": output.get("baselines"),
        "baseline_paired": output.get("baseline_paired_comparisons"),
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--raw-snapshot-cache", required=True)
    parser.add_argument("--osm-dir", required=True)
    parser.add_argument("--data-dir", default=str(ROOT / "data/werewolf_records"))
    parser.add_argument(
        "--baseline-result",
        help="optional same-test runner output containing baseline_results")
    parser.add_argument("--output", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
