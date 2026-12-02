#!/usr/bin/env python3
"""Combine independently trained development seeds and calibrate OSM weight.

This is API-free.  It averages per-game role probabilities across seeds,
selects a bounded OSM correction weight on development OOF predictions, and
records paired evidence against the exact same models with OSM disabled.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from belief_induction.language_audit import JOINT_PROPOSAL_WEIGHT, MAX_TOKENS
from legal_world_decoding import paired_bootstrap_ci, paired_permutation_test
from experiments.relational_correction_protocol import (
    load_manifest, merge_snapshot_caches,
    validated_raw_first_osm_results,
)
from experiments.cabal_pipeline import evaluate_probability_pool
from relational_correction import select_staged_fixed_epochs
from relational_grounding.semantic_extractor import (
    MODEL as OSM_MODEL, PARSER_PROMPT_VERSION)
from workflows.select_correction import OSM_CORRECTION_WEIGHTS

# Recorded in the configuration so a later run can distinguish fixed values
# from development-selected values.
DESIGN_FIXED = ("hidden_dim", "n_layers", "dropout", "smoothing",
                "batch_size", "learning_rate")


def _read(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _grc_config(payloads, seeds, weight, epochs):
    """Assemble the configuration from the development runs that actually ran."""
    configs = [payload.get("config", {}) for payload in payloads]
    values_by_key = {}
    for key in ("hidden_dim", "n_layers", "dropout", "smoothing",
                "batch_size", "lr"):
        values = {config.get(key) for config in configs}
        if len(values) != 1 or None in values:
            raise ValueError(
                f"development seeds disagree on {key}")
        # The refit command reads learning_rate while development records lr.
        values_by_key["learning_rate" if key == "lr" else key] = values.pop()
    return {
        **values_by_key,
        "seeds": sorted(seeds),
        "mechanical_epochs": epochs["mechanical_epochs"],
        "osm_epochs": epochs["osm_epochs"],
        "osm_correction_weight": weight,
        "training": "fixed_mechanics_then_frozen_osm_residual",
        "decoding": "public_quota_constrained_map",
    }


def _write_config(path, *, result_path, manifest_path, n_games, grc_config,
                  epoch_diagnostics):
    """Write a development configuration record without source bindings."""
    payload = {
        "schema_version": 1,
        "purpose": "development_method_config",
        "model_name": "CABAL",
        "development": {
            "manifest": os.path.abspath(manifest_path),
            "n_games": n_games,
            "result": os.path.abspath(result_path),
        },
        "grc": grc_config,
        "selection": {
            "searched_on_development": [
                "mechanical_epochs", "osm_epochs", "osm_correction_weight"],
            "never_searched": list(DESIGN_FIXED),
            "epoch_rule": epoch_diagnostics,
            "osm_correction_weight_grid": list(OSM_CORRECTION_WEIGHTS),
            "osm_correction_objective": "development_oof_ria",
        },
        "osm": {"prompt_version": PARSER_PROMPT_VERSION, "model": OSM_MODEL},
        "dhi": {"model": OSM_MODEL, "max_tokens": MAX_TOKENS,
                "joint_proposal_weight": JOINT_PROPOSAL_WEIGHT,
                "timeline_budget_chars": 24000,
                "samples": 4, "temperature": 1.0,
                "pooling": "mean_beliefs_with_disagreement_ess_gate",
                "budget_matched_baseline": "cot-sc",
                "note": "design-fixed constants; not ablated. samples/"
                        "temperature selected on the development pilot"},
        "configuration_scope": (
            "Development-derived configuration. It can be edited while "
            "experiments are in progress."),
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temporary, destination)
    return payload


def _averaged_variant(payloads, variant):
    maps = [{row["game_id"]: row
             for row in payload["variants"][variant]["per_game"]}
            for payload in payloads]
    if not maps or any(set(rows) != set(maps[0]) for rows in maps[1:]):
        raise ValueError(f"{variant} seed artifacts cover different games")
    output = []
    for game_id in sorted(maps[0]):
        matrices = [rows[game_id]["role_probabilities"] for rows in maps]
        shape = (len(matrices[0]), len(matrices[0][0]))
        if (not shape[0] or not shape[1]
                or any(len(matrix) != shape[0]
                       or any(len(row) != shape[1] for row in matrix)
                       for matrix in matrices)):
            raise ValueError(f"invalid probability shape for {game_id}")
        probabilities = [[
            sum(matrix[player][role] for matrix in matrices) / len(matrices)
            for role in range(shape[1])]
            for player in range(shape[0])]
        output.append({"game_id": game_id,
                       "role_probabilities": probabilities})
    return {"per_game": output}


def _paired(left, right):
    left_rows = {row["game_id"]: row["terminal_metrics"]
                 for row in left["per_game"]}
    right_rows = {row["game_id"]: row["terminal_metrics"]
                  for row in right["per_game"]}
    if set(left_rows) != set(right_rows):
        raise ValueError("paired summaries cover different games")
    output = {}
    game_ids = sorted(left_rows)
    for metric in ("ria", "macro_f1", "wolf_f1"):
        a = [left_rows[game_id][metric] for game_id in game_ids]
        b = [right_rows[game_id][metric] for game_id in game_ids]
        output[metric] = {
            "full_minus_without_osm": sum(x - y for x, y in zip(a, b))
            / len(a),
            "bootstrap": paired_bootstrap_ci(a, b),
            "permutation": paired_permutation_test(a, b),
        }
    return output


def run(args):
    paths = [Path(path) for path in args.input]
    if len(paths) < 2 or len(set(map(str, paths))) != len(paths):
        raise ValueError("at least two unique seed artifacts are required")
    payloads = [_read(path) for path in paths]
    _, game_ids, manifest_hash = load_manifest(args.manifest)
    expected = set(game_ids)
    seeds = []
    for path, payload in zip(paths, payloads):
        if payload.get("purpose") != "development_only_osm_residual_screen":
            raise ValueError(f"not an OSM development artifact: {path}")
        configured = payload.get("config", {}).get("seeds")
        if not isinstance(configured, list) or len(configured) != 1:
            raise ValueError(f"each input must contain exactly one seed: {path}")
        seeds.extend(configured)
        observed = {row["game_id"]
                    for row in payload["variants"]["full"]["per_game"]}
        if observed != expected:
            raise ValueError(f"game coverage mismatch: {path}")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seed artifacts must use unique seeds")

    snapshots, sources = merge_snapshot_caches(
        [args.raw_snapshot_cache], game_ids)
    rows = validated_raw_first_osm_results(
        game_ids, snapshots, sources, args.data_dir, args.osm_dir)
    corrected = _averaged_variant(payloads, "full")
    backbone = _averaged_variant(payloads, "without_osm")
    candidates = []
    for weight in OSM_CORRECTION_WEIGHTS:
        summary = evaluate_probability_pool(
            corrected, backbone, rows, weight)
        candidates.append({
            "weight": weight,
            "ria": summary["terminal_metrics"]["ria"],
            "macro_f1": summary["terminal_metrics"]["macro_f1"],
            "summary": summary,
        })
    # Ordered weights make a tie choose the smallest effective correction.
    selected = max(candidates, key=lambda row: row["ria"])
    without_osm = candidates[0]["summary"]
    uncalibrated = candidates[-1]["summary"]
    full = selected["summary"]
    result = {
        "result_schema_version": 1,
        "purpose": "development_only_multiseed_osm_model_selection",
        "api_calls": 0,
        "manifest": {"path": os.path.abspath(args.manifest),
                     "sha256": manifest_hash, "n_games": len(game_ids)},
        "seeds": sorted(seeds),
        "aggregation": "mean_seed_probabilities_then_logarithmic_osm_pool",
        "selected_osm_correction_weight": selected["weight"],
        "selection_objective": "development_oof_ria",
        "selection_warning": (
            "Development-only model selection; significance must be "
            "confirmed on a separate confirmation set."),
        "osm_correction_selection": [{
            "weight": row["weight"], "ria": row["ria"],
            "macro_f1": row["macro_f1"],
        } for row in candidates],
        "variants": {"full": full,
                     "uncalibrated_full": uncalibrated,
                     "without_osm": without_osm},
        "paired_comparisons": _paired(full, without_osm),
        "uncalibrated_paired_comparisons": _paired(
            uncalibrated, without_osm),
        "source_artifacts": [{"path": str(path.resolve())} for path in paths],
        "inputs": {"raw_snapshot_cache": os.path.abspath(
                       args.raw_snapshot_cache),
                   "osm_dir": os.path.abspath(args.osm_dir),
                   "data_dir": os.path.abspath(args.data_dir)},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temporary, output)
    print(json.dumps({
        "selected_osm_correction_weight": selected["weight"],
        "full": full["terminal_metrics"],
        "without_osm": without_osm["terminal_metrics"],
        "paired": result["paired_comparisons"],
    }, ensure_ascii=False, indent=2))
    print(f"saved {output}")

    if args.config_output:
        # Epochs are recomputed here from the real per-fold diagnostics.  The
        # split pipeline previously inherited them from a hand-authored file,
        # so the recorded recipe could drift from what development selected.
        development_runs = [run for payload in payloads
                            for run in payload["variants"]["full"]["runs"]]
        epochs, epoch_diagnostics = select_staged_fixed_epochs(
            development_runs)
        config = _write_config(
            args.config_output, result_path=output,
            manifest_path=args.manifest,
            n_games=len(game_ids),
            grc_config=_grc_config(
                payloads, seeds, selected["weight"], epochs),
            epoch_diagnostics=epoch_diagnostics)
        print(json.dumps({"config": config["grc"],
                          "epoch_rule": epoch_diagnostics},
                         ensure_ascii=False, indent=2))
        print(f"configuration saved {args.config_output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--raw-snapshot-cache", required=True)
    parser.add_argument("--osm-dir", required=True)
    parser.add_argument("--data-dir", default=str(ROOT / "data/werewolf_records"))
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--config-output",
        help="also write the development-derived method configuration")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
