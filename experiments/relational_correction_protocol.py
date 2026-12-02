#!/usr/bin/env python3
"""Development/CV/refit/confirmation GRC experiment over cached DHI outputs.

This stage is deliberately API-free.  OSM/DHI snapshot preparation and LLM
baselines are run once beforehand; cross-validation, ablations, final refit and
fixed-test inference reuse immutable terminal snapshots.
"""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from legal_world_decoding import (aggregate_probability_evaluations,
                        aggregate_terminal_evaluations,
                        evaluate_probabilities, evaluate_terminal,
                        paired_bootstrap_ci, paired_permutation_test)
from experiments.cabal_pipeline import (load_game_data, result_from_cached_snapshot,
                                result_from_cached_raw_snapshot,
                                evaluate_probability_pool,
                                summarize_dhi_without_quota,
                                train_and_eval_grc)
from relational_correction import (load_snapshot_cache, predict_grc_ensemble,
                 build_snapshot,
                 refit_staged_grc_ensemble,
                 select_staged_fixed_epochs)
from relational_correction.correction_inputs import ROLES, semantic_column_indices
from relational_grounding import normalize_ledger, replay_graph
from public_record import game_data as common
from support.provenance import compact_provenance, source_provenance


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def grc_recipe_from_config(path):
    """Read the staged training recipe from an explicit configuration file."""
    with open(path, encoding="utf-8") as stream:
        grc = (json.load(stream).get("grc") or {})
    weight = grc.get("osm_correction_weight")
    if (isinstance(weight, bool) or not isinstance(weight, (int, float))
            or not 0 <= weight <= 1):
        raise ValueError(
            f"{path} lacks a valid grc.osm_correction_weight in [0, 1]")
    epochs = {}
    for key in ("mechanical_epochs", "osm_epochs"):
        value = grc.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{path} lacks a positive integer grc.{key}")
        epochs[key] = value
    return {"osm_correction_weight": float(weight), **epochs}


def load_manifest(path, *, expected_count=None, require_test_purpose=False):
    with open(path, encoding="utf-8") as stream:
        value = json.load(stream)
    rows = value.get("games")
    folds = value.get("folds")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} must contain a non-empty games list")
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"{path} must contain exactly {expected_count} games")
    ids = [row.get("game_id") for row in rows]
    if any(not isinstance(game_id, str) for game_id in ids):
        raise ValueError(f"{path} contains an invalid game_id")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} contains duplicate games")
    if not isinstance(folds, list) or sorted(
            game_id for fold in folds for game_id in fold) != sorted(ids):
        raise ValueError(f"{path} folds must cover every game exactly once")
    if (require_test_purpose
            and "test" not in str(value.get("purpose", ""))):
        raise ValueError("confirmation manifest purpose must say test")
    return value, ids, _sha256(path)


def merge_snapshot_caches(cache_dirs, required_ids):
    required_ids = set(required_ids)
    snapshots, sources = {}, {}
    for cache_dir in cache_dirs:
        for game_id, values in load_snapshot_cache(cache_dir).items():
            if game_id not in required_ids:
                continue
            if game_id in snapshots:
                raise ValueError(
                    f"duplicate snapshot {game_id} in {sources[game_id]} "
                    f"and {cache_dir}")
            if len(values) != 1:
                raise ValueError(
                    f"formal terminal protocol requires one snapshot: {game_id}")
            snapshots[game_id] = values[0]
            sources[game_id] = cache_dir
    missing = sorted(required_ids - set(snapshots))
    if missing:
        raise ValueError(f"snapshot caches are missing {len(missing)} games: "
                         f"{missing[:10]}")
    return snapshots, sources


def validated_cached_results(game_ids, snapshots, sources, data_dir, osm_dir):
    """Validate cache labels/O_t/G_t, keeping truth outside fixed inference."""
    results = []
    for game_id in game_ids:
        game, observations, graph = load_game_data(
            game_id, data_dir, osm_dir)
        if game is None or observations is None or graph is None:
            raise ValueError(f"missing validated OSM data: {game_id}")
        results.append(result_from_cached_snapshot(
            game, observations, graph, snapshots[game_id], sources[game_id]))
    return results


def validated_cached_raw_results(game_ids, snapshots, sources, data_dir):
    results = []
    for game_id in game_ids:
        game_path = Path(data_dir) / f"{game_id}.json"
        if not game_path.exists():
            raise ValueError(f"missing raw public game: {game_id}")
        with open(game_path, encoding="utf-8") as stream:
            game = json.load(stream)
        results.append(result_from_cached_raw_snapshot(
            game, snapshots[game_id], sources[game_id]))
    return results


def _rebuild_snapshot(game, graph, beliefs_snapshot, *, semantic_relations,
                      sequence_index):
    """Combine a fixed raw-DHI prior with a freshly projected public graph."""
    context = common.public_game_context(game)
    return build_snapshot(
        graph, context.player_ids, beliefs_snapshot.dhi_beliefs,
        context.role_count_map, ess=beliefs_snapshot.ess,
        pool_size=beliefs_snapshot.pool_size,
        sequence_index=sequence_index, labels=beliefs_snapshot.labels,
        round_number=graph.current_round,
        semantic_relations=semantic_relations,
        role_names=context.role_names,
        relation_names=context.spec.relations,
        role_count_options=context.role_count_option_maps)


def _combine_raw_and_osm_snapshots(raw_snapshot, osm_snapshot):
    """Add only OSM semantic features to an unchanged mechanical snapshot."""
    if (raw_snapshot.game_id != osm_snapshot.game_id
            or raw_snapshot.player_ids != osm_snapshot.player_ids
            or raw_snapshot.role_names != osm_snapshot.role_names
            or raw_snapshot.relation_names != osm_snapshot.relation_names
            or raw_snapshot.role_counts != osm_snapshot.role_counts
            or raw_snapshot.role_count_options != osm_snapshot.role_count_options):
        raise ValueError("raw and OSM snapshots have incompatible schemas")
    semantic_columns = semantic_column_indices(len(raw_snapshot.role_names))
    node_features = raw_snapshot.node_features.clone()
    node_features[:, semantic_columns] = (
        osm_snapshot.node_features[:, semantic_columns])

    relations = raw_snapshot.relation_names
    vote_id = relations.index("vote")
    raw_base = raw_snapshot.edge_type.remainder(len(relations))
    osm_base = osm_snapshot.edge_type.remainder(len(relations))
    raw_keep = raw_base == vote_id
    osm_keep = osm_base != vote_id
    edge_index = torch.cat([
        raw_snapshot.edge_index[:, raw_keep],
        osm_snapshot.edge_index[:, osm_keep],
    ], dim=1)
    edge_type = torch.cat([
        raw_snapshot.edge_type[raw_keep],
        osm_snapshot.edge_type[osm_keep],
    ])
    edge_attr = torch.cat([
        raw_snapshot.edge_attr[raw_keep],
        osm_snapshot.edge_attr[osm_keep],
    ], dim=0)
    if raw_snapshot.confirmed_roles != osm_snapshot.confirmed_roles:
        raise ValueError("raw and OSM public role facts disagree")
    return replace(
        raw_snapshot, node_features=node_features, edge_index=edge_index,
        edge_type=edge_type, edge_attr=edge_attr)


def validated_raw_first_osm_results(game_ids, raw_snapshots, raw_sources,
                                    data_dir, osm_dir):
    """Build the formal Raw-DHI + normalized OSM graph intervention."""
    results = []
    for game_id in game_ids:
        game, observations, _ = load_game_data(game_id, data_dir, osm_dir)
        if game is None or observations is None:
            raise ValueError(f"missing validated OSM data: {game_id}")
        normalized = normalize_ledger(
            observations, game_id=game_id,
            valid_player_ids=common.public_game_context(game).player_ids)
        graph = replay_graph(normalized, game)
        mechanical_graph = common.mechanical_public_graph(game)
        raw_snapshot = raw_snapshots[game_id]
        osm_snapshot = _rebuild_snapshot(
            game, graph, raw_snapshot, semantic_relations=True,
            sequence_index=max((row.sequence_index for row in normalized),
                               default=0))
        mechanical_snapshot = _rebuild_snapshot(
            game, mechanical_graph, raw_snapshot, semantic_relations=False,
            sequence_index=max(0, mechanical_graph.observation_count - 1))
        snapshot = _combine_raw_and_osm_snapshots(
            mechanical_snapshot, osm_snapshot)
        result = result_from_cached_raw_snapshot(
            game, snapshot, f"raw-first:{raw_sources[game_id]}")
        result["dhi_inference"] = "terminal_raw_dhi_plus_osm_residual"
        result["dhi_diagnostics"]["evidence_mode"] = "raw_dhi_plus_osm_graph"
        results.append(result)
    return results


def validated_rebuilt_raw_results(game_ids, raw_snapshots, raw_sources,
                                  data_dir):
    """Rebuild mechanical snapshots under the current GRC edge schema."""
    results = []
    for game_id in game_ids:
        game_path = Path(data_dir) / f"{game_id}.json"
        if not game_path.exists():
            raise ValueError(f"missing raw public game: {game_id}")
        with open(game_path, encoding="utf-8") as stream:
            game = json.load(stream)
        graph = common.mechanical_public_graph(game)
        raw_snapshot = raw_snapshots[game_id]
        snapshot = _rebuild_snapshot(
            game, graph, raw_snapshot, semantic_relations=False,
            sequence_index=max(0, graph.observation_count - 1))
        results.append(result_from_cached_raw_snapshot(
            game, snapshot, raw_sources[game_id]))
    return results


def _snapshot_games(results, *, unlabelled=False):
    games = {}
    for result in results:
        snapshot = result["final_grc_snapshot"]
        if unlabelled:
            snapshot = replace(snapshot, labels=None)
        games[result["game_id"]] = [snapshot]
    return games


def _evaluate_fixed_predictions(predictions, results):
    by_id = {row["game_id"]: row for row in results}
    terminal, probabilities, details = [], [], []
    for game_id in sorted(predictions):
        row = predictions[game_id][-1]
        source = by_id[game_id]
        snapshot = source["final_grc_snapshot"]
        role_counts = dict(zip(ROLES, snapshot.role_counts))
        terminal_row = evaluate_terminal(
            row["prediction"], source["ground_truth"], role_counts)
        probability_row = evaluate_probabilities(
            row["role_probabilities"], source["ground_truth"],
            source["player_ids"])
        terminal.append(terminal_row)
        probabilities.append(probability_row)
        details.append({
            "game_id": game_id,
            "prediction": row["prediction"],
            "role_probabilities": row["role_probabilities"].tolist(),
            "terminal_metrics": terminal_row["terminal_metrics"],
            "role_metrics": terminal_row["role_metrics"],
            "probabilistic_metrics": probability_row,
            "n_models": row["n_models"],
            "aggregation": row["aggregation"],
        })
    summary = aggregate_terminal_evaluations(terminal)
    summary["probabilistic_metrics"] = aggregate_probability_evaluations(
        probabilities)
    summary["per_game"] = details
    return summary


def _dhi_summary(results):
    terminal = [{"terminal_metrics": row["terminal_metrics"],
                 "role_metrics": row["role_metrics"]}
                for row in results]
    summary = aggregate_terminal_evaluations(terminal)
    summary["probabilistic_metrics"] = aggregate_probability_evaluations(
        [row["probabilistic_metrics"] for row in results])
    summary["per_game"] = [{
        "game_id": row["game_id"],
        "prediction": row["prediction"],
        "terminal_metrics": row["terminal_metrics"],
        "probabilistic_metrics": row["probabilistic_metrics"],
    } for row in results]
    return summary


def _paired_comparisons(reference, alternatives):
    reference_by_id = {row["game_id"]: row["terminal_metrics"]
                       for row in reference["per_game"]}
    output = {}
    for name, summary in alternatives.items():
        rows = {row["game_id"]: row["terminal_metrics"]
                for row in summary["per_game"]}
        if set(rows) != set(reference_by_id):
            raise ValueError(f"comparison coverage mismatch: {name}")
        output[name] = {}
        for metric in ("ria", "macro_f1", "wolf_f1"):
            ref = [reference_by_id[game_id][metric]
                   for game_id in sorted(rows)]
            alt = [rows[game_id][metric] for game_id in sorted(rows)]
            output[name][metric] = {
                "bootstrap": paired_bootstrap_ci(ref, alt),
                "permutation": paired_permutation_test(ref, alt),
            }
    return output


def run_formal_protocol(*, development_manifest, test_manifest,
                        cache_dirs, data_dir, osm_dir, output,
                        raw_cache_dirs=(),
                        osm_correction_weight,
                        epochs=100, seeds=(42, 43, 44), lr=1e-3,
                        hidden_dim=32, n_layers=2, dropout=.1,
                        smoothing=.05, selection_metric="ria",
                        batch_size=16,
                        selected_mechanical_epochs=None,
                        selected_osm_epochs=None):
    if not raw_cache_dirs and not cache_dirs:
        raise ValueError("at least one snapshot cache is required")
    if (isinstance(osm_correction_weight, bool)
            or not isinstance(osm_correction_weight, (int, float))
            or not 0 <= osm_correction_weight <= 1):
        raise ValueError("osm_correction_weight must be in [0, 1]")
    if ((selected_mechanical_epochs is None)
            != (selected_osm_epochs is None)):
        raise ValueError("both staged epoch overrides must be provided")
    if (selected_mechanical_epochs is not None
            and (selected_mechanical_epochs < 1 or selected_osm_epochs < 1)):
        raise ValueError("selected staged epochs must be positive")
    dev_manifest, dev_ids, dev_hash = load_manifest(
        development_manifest)
    test_value, test_ids, test_hash = load_manifest(
        test_manifest, require_test_purpose=True)
    if set(dev_ids) & set(test_ids):
        raise ValueError("development and fixed-test game IDs overlap")
    dev_sources = {row.get("source_file") for row in dev_manifest["games"]
                   if row.get("source_file")}
    test_sources = {row.get("source_file") for row in test_value["games"]
                    if row.get("source_file")}
    if dev_sources & test_sources:
        raise ValueError("development and fixed-test source files overlap")
    all_ids = dev_ids + test_ids
    folds = dev_manifest["folds"]
    checkpoint_root = os.path.join(os.path.dirname(output), "checkpoints")

    raw_dev_results = raw_test_results = None
    if raw_cache_dirs:
        raw_snapshots, raw_sources = merge_snapshot_caches(
            raw_cache_dirs, all_ids)
        raw_dev_results = validated_rebuilt_raw_results(
            dev_ids, raw_snapshots, raw_sources, data_dir)
        raw_test_results = validated_rebuilt_raw_results(
            test_ids, raw_snapshots, raw_sources, data_dir)
        primary_dev_results = validated_raw_first_osm_results(
            dev_ids, raw_snapshots, raw_sources, data_dir, osm_dir)
        primary_test_results = validated_raw_first_osm_results(
            test_ids, raw_snapshots, raw_sources, data_dir, osm_dir)
    else:
        snapshots, sources = merge_snapshot_caches(cache_dirs, all_ids)
        primary_dev_results = validated_cached_results(
            dev_ids, snapshots, sources, data_dir, osm_dir)
        primary_test_results = validated_cached_results(
            test_ids, snapshots, sources, data_dir, osm_dir)

    development, fixed_test, refit = {}, {}, {}
    if selected_mechanical_epochs is None:
        full_cv = train_and_eval_grc(
            primary_dev_results, folds=len(folds), seeds=seeds, epochs=epochs,
            lr=lr, hidden_dim=hidden_dim, n_layers=n_layers,
            dropout=dropout, smoothing=smoothing,
            checkpoint_dir=os.path.join(checkpoint_root, "full", "cv"),
            forward_options={}, fold_game_ids=folds,
            selection_metric=selection_metric, batch_size=batch_size,
            staged_osm=True)
        selected_epochs, epoch_diagnostics = select_staged_fixed_epochs(
            full_cv["runs"])
        development["uncalibrated_full"] = full_cv
    else:
        selected_epochs = {
            "mechanical_epochs": int(selected_mechanical_epochs),
            "osm_epochs": int(selected_osm_epochs),
        }
        epoch_diagnostics = {
            **selected_epochs,
            "strategy": "configured_development_epoch_override",
        }
        development["uncalibrated_full"] = {
            "cross_validation_not_repeated": True,
            "epoch_selection": epoch_diagnostics,
        }
    development["full"] = {
        "model_selection": "development_oof_logarithmic_osm_pool",
        "osm_correction_weight": osm_correction_weight,
        "epoch_selection": epoch_diagnostics,
    }

    dev_games = _snapshot_games(primary_dev_results)
    test_games = _snapshot_games(primary_test_results, unlabelled=True)
    ensemble = refit_staged_grc_ensemble(
        dev_games, **selected_epochs, seeds=seeds,
        checkpoint_dir=os.path.join(checkpoint_root, "full", "refit"),
        lr=lr, hidden_dim=hidden_dim, n_layers=n_layers,
        dropout=dropout, smoothing=smoothing, batch_size=batch_size)
    uncalibrated_predictions = predict_grc_ensemble(
        ensemble, test_games)
    backbone_predictions = predict_grc_ensemble(
        ensemble, test_games, forward_options={"without_relations": True})
    uncalibrated = _evaluate_fixed_predictions(
        uncalibrated_predictions, primary_test_results)
    without_osm = _evaluate_fixed_predictions(
        backbone_predictions, primary_test_results)
    fixed_test["uncalibrated_full"] = uncalibrated
    fixed_test["without_osm"] = without_osm
    fixed_test["full"] = evaluate_probability_pool(
        uncalibrated, without_osm, primary_test_results,
        osm_correction_weight)
    # Essential structural controls reuse the identical trained ensemble.
    for name, options in {
            "edge_shuffle": {"shuffle_relations_seed": 2027},
            "without_dhi": {"without_dhi": True},
    }.items():
        predictions = predict_grc_ensemble(
            ensemble, test_games, forward_options=options)
        fixed_test[name] = _evaluate_fixed_predictions(
            predictions, primary_test_results)
    refit["full"] = {
        "epoch_selection": epoch_diagnostics,
        "osm_correction_weight": osm_correction_weight,
        "runs": [{key: value for key, value in row.items()
                  if key != "model"} for row in ensemble],
    }

    dhi_dev_results = raw_dev_results or primary_dev_results
    dhi_test_results = raw_test_results or primary_test_results
    development["dhi_only"] = _dhi_summary(dhi_dev_results)
    fixed_test["dhi_only"] = _dhi_summary(dhi_test_results)
    development["dhi_without_quota"] = summarize_dhi_without_quota(
        dhi_dev_results)
    fixed_test["dhi_without_quota"] = summarize_dhi_without_quota(
        dhi_test_results)
    comparisons = _paired_comparisons(
        fixed_test["full"],
        {name: value for name, value in fixed_test.items()
         if name != "full"})
    payload = {
        "result_schema_version": 1,
        "source_provenance": compact_provenance(
            source_provenance(PROJECT_ROOT)),
        "protocol": (f"{len(dev_ids)}_development_cv_refit_"
                     f"{len(test_ids)}_confirmation_test"),
        "api_calls": 0,
        "manifests": {
            "development": {"path": os.path.abspath(development_manifest),
                            "sha256": dev_hash, "n_games": len(dev_ids)},
            "test": {"path": os.path.abspath(test_manifest),
                     "sha256": test_hash, "n_games": len(test_ids)},
        },
        "snapshot_caches": [os.path.abspath(path) for path in cache_dirs],
        "raw_snapshot_caches": [os.path.abspath(path)
                                for path in raw_cache_dirs],
        "config": {
            "max_cv_epochs": epochs, "seeds": list(seeds), "lr": lr,
            "hidden_dim": hidden_dim, "n_layers": n_layers,
            "dropout": dropout, "smoothing": smoothing,
            "batch_size": batch_size,
            "selection_metric": selection_metric,
            "training": "mechanics_then_frozen_osm_residual",
            "selected_mechanical_epochs": selected_epochs[
                "mechanical_epochs"],
            "selected_osm_epochs": selected_epochs["osm_epochs"],
            "osm_probability_fusion": "logarithmic_pool",
            "osm_correction_weight": osm_correction_weight,
            "ablation_hyperparameters": "shared_with_full_model",
            "test_labels_cross_model_boundary": False,
        },
        "development_cv": development,
        "refit": refit,
        "fixed_test": fixed_test,
        "fixed_test_comparisons": comparisons,
    }
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    temporary = f"{output}.tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temporary, output)
    return payload


def main():
    parser = argparse.ArgumentParser(
        description="API-free formal CABAL GRC CV/refit/fixed-test stage")
    parser.add_argument("--development-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--snapshot-cache", action="append", default=[])
    parser.add_argument("--raw-snapshot-cache", action="append", default=[])
    parser.add_argument(
        "--data-dir", default=str(PROJECT_ROOT / "data/werewolf_records"))
    parser.add_argument(
        "--osm-dir", default=str(PROJECT_ROOT / "data/relational_grounding"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=.1)
    parser.add_argument("--smoothing", type=float, default=.05)
    parser.add_argument("--selection-metric", choices=("ria", "loss"),
                        default="ria")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--config", required=True,
                        help="method JSON supplying "
                             "grc.osm_correction_weight")
    parser.add_argument("--selected-mechanical-epochs", type=int)
    parser.add_argument("--selected-osm-epochs", type=int)
    args = parser.parse_args()
    run_formal_protocol(
        osm_correction_weight=grc_recipe_from_config(
            args.config)["osm_correction_weight"],
        development_manifest=args.development_manifest,
        test_manifest=args.test_manifest, cache_dirs=args.snapshot_cache,
        raw_cache_dirs=args.raw_snapshot_cache,
        data_dir=args.data_dir, osm_dir=args.osm_dir, output=args.output,
        epochs=args.epochs,
        seeds=tuple(range(args.base_seed, args.base_seed + args.seeds)),
        lr=args.lr, hidden_dim=args.hidden_dim, n_layers=args.n_layers,
        dropout=args.dropout, smoothing=args.smoothing,
        selection_metric=args.selection_metric, batch_size=args.batch_size,
        selected_mechanical_epochs=args.selected_mechanical_epochs,
        selected_osm_epochs=args.selected_osm_epochs)


if __name__ == "__main__":
    main()
