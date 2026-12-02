#!/usr/bin/env python3
"""Rebuttal corrector variants: refit on dev600, evaluate on confirmation 1100.

train:    python variants.py train --variant v2_ungated --seed 42
evaluate: python variants.py evaluate --output results/werewolf_variants.json
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch

import importlib.util

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CABAL_ROOT", HERE.parents[2]))
sys.path.insert(0, str(ROOT))

_rc_spec = importlib.util.spec_from_file_location(
    "relational_correction.residual_corrector", HERE / "residual_corrector.py")
_rc_mod = importlib.util.module_from_spec(_rc_spec)
sys.modules["relational_correction.residual_corrector"] = _rc_mod
_rc_spec.loader.exec_module(_rc_mod)

from experiments.relational_correction_protocol import (  # noqa: E402
    _dhi_summary, _evaluate_fixed_predictions, _snapshot_games,
    load_manifest, merge_snapshot_caches, validated_raw_first_osm_results)
from legal_world_decoding import (  # noqa: E402
    paired_bootstrap_ci, paired_permutation_test)
from relational_correction.residual_corrector import (  # noqa: E402
    GRCModel, _snapshot_assignment_tensor)
from relational_correction.training import (  # noqa: E402
    _decode_mean_probabilities, _schema_from_games, _seed_everything,
    _train_epoch)

CONFIG = json.load(open(ROOT / "experiments/cabal_config.json"))["grc"]
SEEDS = tuple(CONFIG["seeds"])
CKPT = HERE.parent / "checkpoints"
# epochs: "staged" = locked 21 mechanical + 9 frozen-backbone semantic epochs;
# an int = single joint stage with all relations.
VARIANTS = {
    "full_retrained": dict(model={}, epochs="staged", opts={}),
    "v1_no_language": dict(model={}, epochs="staged",
                           opts={"without_dhi": True}),
    "v2_ungated": dict(model={"gating": "none"}, epochs="staged", opts={}),
    "v3_shared_gate": dict(model={"gating": "shared"}, epochs="staged",
                           opts={}),
    "v4_early_fusion_30ep": dict(model={"fusion": "early"}, epochs=30,
                                 opts={}),
    "v4_early_fusion_21ep": dict(model={"fusion": "early"}, epochs=21,
                                 opts={}),
}
METRICS = ("ria", "macro_f1", "wolf_f1", "game_exact_match")


def load_games(manifest, cache, data_dir, osm_dir, *, test):
    _, ids, _ = load_manifest(ROOT / manifest, require_test_purpose=test)
    snapshots, sources = merge_snapshot_caches([str(ROOT / cache)], ids)
    rows = validated_raw_first_osm_results(
        ids, snapshots, sources, str(ROOT / data_dir), str(ROOT / osm_dir))
    return rows, _snapshot_games(rows, unlabelled=test)


def fit(games, variant, seed):
    """training.fit_staged_grc_fixed_epochs plus the variant flags."""
    spec = VARIANTS[variant]
    _seed_everything(seed)
    role_names, relation_names = _schema_from_games(games)
    model_config = {"hidden_dim": CONFIG["hidden_dim"],
                    "n_layers": CONFIG["n_layers"],
                    "dropout": CONFIG["dropout"],
                    "smoothing": CONFIG["smoothing"],
                    "role_names": role_names,
                    "relation_names": relation_names, **spec["model"]}
    model = GRCModel(**model_config)
    adamw = dict(lr=CONFIG["learning_rate"], weight_decay=1e-4)
    batch = CONFIG["batch_size"]
    optimizer = torch.optim.AdamW(model.parameters(), **adamw)
    if spec["epochs"] == "staged":
        for _ in range(CONFIG["mechanical_epochs"]):
            _train_epoch(model, games, optimizer,
                         {"without_relations": True, **spec["opts"]},
                         batch_size=batch)
        # Shared gate: the one gate network must also learn from the
        # semantic stage, so it stays trainable there.
        stage2 = [p for n, p in model.named_parameters()
                  if n.startswith("osm_") or (
                      model.gating == "shared" and n.startswith("gate."))]
        ids = {id(p) for p in stage2}
        for p in model.parameters():
            p.requires_grad_(id(p) in ids)
        optimizer = torch.optim.AdamW(stage2, **adamw)
        for _ in range(CONFIG["osm_epochs"]):
            _train_epoch(model, games, optimizer, dict(spec["opts"]),
                         batch_size=batch)
        for p in model.parameters():
            p.requires_grad_(True)
    else:
        for _ in range(spec["epochs"]):
            _train_epoch(model, games, optimizer, dict(spec["opts"]),
                         batch_size=batch)
    return model.eval(), model_config


def train(variant, seed):
    spec = VARIANTS[variant]
    _, games = load_games("experiments/development_600.json",
                          "data/belief_cache/snapshots/dev600_pool4",
                          "data/werewolf_records", "data/relational_grounding",
                          test=False)
    started = time.time()
    model, model_config = fit(games, variant, seed)
    path = CKPT / variant / f"seed_{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model_config,
                "variant": variant, "seed": seed, "epochs": spec["epochs"],
                "forward_options": spec["opts"]}, path)
    print(json.dumps({"variant": variant, "seed": seed, "path": str(path),
                      "seconds": round(time.time() - started, 1)}))


def load_model(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = GRCModel(**payload["config"])
    model.load_state_dict(payload["state_dict"])
    return model.eval()


def predict(models, test_games, opts):
    """Return (product-of-averaged-marginals, world-posterior MAP) predictions."""
    standard, world_map = {}, {}
    for game_id in sorted(test_games):
        (snapshot,) = test_games[game_id]
        with torch.no_grad():
            outputs = [model(snapshot, **opts) for model in models]
        probabilities = torch.stack(
            [o.role_probabilities for o in outputs]).mean(0)
        posterior = torch.stack(
            [o.assignment_log_probs.exp() for o in outputs]).mean(0)
        best = _snapshot_assignment_tensor(snapshot)[posterior.argmax()]
        base = {"game_id": game_id, "role_probabilities": probabilities,
                "n_models": len(models)}
        standard[game_id] = [{
            **base, "aggregation": "mean_probabilities_then_quota_decode",
            "prediction": _decode_mean_probabilities(probabilities, snapshot)}]
        world_map[game_id] = [{
            **base, "aggregation": "map_of_mean_legal_world_posterior",
            "prediction": {pid: snapshot.role_names[int(role)]
                           for pid, role in zip(snapshot.player_ids, best)}}]
    return standard, world_map


def paired(reference, alternative):
    ref = {r["game_id"]: r["terminal_metrics"] for r in reference["per_game"]}
    alt = {r["game_id"]: r["terminal_metrics"] for r in alternative["per_game"]}
    assert set(ref) == set(alt)
    ids = sorted(ref)
    out = {}
    for metric in METRICS:
        # variant minus reference, so positive means the variant is better
        a = [alt[g][metric] for g in ids]
        b = [ref[g][metric] for g in ids]
        out[metric] = {"bootstrap": paired_bootstrap_ci(a, b),
                       "permutation": paired_permutation_test(a, b)}
    return out


def evaluate(output):
    results, test_games = load_games(
        "experiments/confirmation_1100.json",
        "data/belief_cache/snapshots/confirmation_pool4",
        "data/confirmation_records",
        "data/relational_grounding_confirmation", test=True)
    assert len(test_games) == 1100
    retained = [load_model(ROOT / "data/relational_correction_checkpoints/"
                           f"confirmation_k4/refit_seed_{s}.pt") for s in SEEDS]
    variants = {"dhi_only": _dhi_summary(results)}

    def add(name, models, opts):
        standard, world_map = predict(models, test_games, opts)
        variants[name] = _evaluate_fixed_predictions(standard, results)
        variants[name + "__world_map"] = _evaluate_fixed_predictions(
            world_map, results)

    add("full", retained, {})
    add("lean_mechanical_only", retained, {"without_relations": True})
    add("full_test_time_without_dhi", retained, {"without_dhi": True})
    for name, spec in VARIANTS.items():
        paths = [CKPT / name / f"seed_{s}.pt" for s in SEEDS]
        if all(p.exists() for p in paths):
            add(name, [load_model(p) for p in paths], spec["opts"])
    summarize(variants, output)


def summarize(variants, output):
    summary = {}
    for name, value in variants.items():
        summary[name] = {
            "terminal_metrics": value["terminal_metrics"],
            "probabilistic_metrics": value["probabilistic_metrics"],
            "vs_full": paired(variants["full"], value),
            "vs_dhi_only": paired(variants["dhi_only"], value),
        }
    per_game = {name: {r["game_id"]: r["terminal_metrics"]
                       for r in value["per_game"]}
                for name, value in variants.items()}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as stream:
        json.dump({"api_calls": 0, "n_games": len(per_game["full"]),
                   "note": "post-hoc descriptive analysis",
                   "summary": summary}, stream, indent=1)
    with open(Path(output).with_suffix(".per_game.json"), "w") as stream:
        json.dump(per_game, stream)
    for name, value in summary.items():
        t, p = value["terminal_metrics"], value["probabilistic_metrics"]
        print(f"{name:40s} RIA {100*t['ria']:.2f} exact "
              f"{100*t['game_exact_match']:.2f} NLL {p['nll']:.4f}")


def mafia(output):
    """Five-fold OOF on Mafia, as in evaluate_cross_game_portability.py."""
    from experiments.cabal_pipeline import evaluate_grc_runs
    manifest = json.load(open(
        ROOT / "data/cross_game_records/mafia_ucb/manifest.json"))
    ids = [row["game_id"] for row in manifest["games"]]
    snapshots, sources = merge_snapshot_caches(
        [str(ROOT / "data/belief_cache/snapshots/mafia")], ids)
    results = validated_raw_first_osm_results(
        ids, snapshots, sources,
        str(ROOT / "data/cross_game_records/mafia_ucb"),
        str(ROOT / "data/relational_grounding_mafia"))
    games = {row["game_id"]: [row["final_grc_snapshot"]] for row in results}
    folds = manifest["folds"]

    def runs_for(make):
        return [{"fold": fold, "seed": seed, "test_games": test_ids,
                 "best_epoch": None, "model": make(fold, test_ids, seed)}
                for fold, test_ids in enumerate(folds) for seed in SEEDS]

    retained = runs_for(lambda fold, _, seed: load_model(
        ROOT / "data/relational_correction_checkpoints/mafia/"
        f"fold_{fold}_seed_{seed}.pt"))
    variants = {"dhi_only": _dhi_summary(results),
                "full": evaluate_grc_runs(retained, results),
                "lean_mechanical_only": evaluate_grc_runs(
                    retained, results,
                    forward_options={"without_relations": True}),
                "full_test_time_without_dhi": evaluate_grc_runs(
                    retained, results, forward_options={"without_dhi": True})}
    for name, spec in VARIANTS.items():
        runs = runs_for(lambda fold, test_ids, seed: fit(
            {g: games[g] for g in ids if g not in set(test_ids)},
            name, seed)[0])
        variants[name] = evaluate_grc_runs(
            runs, results, forward_options=spec["opts"])
    summarize(variants, output)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    t.add_argument("--seed", type=int, required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--output", required=True)
    m = sub.add_parser("mafia")
    m.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        train(args.variant, args.seed)
    elif args.command == "evaluate":
        evaluate(args.output)
    else:
        mafia(args.output)


if __name__ == "__main__":
    main()
