#!/usr/bin/env python3
"""Refit the staged GRC ensemble from a configuration without test data."""

import argparse
import json
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.relational_correction_protocol import (
    load_manifest, merge_snapshot_caches,
    validated_raw_first_osm_results, _snapshot_games,
)
from relational_correction import refit_staged_grc_ensemble


def _read(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def run(args):
    configuration = _read(args.config)
    manifest, game_ids, _ = load_manifest(args.manifest)

    snapshots, sources = merge_snapshot_caches(
        [args.raw_snapshot_cache], game_ids)
    rows = validated_raw_first_osm_results(
        game_ids, snapshots, sources, args.data_dir, args.osm_dir)
    games = _snapshot_games(rows)
    config = configuration["grc"]
    seeds = ((args.seed,) if args.seed is not None
             else tuple(config["seeds"]))
    started = time.time()
    runs = refit_staged_grc_ensemble(
        games, mechanical_epochs=config["mechanical_epochs"],
        osm_epochs=config["osm_epochs"], seeds=seeds,
        checkpoint_dir=args.checkpoint_dir,
        hidden_dim=config["hidden_dim"], n_layers=config["n_layers"],
        dropout=config["dropout"], smoothing=config["smoothing"],
        lr=config["learning_rate"], batch_size=config["batch_size"])
    checkpoints = []
    for seed in seeds:
        path = Path(args.checkpoint_dir) / f"refit_seed_{seed}.pt"
        if not path.exists():
            raise RuntimeError(f"missing refit checkpoint: {path}")
        checkpoints.append({"seed": seed, "path": str(path.resolve())})
    payload = {
        "schema_version": 1,
        "purpose": "development_refit",
        "configuration": {"path": str(Path(args.config).resolve())},
        "development_manifest": {"path": str(Path(args.manifest).resolve()),
                                 "n_games": len(game_ids)},
        "test_data_used": False,
        "config": {**config, "seeds_in_this_run": list(seeds)},
        "elapsed_seconds": time.time() - started,
        "runs": [{key: value for key, value in run.items()
                  if key not in {"model", "train_games"}} for run in runs],
        "checkpoints": checkpoints,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temporary, output)
    print(json.dumps({"elapsed_seconds": payload["elapsed_seconds"],
                      "checkpoints": checkpoints}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--raw-snapshot-cache", required=True)
    parser.add_argument("--osm-dir", required=True)
    parser.add_argument("--data-dir", default=str(ROOT / "data/werewolf_records"))
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
