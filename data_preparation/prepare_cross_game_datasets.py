#!/usr/bin/env python3
"""Prepare Avalon-NLU and Mafia-UCB as canonical CABAL game JSON files."""

import argparse
from collections import Counter
import glob
import hashlib
import json
import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from data_preparation.cross_game_datasets import (convert_avalon_file,
                                        convert_mafia_directory,
                                        deterministic_folds)

AVALON_COMMIT = "5d69036c22cf57be45877182f80b65b93e5d33f6"
MAFIA_COMMIT = "b87256a6f625f7ebaf1968e845787a902fc3570b"


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified_commit(path, expected):
    try:
        observed = subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(
            f"source checkout has no readable Git revision: {path}") from exc
    if observed != expected:
        raise ValueError(
            f"source revision mismatch for {path}: expected {expected}, "
            f"got {observed}")
    return observed


def _write_dataset(name, records, output_root, source_commit, license_name):
    output_dir = os.path.join(output_root, name)
    os.makedirs(output_dir, exist_ok=True)
    folds = deterministic_folds([game["game_id"] for game, _ in records])
    totals, rows = Counter(), []
    for game, counts in sorted(records, key=lambda row: row[0]["game_id"]):
        path = os.path.join(output_dir, f"{game['game_id']}.json")
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(game, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        totals.update(counts)
        rows.append({"game_id": game["game_id"], "fold": folds[game["game_id"]],
                     "players": len(game["config"]["players"]),
                     "role_counts": dict(Counter(
                         player["role"] for player in game["config"]["players"])),
                     "processed_sha256": _sha256(path)})
    manifest = {
        "schema_version": 1, "dataset": name, "source_commit": source_commit,
        "license": license_name, "n_games": len(records),
        "inference_contract": {
            "role_quota": (
                "fixed public 1/1/1/1/2 role counts"
                if name == "avalon_nlu" else
                "publicly documented uncertainty set: 1 or 2 mafioso; "
                "exact node.type count is label-only")},
        "split": {"type": "deterministic_balanced_game_level_5_fold",
                  "identity_limitation": (
                      "The public release does not provide a reliable persistent "
                      "cross-game participant identifier; folds are game-disjoint, "
                      "not verified participant-disjoint.")},
        "folds": [[row["game_id"] for row in rows if row["fold"] == fold]
                  for fold in range(5)],
        "aggregate_counts": dict(sorted(totals.items())), "games": rows,
    }
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return manifest_path, manifest


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--avalon-root", default=os.path.join(
        PROJECT_ROOT, "data/raw/external/avalon_nlu"))
    parser.add_argument("--mafia-root", default=os.path.join(
        PROJECT_ROOT, "data/raw/external/mafia_ucb"))
    parser.add_argument("--output-root", default=os.path.join(
        PROJECT_ROOT, "data/cross_game_records"))
    args = parser.parse_args(argv)

    avalon_paths = sorted(glob.glob(os.path.join(args.avalon_root, "dataset", "*.json")))
    mafia_paths = sorted(glob.glob(os.path.join(
        args.mafia_root, "dataset", "mafia_dataset", "*-data")))
    if len(avalon_paths) != 20:
        parser.error(f"expected 20 Avalon games, found {len(avalon_paths)}")
    if len(mafia_paths) != 44:
        parser.error(f"expected 44 Mafia games, found {len(mafia_paths)}")
    try:
        avalon_commit = _verified_commit(args.avalon_root, AVALON_COMMIT)
        mafia_commit = _verified_commit(args.mafia_root, MAFIA_COMMIT)
    except ValueError as exc:
        parser.error(str(exc))
    avalon = [convert_avalon_file(path) for path in avalon_paths]
    mafia = [convert_mafia_directory(path) for path in mafia_paths]
    outputs = []
    outputs.append(_write_dataset(
        "avalon_nlu", avalon, args.output_root,
        avalon_commit, "MIT"))
    outputs.append(_write_dataset(
        "mafia_ucb", mafia, args.output_root,
        mafia_commit,
        "NO LICENSE FILE FOUND IN SOURCE REPOSITORY"))
    for path, manifest in outputs:
        print(f"{path}: {manifest['n_games']} games")


if __name__ == "__main__":
    main()
