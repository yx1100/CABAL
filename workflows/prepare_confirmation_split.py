#!/usr/bin/env python3
"""Freeze a new game-file-disjoint confirmation set from top1000 only."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workflows.prepare_werewolf_split import (
    _read_exclusions, _write_json, largest_remainder_targets, sha256,
)
from data_preparation.werewolf import (convert_game, load_source, source_profile,
                             validate_converted)


def _rank(seed, value):
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def _room_collapsed_pool(eligible, seed, unique_rooms):
    """Return the candidate pool, optionally one deterministic game per room.

    Collapsing caps the pool at the number of distinct rooms, which on this
    corpus is far below a statistically powered confirmation set.  Callers
    that need a larger draw pass ``unique_rooms=False`` and the manifest
    records that rooms repeat inside the test set.
    """
    if not unique_rooms:
        return list(eligible)
    by_room = defaultdict(list)
    for row in eligible:
        by_room[str(row["room_id"])].append(row)
    return [min(rows, key=lambda row: _rank(seed, row["filename"]))
            for rows in by_room.values()]


def _display_path(path):
    """Repo-relative when possible; the source dir may be given relatively."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def prepare(raw_dir, output_dir, output_manifest, config_path,
            exclusions, count, seed, *, unique_rooms=True):
    raw_dir = Path(raw_dir)
    # Accept either a leaf directory or a corpus root holding a top1000/
    # subdirectory, matching prepare_werewolf_split's glob.
    paths = sorted(raw_dir.glob("*.json")) + sorted(
        (raw_dir / "top1000").glob("*.json"))
    if not paths:
        raise ValueError("confirmation source directory is empty")
    excluded_files, excluded_manifests = _read_exclusions(exclusions)
    eligible = []
    for path in paths:
        profile = source_profile(str(path))
        digest = sha256(path)
        if not profile["valid"] or profile["filename"] in excluded_files:
            continue
        profile.update(path=str(path), sha256=digest)
        eligible.append(profile)

    # Choose one game per room using filename-only seeded ranking before
    # looking at month/outcome strata.  Persistent player IDs are never model
    # inputs; within-test room uniqueness still prevents repeated lobbies from
    # dominating the estimate.
    #
    # Room collapsing caps the draw at the number of distinct rooms, which is
    # far below what a statistically powered confirmation set needs on this
    # corpus.  With unique_rooms=False every eligible game competes, repeated
    # lobbies are allowed, and the manifest says so.
    room_candidates = _room_collapsed_pool(eligible, seed, unique_rooms)
    if count < 1 or count > len(room_candidates):
        raise ValueError(
            f"requested {count} games but only {len(room_candidates)} "
            + ("unused unique rooms" if unique_rooms else "eligible games")
            + " are available")
    available = Counter((row["month"], row["result"])
                        for row in room_candidates)
    targets = largest_remainder_targets(available, count)
    by_stratum = defaultdict(list)
    for row in room_candidates:
        by_stratum[(row["month"], row["result"])].append(row)
    selected = []
    for stratum, target in sorted(targets.items()):
        ranked = sorted(by_stratum[stratum],
                        key=lambda row: _rank(seed + 1, row["filename"]))
        selected.extend(ranked[:target])
    selected.sort(key=lambda row: row["filename"])
    if len(selected) != count:
        raise AssertionError("locked selection is incomplete")
    if unique_rooms and len({row["room_id"] for row in selected}) != count:
        raise AssertionError("locked selection repeats rooms")

    games = []
    for row in selected:
        source = load_source(row["path"])
        game_id = f"game_d2_{Path(row['filename']).stem}"
        converted = convert_game(source, game_id)
        validate_converted(source, converted)
        _write_json(Path(output_dir) / f"{game_id}.json", converted)
        games.append({
            "game_id": game_id,
            "dataset": "FanLang-9",
            "source_collection": "top1000",
            "source_file": row["filename"],
            "source_sha256": row["sha256"],
            "month": row["month"],
            "room_id": str(row["room_id"]),
            "result": row["result"],
            "speech_count": row["speech_count"],
            "text_chars": row["text_chars"],
            "player_ids_available": all(row["player_ids"]),
        })

    payload = {
        "schema_version": 1,
        "purpose": "confirmation_test_split",
        "model_name": "CABAL",
        "configuration": {
            "path": str(Path(config_path).resolve().relative_to(ROOT)),
        },
        "selection": {
            "seed": seed,
            "required_source": _display_path(raw_dir),
            "raw_files_scanned": len(paths),
            "eligible_unused_files": len(eligible),
            "selection_pool_size": len(room_candidates),
            "one_game_per_room": unique_rooms,
            "excluded_manifests": excluded_manifests,
            "constraints": [
                "experiment configuration recorded before test selection",
                "never used by any earlier experiment manifest",
                "source filename disjoint from all prior manifests",
                "valid standard nine-player game",
                ("one deterministically selected game per room" if unique_rooms
                 else "repeated rooms allowed inside the test set"),
                "month and outcome proportional sampling",
                "persistent player IDs are not model inputs",
            ],
            "independence_claim": (
                ("held-out game files and within-test rooms; room/player "
                 "disjointness from development is not claimed")
                if unique_rooms else
                ("held-out game files only; rooms repeat inside the test set "
                 "and room/player disjointness from development is not "
                 "claimed")),
            "available_strata": {
                f"{key[0]}|{key[1]}": value
                for key, value in sorted(available.items())},
            "selected_strata": {
                f"{key[0]}|{key[1]}": value
                for key, value in sorted(targets.items())},
        },
        "summary": {
            "n_games": len(games),
            "n_unique_rooms": len({row["room_id"] for row in games}),
            "speech_count": sum(row["speech_count"] for row in games),
            "text_chars": sum(row["text_chars"] for row in games),
            "result_counts": dict(Counter(row["result"] for row in games)),
            "month_counts": dict(Counter(row["month"] for row in games)),
        },
        "games": games,
        "folds": [[row["game_id"] for row in games]],
    }
    _write_json(Path(output_manifest), payload)
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-dir", default=(
            ROOT / "data/cross_game_records/werewolf_boluoweifenda/top1000"))
    parser.add_argument("--output-dir", default=ROOT / "data/werewolf_records")
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--exclude-manifest", action="append", default=[])
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--seed", type=int, default=2031)
    parser.add_argument(
        "--allow-repeated-rooms", action="store_true",
        help="drop the one-game-per-room collapse; required for a draw "
             "larger than the number of distinct rooms")
    args = parser.parse_args()
    output = Path(args.output_manifest).resolve()
    exclusions = ([path for path in sorted((ROOT / "experiments").glob("*.json"))
                   if path.resolve() != output]
                  if not args.exclude_manifest else
                  [Path(path) for path in args.exclude_manifest])
    result = prepare(
        args.raw_dir, args.output_dir, output, args.config,
        exclusions, args.count, args.seed,
        unique_rooms=not args.allow_repeated_rooms)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
