#!/usr/bin/env python3
"""Build a non-duplicate Werewolf split from the retained source corpus."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_preparation.werewolf import (convert_game, load_source, source_profile,
                             validate_converted)


# Every historical manifest was retired when the campaign was reset, so there
# is nothing to exclude by default.  Pass --exclude-manifest to keep a later
# draw disjoint from an earlier one (for example confirmation versus
# development); exclusion matches on source filename.
DEFAULT_EXCLUDES = ()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def balanced_room_folds(rows, n_folds):
    """Keep reused rooms together while greedily balancing speech load."""
    if n_folds < 2:
        raise ValueError("at least two folds are required")
    groups = defaultdict(list)
    for row in rows:
        key = (f"room:{row['room_id']}" if row.get("room_id") is not None
               else f"game:{row['game_id']}")
        groups[key].append(row)
    folds, loads = [[] for _ in range(n_folds)], [0] * n_folds
    group_rows = sorted(
        groups.values(),
        key=lambda values: (
            -sum(row["speech_count"] for row in values),
            min(row["game_id"] for row in values)))
    for values in group_rows:
        index = min(range(n_folds),
                    key=lambda fold: (loads[fold], len(folds[fold]), fold))
        folds[index].extend(row["game_id"] for row in values)
        loads[index] += sum(row["speech_count"] for row in values)
    return [sorted(values) for values in folds], loads


def largest_remainder_targets(counts, total):
    """Allocate an exact total proportionally across non-empty strata."""
    population = sum(counts.values())
    if total < 1 or total > population:
        raise ValueError("target count must fit the available population")
    exact = {key: total * value / population for key, value in counts.items()}
    targets = {key: int(value) for key, value in exact.items()}
    remaining = total - sum(targets.values())
    order = sorted(counts, key=lambda key: (
        -(exact[key] - targets[key]), str(key)))
    for key in order[:remaining]:
        targets[key] += 1
    return targets


def select_profiles(paths, excluded_files, count, seed):
    rows = []
    for path in sorted(paths):
        profile = source_profile(str(path))
        digest = sha256(path)
        if not profile["valid"] or profile["filename"] in excluded_files:
            continue
        profile.update(path=str(path), sha256=digest)
        rows.append(profile)
    counts = Counter((row["month"], row["result"]) for row in rows)
    targets = largest_remainder_targets(counts, count)
    by_stratum = defaultdict(list)
    for row in rows:
        by_stratum[(row["month"], row["result"])].append(row)
    selected = []
    for stratum, target in sorted(targets.items()):
        ranked = sorted(by_stratum[stratum], key=lambda row: hashlib.sha256(
            f"{seed}:{row['filename']}".encode()).hexdigest())
        selected.extend(ranked[:target])
    return sorted(selected, key=lambda row: row["filename"]), targets, counts


def _read_exclusions(paths):
    files, manifests = set(), []
    for path in paths:
        resolved = Path(path).resolve()
        with open(resolved, encoding="utf-8") as stream:
            value = json.load(stream)
        try:
            display_path = resolved.relative_to(ROOT.resolve())
        except ValueError:
            display_path = resolved
        manifests.append({"path": str(display_path)})
        for row in value.get("games", []):
            if row.get("source_file"):
                files.add(row["source_file"])
    return files, manifests


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def prepare(raw_dir, output_dir, output_manifest, exclusions, count, seed,
            *, folds=5, purpose="development_split"):
    raw_dir = Path(raw_dir)
    paths = list(raw_dir.glob("*.json")) + list(
        (raw_dir / "top1000").glob("*.json"))
    excluded_files, manifests = _read_exclusions(exclusions)
    selected, targets, available = select_profiles(
        paths, excluded_files, count, seed)
    if len(selected) != count:
        raise AssertionError("selection did not produce the requested count")

    games = []
    for row in selected:
        source = load_source(row["path"])
        game_id = f"game_d2_{Path(row['filename']).stem}"
        game = convert_game(source, game_id)
        validate_converted(source, game)
        _write_json(Path(output_dir) / f"{game_id}.json", game)
        games.append({
            "game_id": game_id,
            "source_file": row["filename"],
            "source_sha256": row["sha256"],
            "month": row["month"],
            "result": row["result"],
            "room_id": row["room_id"],
            "speech_count": row["speech_count"],
            "text_chars": row["text_chars"],
            "known_player_ids": sum(bool(value)
                                    for value in row["player_ids"]),
        })

    # Cross-validation needs real folds.  Rooms are kept inside one fold so a
    # reused lobby cannot sit on both sides of a fold boundary; this is fold
    # hygiene inside one draw and is not a disjointness claim between draws.
    fold_ids, fold_loads = balanced_room_folds(games, folds)

    payload = {
        "schema_version": 1,
        "purpose": purpose,
        "model_name": "CABAL",
        "selection": {
            "seed": seed,
            "requested_games": count,
            "raw_files_scanned": len(paths),
            "excluded_manifests": manifests,
            "n_folds": folds,
            "fold_assignment": "balanced_room_grouped_by_speech_load",
            "constraints": [
                "valid_standard_nine_player_game",
                "unique_source_filename",
                "month_and_result_proportional_sampling",
                "rooms_kept_within_a_single_fold",
            ],
            "room_or_player_disjointness_required": False,
            "available_strata": {f"{key[0]}|{key[1]}": value
                                  for key, value in sorted(available.items())},
            "selected_strata": {f"{key[0]}|{key[1]}": value
                                 for key, value in sorted(targets.items())},
        },
        "summary": {
            "n_games": len(games),
            "n_source_files": len({row["source_file"] for row in games}),
            "speech_count": sum(row["speech_count"] for row in games),
            "text_chars": sum(row["text_chars"] for row in games),
            "result_counts": dict(Counter(row["result"] for row in games)),
            "month_counts": dict(Counter(row["month"] for row in games)),
            "n_rooms": len({row["room_id"] for row in games}),
            "fold_sizes": [len(fold) for fold in fold_ids],
            "fold_speech_loads": fold_loads,
        },
        "games": games,
        "folds": fold_ids,
    }
    _write_json(Path(output_manifest), payload)
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=(
        ROOT / "data/cross_game_records/werewolf_boluoweifenda"))
    parser.add_argument("--output-dir", default=ROOT / "data/werewolf_records")
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--exclude-manifest", action="append",
                        default=[str(path) for path in DEFAULT_EXCLUDES])
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--folds", type=int, default=5,
                        help="cross-validation folds recorded in the manifest")
    parser.add_argument(
        "--purpose", default="development_split",
        help="descriptive label for the generated split")
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    payload = prepare(args.raw_dir, args.output_dir, args.output_manifest,
                      args.exclude_manifest, args.count, args.seed,
                      folds=args.folds, purpose=args.purpose)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
