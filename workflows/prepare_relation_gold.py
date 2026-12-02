#!/usr/bin/env python3
"""Select a blinded, length-stratified OSM annotation sample."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from public_record.game_data import extract_public_evidence


BUCKET_ORDER = ("short", "medium", "long")
DEFAULT_BUCKET_COUNTS = {"short": 60, "medium": 60, "long": 60}


def length_bucket(text):
    length = len(text)
    return "short" if length < 250 else "medium" if length <= 600 else "long"


def trim_candidate_pool(rows, bucket_counts):
    """Apply the fixed annotation budget after candidate IDs are assigned."""
    counts = Counter()
    selected = []
    for row in rows:
        bucket = row["length_bucket"]
        if counts[bucket] < bucket_counts[bucket]:
            selected.append(row)
            counts[bucket] += 1
    if dict(counts) != dict(bucket_counts):
        raise ValueError(f"could not satisfy bucket counts: {dict(counts)}")
    return selected


def select_speeches(manifest, data_dir, *, pool_per_bucket=60,
                    bucket_counts=None, seed=2027):
    bucket_counts = dict(bucket_counts or DEFAULT_BUCKET_COUNTS)
    if set(bucket_counts) != set(BUCKET_ORDER):
        raise ValueError("bucket counts must define short, medium and long")
    if any(not 1 <= count <= pool_per_bucket
           for count in bucket_counts.values()):
        raise ValueError("bucket counts must be within the candidate pool")
    candidates = defaultdict(list)
    source_by_game = {row["game_id"]: row["source_file"]
                      for row in manifest["games"]}
    for game_id in sorted(source_by_game):
        with open(Path(data_dir) / f"{game_id}.json", encoding="utf-8") as stream:
            game = json.load(stream)
        for speech in extract_public_evidence(game):
            bucket = length_bucket(speech["text"])
            rank = hashlib.sha256(
                f"{seed}:{speech['evidence_id']}".encode()).hexdigest()
            candidates[bucket].append((rank, game_id, speech))

    selected, used_games = [], set()
    for bucket in BUCKET_ORDER:
        for _, game_id, speech in sorted(candidates[bucket]):
            if game_id in used_games:
                continue
            selected.append({
                "game_id": game_id,
                "source_file": source_by_game[game_id],
                "evidence_id": speech["evidence_id"],
                "round": speech["round"],
                "phase": speech["phase"],
                "speaker": speech["speaker"],
                "text": speech["text"],
                "length": len(speech["text"]),
                "length_bucket": bucket,
            })
            used_games.add(game_id)
            if sum(row["length_bucket"] == bucket for row in selected) == pool_per_bucket:
                break
    expected = pool_per_bucket * 3
    if len(selected) != expected:
        raise ValueError(f"could select only {len(selected)} of {expected} speeches")
    selected.sort(key=lambda row: (row["length_bucket"], row["game_id"]))
    for index, row in enumerate(selected, 1):
        row["annotation_id"] = f"CABAL-OSM-{index:03d}"
        row["gold_actions"] = []
        row["annotation_status"] = "pending_review"
    return trim_candidate_pool(selected, bucket_counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",
                        default=ROOT / "experiments/development_600.json")
    parser.add_argument("--data-dir", default=ROOT / "data/werewolf_records")
    parser.add_argument("--output",
                        default=ROOT / "data/relation_annotations/private/osm_sample_180.jsonl")
    parser.add_argument("--pool-per-bucket", type=int, default=60)
    parser.add_argument("--short", type=int, default=60)
    parser.add_argument("--medium", type=int, default=60)
    parser.add_argument("--long", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    with open(args.manifest, encoding="utf-8") as stream:
        manifest = json.load(stream)
    rows = select_speeches(
        manifest, args.data_dir, pool_per_bucket=args.pool_per_bucket,
        bucket_counts={"short": args.short, "medium": args.medium,
                       "long": args.long}, seed=args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output)
    print(json.dumps({
        "n_speeches": len(rows),
        "n_games": len({row["game_id"] for row in rows}),
        "length_buckets": dict(Counter(row["length_bucket"] for row in rows)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
