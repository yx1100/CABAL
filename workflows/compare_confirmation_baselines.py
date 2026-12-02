#!/usr/bin/env python3
"""CABAL versus baselines on the current confirmation set.

ReAct may fail to emit a parseable legal assignment for some games. This
script therefore compares each baseline on the games where that baseline
produced an answer and reports the excluded count.

Dropping a baseline's own failures favours that baseline, so the comparison
is conservative from CABAL's side.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from legal_world_decoding import holm_correction
from legal_world_decoding.decoding_metrics import (
    paired_bootstrap_ci, paired_permutation_test)

METRICS = ("ria", "macro_f1", "wolf_f1")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmation-result", default=str(
        ROOT / "results/current/confirmation.json"))
    parser.add_argument("--baseline-result", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.confirmation_result, encoding="utf-8") as stream:
        confirmation = json.load(stream)
    cabal = {row["game_id"]: row["terminal_metrics"]
             for row in confirmation["variants"]["full"]["per_game"]}

    baselines, sources = {}, []
    for path in args.baseline_result:
        with open(path, encoding="utf-8") as stream:
            payload = json.load(stream)
        sources.append({"path": str(Path(path).resolve()),
                        "sha256": _sha256(path)})
        for name, result in payload.get("baseline_results", {}).items():
            if name in baselines:
                raise ValueError(f"baseline {name} appears in two results")
            rows = {row["game_id"]: row for row in result["per_game"]}
            succeeded = {gid: row for gid, row in rows.items()
                         if row.get("status") == "success"}
            baselines[name] = {
                "rows": succeeded,
                "n_attempted": len(rows),
                "n_failed": len(rows) - len(succeeded),
                "terminal_metrics": result["terminal_metrics"],
                "probabilistic_metrics": result.get("probabilistic_metrics"),
            }

    comparisons = {}
    for name, block in sorted(baselines.items()):
        ids = sorted(set(block["rows"]) & set(cabal))
        entry = {"n_compared": len(ids),
                 "n_excluded_baseline_failures": block["n_failed"]}
        for metric in METRICS:
            left = [cabal[gid][metric] for gid in ids]
            right = [block["rows"][gid]["terminal_metrics"][metric]
                     for gid in ids]
            entry[metric] = {
                "cabal_mean": statistics.mean(left),
                "baseline_mean": statistics.mean(right),
                "bootstrap": paired_bootstrap_ci(left, right),
                "permutation": paired_permutation_test(left, right),
            }
        comparisons[name] = entry

    # One Holm family per metric across the whole baseline family.
    names = sorted(comparisons)
    for metric in METRICS:
        corrected = holm_correction(
            [comparisons[name][metric]["permutation"]["p_value"]
             for name in names])
        for name, correction in zip(names, corrected):
            comparisons[name][metric]["holm"] = correction

    output = {
        "schema_version": 1,
        "purpose": "confirmation_baseline_comparison",
        "api_calls": 0,
        "confirmation_result": {
            "path": str(Path(args.confirmation_result).resolve()),
            "sha256": _sha256(args.confirmation_result)},
        "baseline_results": sources,
        "coverage_rule": "each baseline is compared on the games where it "
                         "produced a legal answer; excluding a baseline's own "
                         "failures favours that baseline",
        "baseline_summary": {
            name: {"n_attempted": block["n_attempted"],
                   "n_failed": block["n_failed"],
                   "terminal_metrics": block["terminal_metrics"]}
            for name, block in sorted(baselines.items())},
        "comparisons": comparisons,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    print(f"{'baseline':18s} {'n':>5s} {'fail':>5s} {'CABAL':>7s} "
          f"{'base':>7s} {'delta':>8s} {'CI95':>18s} {'holm p':>9s}")
    for name in names:
        row = comparisons[name]
        r = row["ria"]
        b = r["bootstrap"]
        print(f"{name:18s} {row['n_compared']:5d} "
              f"{row['n_excluded_baseline_failures']:5d} "
              f"{r['cabal_mean']*100:6.2f}% {r['baseline_mean']*100:6.2f}% "
              f"{b['mean_difference']*100:+7.2f}pp "
              f"[{b['ci_95'][0]*100:+6.2f},{b['ci_95'][1]*100:+6.2f}] "
              f"{r['holm']['adjusted_p_value']:9.4f} "
              f"{'SIG' if r['holm']['significant'] else 'ns'}")


if __name__ == "__main__":
    main()
