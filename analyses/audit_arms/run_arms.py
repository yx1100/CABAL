#!/usr/bin/env python3
"""LLM stage of the audit-arm ablation (fills an API cache, writes pooled beliefs).

Arms (all K=4, temperature 1.0, same pooling as production DHI):
  R  raw          production prompt (build_raw_global_audit_prompt), user_id audit-sample-i
  O  osm          raw + inline OSM acts + G_t aggregates (build_global_audit_prompt)
  T  topology     raw + G_t aggregates (build_raw_global_audit_prompt(graph=...))
  S  speech-only  raw record minus votes, vote results and elimination events
  A  actions-only raw record minus speeches and last words
  SC cot-sc       baselines.cot.infer_cot_sc (K=4, T=1.0)

Usage: python -B run_arms.py --arms R,O,T,SC --limit 30 [--subset subset.json] [--offline]
Writes out/<arm>.jsonl (one line per game, appended; finished games are skipped).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import threading

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("CABAL_ROOT", HERE.parents[1]))
sys.path.insert(0, str(REPO_ROOT))

from baselines.cot import infer_cot_sc  # noqa: E402
from belief_induction.language_audit import (_pool_disagreement, _score_prompt,  # noqa: E402
                              build_global_audit_prompt,
                              build_raw_global_audit_prompt)
from experiments.cabal_pipeline import load_game_data  # noqa: E402
from public_record import game_data as common  # noqa: E402
from support.api_client import configure_runtime, runtime_diagnostics  # noqa: E402

MODEL = os.environ.get("CABAL_MODEL", "deepseek-v4-flash")
API_URL = os.environ.get("CABAL_API_URL", "https://api.deepseek.com/chat/completions")
K, TEMPERATURE = 4, 1.0
RAW_RULE = "2. 本消融没有OSM语义动作，也没有G_t关系摘要。不得自行假定存在未给出的结构化关系。"
ARM_NOTE = {
    "S": "本消融还移除了全部投票记录、投票结果和放逐事件，只保留发言、遗言、夜间死亡公告和其他公开机械事件。",
    "A": "本消融还移除了全部发言和遗言文本，只保留投票、投票结果、放逐、死亡公告和其他公开机械事件。",
}
USER_PREFIX = {"R": "audit-sample-", "O": "osm-audit-", "T": "topology-audit-",
               "S": "speech-audit-", "A": "action-audit-"}


def speech_only_view(view):
    """Drop recorded votes, VOTING/PK_VOTING results and elimination events."""
    phases = []
    for phase in view["phases"]:
        phase = {k: v for k, v in phase.items() if k not in ("votes", "result")}
        if "events" in phase:
            phase["events"] = [e for e in phase["events"]
                               if e.get("type") != "elimination"]
        phases.append(phase)
    return {**view, "phases": phases}


def action_only_view(view):
    """Drop discussion speeches and last-words events; keep all mechanics."""
    phases = []
    for phase in view["phases"]:
        phase = {k: v for k, v in phase.items() if k != "speeches"}
        if "events" in phase:
            phase["events"] = [e for e in phase["events"]
                               if e.get("type") != "last_words"]
        phases.append(phase)
    return {**view, "phases": phases}


def build_prompt(arm, context, game, observations, graph, diagnostics):
    view = common.public_game_view(game)
    if arm == "R":
        return build_raw_global_audit_prompt(context, view, diagnostics=diagnostics)
    if arm == "O":
        return build_global_audit_prompt(context, observations, graph,
                                         diagnostics=diagnostics)
    if arm == "T":
        return build_raw_global_audit_prompt(context, view, graph=graph,
                                             diagnostics=diagnostics)
    filtered = speech_only_view(view) if arm == "S" else action_only_view(view)
    prompt = build_raw_global_audit_prompt(context, filtered, diagnostics=diagnostics)
    assert prompt.count(RAW_RULE) == 1
    return prompt.replace(RAW_RULE, RAW_RULE + ARM_NOTE[arm])


def pooled_audit(arm, game_id, data_dir, osm_dir):
    """Same pooling as dhi.global_audit.score_raw_global_audit_pool."""
    game, observations, graph = load_game_data(game_id, data_dir, osm_dir)
    if arm == "O" and observations is None:
        raise ValueError(f"missing OSM outputs: {game_id}")
    context = common.public_game_context(game)
    diagnostics = {}
    prompt = build_prompt(arm, context, game, observations, graph, diagnostics)
    samples = []
    for index in range(K):
        audit = _score_prompt(prompt, context, "local", temperature=TEMPERATURE,
                              user_id=f"{USER_PREFIX[arm]}{index}")
        samples.append(None if audit is None else {
            "beliefs": audit["beliefs"],
            "repairs": audit.get("format_repair_attempts", 0),
            "quota_valid": audit.get("assignment_quota_valid")})
    parsed = [s["beliefs"] for s in samples if s is not None]
    row = {"game_id": game_id, "arm": arm, "n_parsed": len(parsed),
           "prompt_chars": len(prompt), "truncation": diagnostics,
           "repairs": sum(s["repairs"] for s in samples if s),
           "samples": samples}
    if parsed:
        disagreement = _pool_disagreement(parsed)
        row["beliefs"] = [[sum(b[p][r] for b in parsed) / len(parsed)
                           for r in range(len(parsed[0][0]))]
                          for p in range(len(parsed[0]))]
        row["ess"] = 1 + (len(parsed) - 1) * (1 - disagreement)
        row["mean_pairwise_tv"] = disagreement
    return row


def cot_sc(game_id, data_dir, osm_dir):
    game, _, _ = load_game_data(game_id, data_dir, osm_dir)
    result = infer_cot_sc(common.public_game_view(game),
                          common.extract_public_evidence(game), "local")
    return {"game_id": game_id, "arm": "SC",
            "prediction": {str(k): v for k, v in result["predictions"].items()},
            "beliefs": {str(k): v for k, v in (result.get("beliefs") or {}).items()},
            "diagnostics": result.get("diagnostics", {})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default="R,O,T,S,A,SC")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--subset", help="json list of game ids (overrides manifest order)")
    parser.add_argument("--manifest", default=str(
        LEGACY.parent / "cabal/experiments/confirmation_1100.json"))
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data/confirmation_records"))
    parser.add_argument("--osm-dir", default=str(REPO_ROOT / "data/relational_grounding_confirmation"))
    parser.add_argument("--cache-dir", default=str(HERE / "cache"))
    parser.add_argument("--out-dir", default=str(HERE / "out"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    assert args.workers <= 32  # coordinator raised the cap from 8 to 32
    configure_runtime(provider="deepseek", api_url=API_URL, model=MODEL,
                      cache_dir=args.cache_dir, offline=args.offline)
    if args.subset:
        ids = json.load(open(args.subset))
    else:
        ids = [row["game_id"] for row in json.load(open(args.manifest))["games"]]
    ids = ids[:args.limit] if args.limit else ids
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    locks, tasks = {}, []
    for arm in args.arms.split(","):
        path = out / f"{arm}.jsonl"
        done = set()
        if path.exists():
            done = {json.loads(line)["game_id"] for line in open(path)
                    if line.strip()}
        locks[arm] = threading.Lock()
        tasks += [(arm, gid) for gid in ids if gid not in done]
    print(f"{len(tasks)} tasks", flush=True)

    def run(task):
        arm, gid = task
        if arm == "SC":
            return arm, cot_sc(gid, args.data_dir, args.osm_dir)
        return arm, pooled_audit(arm, gid, args.data_dir, args.osm_dir)

    finished = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, task) for task in tasks]
        for future in as_completed(futures):
            try:
                arm, row = future.result()
            except Exception as exc:  # keep going; missing games are retried on rerun
                failed += 1
                print(f"FAIL {type(exc).__name__}: {exc}", flush=True)
                continue
            if row.get("beliefs") is None and arm != "SC":
                failed += 1
                print(f"UNPARSED {arm} {row['game_id']}", flush=True)
                continue
            with locks[arm]:
                with open(out / f"{arm}.jsonl", "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            finished += 1
            if finished % 20 == 0:
                rt = runtime_diagnostics()
                print(f"done {finished}/{len(tasks)} failed={failed} "
                      f"calls={rt['api_calls']} hits={rt['cache_hits']}", flush=True)
    rt = runtime_diagnostics()
    print(json.dumps({"finished": finished, "failed": failed,
                      "api_calls": rt["api_calls"], "cache_hits": rt["cache_hits"]}),
          flush=True)


if __name__ == "__main__":
    main()
