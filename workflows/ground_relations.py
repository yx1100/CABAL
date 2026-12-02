#!/usr/bin/env python3
"""
ground_relations.py — 关系落地批量处理入口脚本

用法：
  # 试运行（仅结构化提取，不调 LLM）
  python workflows/ground_relations.py --dry-run --limit 3

  # 完整运行（含 LLM 解析）
  python workflows/ground_relations.py --limit 3

  # 全量运行
  python workflows/ground_relations.py

  # 断点续传
  python workflows/ground_relations.py --resume
"""

import os
import sys
import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# 确保项目路径在 sys.path 中
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from relational_grounding.grounding_pipeline import process_games
from support.api_client import (DEFAULT_API_WORKERS, MAX_API_CONCURRENCY,
                               configure_runtime, runtime_diagnostics)
from relational_grounding.validate_grounding import load_osm_pair, output_set_ready
from support.provenance import compact_provenance, source_provenance

# 默认路径
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "werewolf_records")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "relational_grounding")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="OSM — Observation Structuring Module 批量处理")
    parser.add_argument("--data-root", default=DATA_ROOT,
                        help=f"游戏数据根目录（默认: {DATA_ROOT}）")
    parser.add_argument("--output-dir", default=OUTPUT_DIR,
                        help=f"输出目录（默认: {OUTPUT_DIR}）")
    parser.add_argument("--api-key", default=None,
                        help="DeepSeek API key（默认从环境变量 DEEPSEEK_API_KEY 读取）")
    parser.add_argument("--limit", type=int, default=None,
                        help="最大处理局数（默认: 不限）")
    parser.add_argument("--manifest", default=None,
                        help="只处理冻结实验清单中的游戏")
    parser.add_argument("--per-fold-limit", type=int, default=None,
                        help="配合--manifest，每折取前N局用于开发筛选")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅结构化提取，不调 LLM")
    parser.add_argument("--resume", action="store_true",
                        help="跳过已处理的游戏（断点续传）")
    parser.add_argument("--verbose", action="store_true", default=True,
                        help="打印进度（默认: True）")
    parser.add_argument("--quiet", action="store_true",
                        help="静默模式")
    parser.add_argument("--workers", type=int, default=DEFAULT_API_WORKERS)
    parser.add_argument("--api-cache-dir", default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--max-api-calls", type=int, default=None)
    parser.add_argument("--max-cost-cny", type=float, default=None)
    parser.add_argument("--llm-provider", choices=("deepseek", "ollama"),
                        default="deepseek")
    parser.add_argument("--llm-url", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument(
        "--summary-output", default=None,
        help="write a transcript-free aggregate run record as JSON")

    args = parser.parse_args()

    # API key：优先用命令行参数，其次环境变量
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not 1 <= args.workers <= MAX_API_CONCURRENCY:
        parser.error(f"--workers must be in [1, {MAX_API_CONCURRENCY}]")
    include_game_ids = None
    if args.manifest:
        with open(args.manifest, encoding="utf-8") as stream:
            manifest = json.load(stream)
        rows = manifest.get("games")
        folds = manifest.get("folds")
        if not isinstance(rows, list) or not isinstance(folds, list):
            parser.error("--manifest must contain games and folds")
        listed = {row.get("game_id") for row in rows}
        if args.per_fold_limit is not None:
            if args.per_fold_limit < 1:
                parser.error("--per-fold-limit must be positive")
            include_game_ids = {
                game_id for fold in folds
                for game_id in fold[:args.per_fold_limit]}
        else:
            include_game_ids = listed
        if (None in listed or len(listed) != len(rows)
                or not include_game_ids <= listed):
            parser.error("--manifest contains invalid or duplicate game IDs")
    elif args.per_fold_limit is not None:
        parser.error("--per-fold-limit requires --manifest")
    configure_runtime(cache_dir=args.api_cache_dir,
                      max_api_calls=args.max_api_calls,
                      max_cost_cny=args.max_cost_cny,
                      offline=args.offline, provider=args.llm_provider,
                      api_url=args.llm_url, model=args.llm_model)
    if (not args.dry_run and args.llm_provider == "deepseek"
            and not api_key and not args.offline):
        print("错误：需要 DeepSeek API key。"
              "设置环境变量 DEEPSEEK_API_KEY 或通过 --api-key 传入。"
              "\n使用 --dry-run 可跳过 LLM 调用。")
        sys.exit(1)
    api_key = api_key or ("ollama" if args.llm_provider == "ollama"
                          else "offline-cache")

    if args.quiet:
        args.verbose = False

    # 断点续传：读取已处理的 game_id
    if args.resume and os.path.exists(args.output_dir):
        completed = set()
        for gid in os.listdir(args.output_dir):
            if output_set_ready(args.output_dir, gid,
                                require_full=not args.dry_run):
                completed.add(gid)
        if args.verbose:
            print(f"断点续传：{len(completed)} 局已有 OSM v2 输出")
    else:
        completed = set()

    if args.verbose:
        print(f"数据目录: {args.data_root}")
        print(f"输出目录: {args.output_dir}")
        print(f"模式: {'DRY RUN' if args.dry_run else 'FULL (LLM)'}")
        print(f"限制: {args.limit or '无'}")
        print()

    started_at = time.perf_counter()
    usage = {"api_calls": 0, "responses": 0, "cache_hits": 0}
    usage_lock = threading.Lock()

    def record_usage(event):
        with usage_lock:
            if event.get("event") == "request":
                usage["api_calls"] += int(event.get("api_calls", 1))
                return
            if event.get("event") != "response":
                return
            usage["responses"] += 1
            usage["cache_hits"] += int(bool(event.get("cache_hit")))
            for key, value in event.items():
                if (key not in ("api_calls", "responses", "cache_hits")
                        and isinstance(value, (int, float))
                        and not isinstance(value, bool)):
                    usage[key] = usage.get(key, 0) + value

    with ThreadPoolExecutor(max_workers=args.workers) as speech_executor:
        summaries = process_games(
            args.data_root,
            api_key=api_key,
            output_dir=args.output_dir,
            limit=args.limit,
            dry_run=args.dry_run,
            verbose=args.verbose,
            include_game_ids=include_game_ids,
            skip_game_ids=completed,
            speech_executor=speech_executor,
            usage_callback=record_usage,
            game_workers=min(args.workers, max(1, args.limit or args.workers)),
        )

    # 打印汇总
    ok = [s for s in summaries if "error" not in s]
    err = [s for s in summaries if "error" in s]
    print(f"\n{'='*60}")
    print(f"处理完成: {len(ok)} OK, {len(err)} FAILED")
    if ok:
        total_obs = sum(s["n_observations"] for s in ok)
        total_edges = sum(s["n_edges"] for s in ok)
        print(f"总观测数: {total_obs}")
        print(f"总边数: {total_edges}")
    if err:
        for e in err:
            print(f"  ✗ {e['game_id']}: {e['error']}")
    runtime = runtime_diagnostics()
    print(f"API runtime: {runtime}")
    if args.summary_output:
        per_game = []
        expected_ids = (set(include_game_ids) if include_game_ids is not None
                        else {row["game_id"] for row in ok})
        ready_ids = []
        for game_id in sorted(expected_ids):
            folder = os.path.join(args.output_dir, game_id)
            ot_path = os.path.join(folder, f"{game_id}_O_t.jsonl")
            gt_path = os.path.join(folder, f"{game_id}_G_t.json")
            if not output_set_ready(
                    args.output_dir, game_id, require_full=not args.dry_run):
                continue
            observations, graph = load_osm_pair(
                ot_path, gt_path, require_full=not args.dry_run)
            ready_ids.append(game_id)
            per_game.append({
                "game_id": game_id,
                "n_observations": len(observations),
                "n_edges": len(graph.edges),
                "o_t_sha256": _sha256(ot_path),
                "g_t_sha256": _sha256(gt_path),
            })
        payload = {
            "summary_schema_version": 1,
            "purpose": "osm_generation_record",
            "privacy": {
                "contains_transcript": False,
                "contains_player_ids": False,
            },
            "source_provenance": compact_provenance(
                source_provenance(PROJECT_ROOT)),
            "config": {
                "data_root": os.path.abspath(args.data_root),
                "output_dir": os.path.abspath(args.output_dir),
                "manifest": ({
                    "path": os.path.abspath(args.manifest),
                    "sha256": _sha256(args.manifest),
                } if args.manifest else None),
                "workers": args.workers,
                "provider": args.llm_provider,
                "model_override": args.llm_model,
                "dry_run": args.dry_run,
            },
            "coverage": {
                "expected": len(expected_ids), "successful": len(ready_ids),
                "failed": len(expected_ids) - len(ready_ids),
            },
            "aggregate": {
                "n_observations": sum(row["n_observations"]
                                      for row in per_game),
                "n_edges": sum(row["n_edges"] for row in per_game),
                "elapsed_seconds": time.perf_counter() - started_at,
            },
            "api_runtime": runtime,
            "usage": usage,
            "failures": err + [{"game_id": game_id,
                                 "error": "missing_or_invalid_output"}
                                for game_id in sorted(expected_ids - set(ready_ids))
                                if game_id not in {
                                    row.get("game_id") for row in err}],
            "per_game": per_game,
        }
        output = os.path.abspath(args.summary_output)
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        temporary = f"{output}.tmp"
        with open(temporary, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, output)
        print(f"OSM summary saved: {output}")


if __name__ == "__main__":
    main()
