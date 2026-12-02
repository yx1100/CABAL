#!/usr/bin/env python3
"""
experiments.cabal_pipeline — CABAL 统一实验入口

一命令跑完全流程：
  python -m experiments.cabal_pipeline --data-dir data/ --output results/

用法:
  # 完整实验（OSM + DHI + GRC 训练 + 评估）
  python -m experiments.cabal_pipeline --games 28 --train-grc --seeds 3

  # 跳过 OSM（已有输出）
  python -m experiments.cabal_pipeline --games 28 --skip-osm --train-grc --seeds 3

  # 仅 DHI（不训练 GRC）
  python -m experiments.cabal_pipeline --games 11
"""

import os
import sys
import json
import argparse
import hashlib
import subprocess
import time
import threading
from datetime import datetime
from typing import List, Optional, Tuple
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from public_record import game_data as common
from belief_induction import score_raw_global_audit_pool
from relational_correction import (build_snapshot, cross_validate_grc, load_snapshot_cache,
                 save_snapshot_cache)
from relational_grounding.observation_models import GameGraph
from relational_grounding.grounding_pipeline import process_game, replay_graph
from relational_grounding.normalize_observations import normalize_ledger
from relational_grounding.validate_grounding import load_osm_pair, output_set_ready
from legal_world_decoding import (evaluate_terminal,
                     aggregate_terminal_evaluations, evaluate_probabilities,
                     aggregate_probability_evaluations, compute_efficiency,
                     paired_bootstrap_ci, paired_permutation_test,
                     holm_correction, decode_constrained,
                     DEEPSEEK_V4_FLASH_CNY_PRICING,
                     logarithmic_probability_pool)
from baselines import run_baseline, BASELINE_MAP
from experiments.ablations import AblationConfig
from support.progress import ProgressBar
from support.provenance import compact_provenance, source_provenance
from support.api_client import (MAX_API_CONCURRENCY, DEFAULT_API_WORKERS,
                               begin_usage_scope, configure_runtime,
                               end_usage_scope, runtime_diagnostics)

# ── 路径 ──────────────────────────────────────────────────

DEFAULT_DATA = os.path.join(PROJECT_ROOT, "data", "werewolf_records")
DEFAULT_OSM_OUTPUT = os.path.join(
    PROJECT_ROOT, "data", "relational_grounding")


def _active_llm_pricing():
    runtime = runtime_diagnostics()
    if runtime.get("provider") == "ollama":
        return {"currency": "CNY", "model": runtime.get("model") or "ollama",
                "cache_hit_per_million": 0.0,
                "cache_miss_per_million": 0.0,
                "output_per_million": 0.0}
    return DEEPSEEK_V4_FLASH_CNY_PRICING


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ═══════════════════════════════════════════════════════════
# Game Loading
# ═══════════════════════════════════════════════════════════

def find_games(data_dir: str, limit: int = None) -> List[str]:
    """扫描数据目录，返回 game_id 列表。

    支持三种结构：
      - data_dir/game_xxx/game_data.json（子目录）
      - data_dir/YYYY-MM-DD/game_xxx/game_data.json（日期子目录）
      - data_dir/game_xxx.json（平铺 JSON）
    """
    games = []
    # Pass 1: 直连（data_dir 直接包含 game 目录）
    for entry in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, entry, "game_data.json")
        if os.path.isfile(path):
            games.append(entry)
            if limit and len(games) >= limit:
                return games

    # Pass 2: 日期子目录（data_dir/YYYY-MM-DD/game_xxx/）
    for subdir in sorted(os.listdir(data_dir)):
        subpath = os.path.join(data_dir, subdir)
        if not os.path.isdir(subpath):
            continue
        for entry in sorted(os.listdir(subpath)):
            path = os.path.join(subpath, entry, "game_data.json")
            if os.path.isfile(path):
                if entry not in games:
                    games.append(entry)
                if limit and len(games) >= limit:
                    return games

    # Pass 3: 平铺 JSON（data_dir/game_xxx.json）
    for entry in sorted(os.listdir(data_dir)):
        if entry.endswith(".json") and entry.startswith("game_"):
            gid = entry.replace(".json", "")
            if gid not in games:
                games.append(gid)
            if limit and len(games) >= limit:
                return games

    return games


def _find_game_path(data_dir: str, game_id: str) -> Optional[str]:
    """在 data_dir（含子目录）中查找游戏 JSON 的完整路径。"""
    # 直连子目录
    direct = os.path.join(data_dir, game_id, "game_data.json")
    if os.path.isfile(direct):
        return direct
    # 平铺 JSON
    flat = os.path.join(data_dir, f"{game_id}.json")
    if os.path.isfile(flat):
        return flat
    # 日期子目录搜索
    for subdir in sorted(os.listdir(data_dir)):
        candidate = os.path.join(data_dir, subdir, game_id, "game_data.json")
        if os.path.isfile(candidate):
            return candidate
    return None


def load_game_data(game_id: str, data_dir: str,
                   osm_dir: str
                   ) -> Tuple[Optional[dict], Optional[list], Optional[GameGraph]]:
    """加载一局的完整原始记录及唯一 OSM v2 输出。"""
    game_path = _find_game_path(data_dir, game_id)
    if game_path is None:
        return None, None, None
    game = common.load_game(game_path)

    ot_path = os.path.join(osm_dir, game_id, f"{game_id}_O_t.jsonl")
    gt_path = os.path.join(osm_dir, game_id, f"{game_id}_G_t.json")
    if not os.path.exists(ot_path) or not os.path.exists(gt_path):
        return game, None, None

    O_t, G_t = load_osm_pair(ot_path, gt_path, require_full=True)
    return game, O_t, G_t


def osm_outputs_ready(osm_dir: str, game_id: str) -> bool:
    """Fast completeness check; load_game_data performs the full validation."""
    return output_set_ready(osm_dir, game_id)


# ═══════════════════════════════════════════════════════════
# Per-Game Pipeline
# ═══════════════════════════════════════════════════════════

def run_dhi_pipeline(game: dict, O_t: list, G_t: GameGraph,
                     api_key: str, *, evidence_mode="osm",
                     dhi_samples=1, dhi_temperature=0.0) -> dict:
    """Run the formal terminal DHI and build its GRC input snapshot."""
    started_at = time.perf_counter()
    context = common.public_game_context(game)
    truth = common.true_hypothesis(game)
    player_ids = tuple(context.player_ids)
    usage = {"api_calls": 0, "responses": 0}

    def record(event):
        if event.get("event") == "request":
            usage["api_calls"] += 1
        if event.get("event") == "response":
            usage["responses"] += 1
        for key, value in event.items():
            if key not in ("api_calls", "responses") and isinstance(
                    value, (int, float)):
                usage[key] = usage.get(key, 0) + value

    if evidence_mode == "osm":
        if O_t is None or G_t is None:
            raise ValueError("OSM evidence mode requires O_t and G_t")
        # Raw public evidence is the stable DHI backbone.  OSM is an
        # independent structured residual for GRC rather than a duplicated,
        # potentially distracting summary in the same LLM prompt.
        audit = score_raw_global_audit_pool(
            context, common.public_game_view(game), api_key,
            samples=dhi_samples, temperature=dhi_temperature,
            usage_callback=record)
        normalized = normalize_ledger(
            O_t, game_id=context.game_id, valid_player_ids=player_ids)
        graph = replay_graph(normalized, game)
        # Preserve hard public role confirmations from the already validated
        # stored projection.  Normalization changes speech acts, not mechanics.
        for player, state in G_t.players.items():
            if state.confirmed_role is not None:
                graph.players[player].confirmed_role = state.confirmed_role
        sequence_index = max(
            (row.sequence_index for row in normalized), default=0)
        semantic_relations = True
    elif evidence_mode == "raw":
        graph = common.mechanical_public_graph(game)
        audit = score_raw_global_audit_pool(
            context, common.public_game_view(game), api_key,
            samples=dhi_samples, temperature=dhi_temperature,
            usage_callback=record)
        sequence_index = max(0, graph.observation_count - 1)
        semantic_relations = False
    else:
        raise ValueError(f"unknown DHI evidence mode: {evidence_mode}")
    if audit is None:
        raise RuntimeError("global DHI audit returned an invalid response")
    roles = context.role_names
    labels = [roles.index(truth[player]) for player in player_ids]
    pool = audit["pool"]
    snapshot = build_snapshot(
        graph, player_ids, audit["beliefs"], context.role_count_map,
        ess=pool["ess"], pool_size=pool["n_parsed"],
        sequence_index=sequence_index, semantic_relations=semantic_relations,
        labels=labels,
        round_number=graph.current_round, role_names=roles,
        relation_names=context.spec.relations,
        role_count_options=context.role_count_option_maps)
    prediction = decode_constrained(
        snapshot.dhi_beliefs.detach().cpu().tolist(),
        player_ids, context.role_count_map,
        snapshot.confirmed_roles, roles=roles,
        role_count_options=context.role_count_option_maps)
    terminal = evaluate_terminal(
        prediction, truth, context.role_count_map, roles,
        context.spec.adversary_role, context.role_count_option_maps)
    probability = evaluate_probabilities(
        audit["beliefs"], truth, player_ids, roles=roles,
        adversary_role=context.spec.adversary_role)
    efficiency = compute_efficiency(
        time.perf_counter() - started_at, usage["api_calls"],
        {key: value for key, value in usage.items()
         if key not in ("api_calls", "responses")},
        _active_llm_pricing())
    return {
        "game_id": context.game_id,
        "game_type": context.game_type,
        "adversary_roles": context.spec.adversary_roles,
        "role_count_options": context.role_count_option_maps,
        "dhi_inference": ("terminal_global_audit_raw_first_osm_graph"
                          if evidence_mode == "osm" else
                          "terminal_global_audit_raw"),
        "player_ids": list(player_ids),
        "prediction": prediction,
        "terminal_metrics": terminal["terminal_metrics"],
        "role_metrics": terminal["role_metrics"],
        "probabilistic_metrics": probability,
        "efficiency": efficiency,
        "final_grc_snapshot": snapshot,
        "ground_truth": truth,
        "dhi_api_calls": usage["api_calls"],
        "dhi_diagnostics": {
            "inference": ("one_call_raw_audit_plus_osm_graph"
                          if evidence_mode == "osm" else
                          "one_call_global_audit_raw"),
            "evidence_mode": evidence_mode,
            "assignment_quota_valid": audit["assignment_quota_valid"],
            "format_repair_attempts": audit.get("format_repair_attempts", 0),
            "joint_proposal_weight": audit["joint_proposal_weight"],
            "imputed_players": audit["imputed_players"],
            "truncation": audit.get("truncation", {}),
            "audit_pool": pool,
            "api_usage": usage,
        },
    }


def result_from_cached_raw_snapshot(game: dict, snapshot, cache_source: str):
    """Validate and evaluate a raw-only DHI snapshot without OSM outputs."""
    context = common.public_game_context(game)
    truth = common.true_hypothesis(game)
    player_ids = tuple(context.player_ids)
    graph = common.mechanical_public_graph(game)
    roles = context.role_names
    expected_labels = [roles.index(truth[player]) for player in player_ids]
    if snapshot.game_id != context.game_id:
        raise ValueError("cached raw snapshot game_id mismatch")
    if tuple(snapshot.player_ids) != player_ids:
        raise ValueError("cached raw snapshot player order mismatch")
    expected_options = tuple(tuple(option.get(role, 0) for role in roles)
                             for option in context.role_count_option_maps)
    if tuple(snapshot.role_count_options or (snapshot.role_counts,)) != expected_options:
        raise ValueError("cached raw snapshot role quotas mismatch")
    if snapshot.labels is None or snapshot.labels.tolist() != expected_labels:
        raise ValueError("cached raw snapshot labels mismatch")
    if snapshot.observation_count != graph.observation_count:
        raise ValueError("cached raw snapshot mechanical count mismatch")
    beliefs = snapshot.dhi_beliefs.detach().cpu().tolist()
    prediction = decode_constrained(
        beliefs, player_ids, context.role_count_map, snapshot.confirmed_roles,
        roles=roles, role_count_options=context.role_count_option_maps)
    terminal = evaluate_terminal(
        prediction, truth, context.role_count_map, roles,
        context.spec.adversary_role, context.role_count_option_maps)
    return {
        "game_id": context.game_id,
        "game_type": context.game_type,
        "adversary_roles": context.spec.adversary_roles,
        "role_count_options": context.role_count_option_maps,
        "dhi_inference": "terminal_global_audit_raw_cached",
        "player_ids": list(player_ids),
        "prediction": prediction,
        "terminal_metrics": terminal["terminal_metrics"],
        "role_metrics": terminal["role_metrics"],
        "probabilistic_metrics": evaluate_probabilities(
            beliefs, truth, player_ids, roles=roles,
            adversary_role=context.spec.adversary_role),
        "efficiency": compute_efficiency(0.0, 0, {}, _active_llm_pricing()),
        "final_grc_snapshot": snapshot,
        "ground_truth": truth,
        "dhi_api_calls": 0,
        "dhi_diagnostics": {
            "inference": "validated_raw_snapshot_cache",
            "evidence_mode": "raw",
            "cache_source": os.path.abspath(cache_source),
            "api_usage": {"api_calls": 0, "cache_hits": 1},
        },
    }


def result_from_cached_snapshot(game: dict, O_t: list, G_t: GameGraph,
                                snapshot, cache_source: str) -> dict:
    """Reconstruct a validated DHI result without another LLM request."""
    context = common.public_game_context(game)
    truth = common.true_hypothesis(game)
    player_ids = tuple(context.player_ids)
    roles = context.role_names
    expected_labels = [roles.index(truth[player]) for player in player_ids]
    if snapshot.game_id != context.game_id:
        raise ValueError("cached snapshot game_id mismatch")
    if tuple(snapshot.player_ids) != player_ids:
        raise ValueError("cached snapshot player order mismatch")
    expected_options = tuple(tuple(option.get(role, 0) for role in roles)
                             for option in context.role_count_option_maps)
    if tuple(snapshot.role_count_options or (snapshot.role_counts,)) != expected_options:
        raise ValueError("cached snapshot role quotas mismatch")
    if snapshot.labels is None or snapshot.labels.tolist() != expected_labels:
        raise ValueError("cached snapshot labels mismatch current game truth")
    if snapshot.observation_count != G_t.observation_count:
        raise ValueError("cached snapshot observation count mismatch OSM")
    sequence_index = max((row.sequence_index for row in O_t), default=0)
    if snapshot.sequence_index != sequence_index:
        raise ValueError("cached snapshot sequence cut mismatch OSM")
    beliefs = snapshot.dhi_beliefs.detach().cpu().tolist()
    prediction = decode_constrained(
        beliefs, player_ids, context.role_count_map,
        snapshot.confirmed_roles, roles=roles,
        role_count_options=context.role_count_option_maps)
    terminal = evaluate_terminal(
        prediction, truth, context.role_count_map, roles,
        context.spec.adversary_role, context.role_count_option_maps)
    probability = evaluate_probabilities(
        beliefs, truth, player_ids, roles=roles,
        adversary_role=context.spec.adversary_role)
    return {
        "game_id": context.game_id,
        "game_type": context.game_type,
        "adversary_roles": context.spec.adversary_roles,
        "role_count_options": context.role_count_option_maps,
        "dhi_inference": "terminal_global_audit_cached",
        "player_ids": list(player_ids),
        "prediction": prediction,
        "terminal_metrics": terminal["terminal_metrics"],
        "role_metrics": terminal["role_metrics"],
        "probabilistic_metrics": probability,
        "efficiency": compute_efficiency(
            0.0, 0, {}, _active_llm_pricing()),
        "final_grc_snapshot": snapshot,
        "ground_truth": truth,
        "dhi_api_calls": 0,
        "dhi_diagnostics": {
            "inference": "validated_snapshot_cache",
            "cache_source": os.path.abspath(cache_source),
            "api_usage": {"api_calls": 0, "cache_hits": 1},
        },
    }


# ═══════════════════════════════════════════════════════════
# GRC Training + Evaluation
# ═══════════════════════════════════════════════════════════

def train_and_eval_grc(game_results: List[dict], *, folds=5,
                       seeds=(42, 43, 44), epochs=100, lr=1e-3,
                       hidden_dim=32, n_layers=2, dropout=.1,
                       smoothing=.05, checkpoint_dir=None,
                       forward_options=None, fold_game_ids=None,
                       selection_metric="ria", batch_size=16,
                       staged_osm=False) -> dict:
    """Train grouped GRC folds and evaluate held-out games."""
    games = {result["game_id"]: _grc_training_snapshots(result)
             for result in game_results if result.get("final_grc_snapshot")}
    runs = cross_validate_grc(
        games, folds=folds, seeds=seeds, checkpoint_dir=checkpoint_dir,
        epochs=epochs, lr=lr, hidden_dim=hidden_dim, n_layers=n_layers,
        dropout=dropout, smoothing=smoothing, fold_game_ids=fold_game_ids,
        forward_options=forward_options, selection_metric=selection_metric,
        batch_size=batch_size, staged_osm=staged_osm)
    summary = evaluate_grc_runs(
        runs, game_results, forward_options=forward_options)
    summary["runs"] = [{key: value for key, value in run.items()
                       if key != "model"} for run in runs]
    return summary


def evaluate_grc_runs(runs, game_results, *, forward_options=None):
    """Evaluate already-fitted grouped-CV runs under one graph intervention."""
    inference_options = dict(forward_options or {})
    by_id = {result["game_id"]: result for result in game_results}
    predictions = defaultdict(lambda: {"terminal": [], "gates": [],
                                       "seed_scores": []})
    for run in runs:
        model = run["model"]
        model.eval()
        with torch.no_grad():
            for gid in run["test_games"]:
                result = by_id[gid]
                terminal_output = model(result["final_grc_snapshot"],
                                        **inference_options)
                roles = result["final_grc_snapshot"].role_names
                role_counts = dict(zip(
                    roles, result["final_grc_snapshot"].role_counts))
                row = predictions[gid]
                row["terminal"].append(terminal_output.role_probabilities.cpu())
                row["gates"].append(float(terminal_output.correction_gate))
                row["seed_scores"].append({
                    "seed": run["seed"], "fold": run["fold"],
                    "ria": evaluate_terminal(
                        terminal_output.map_assignment, result["ground_truth"],
                        role_counts, roles,
                        result.get("adversary_roles"),
                        result.get("role_count_options"))[
                            "terminal_metrics"]["ria"],
                    "best_epoch": run["best_epoch"],
                })
    terminal, probabilities, details = [], [], []
    for gid in sorted(predictions):
        result = by_id[gid]
        row = predictions[gid]
        terminal_beliefs = torch.stack(row["terminal"]).mean(0)
        roles = result["final_grc_snapshot"].role_names
        role_counts = dict(zip(
            roles, result["final_grc_snapshot"].role_counts))
        assignment = decode_constrained(
            terminal_beliefs, result["player_ids"], role_counts,
            result["final_grc_snapshot"].confirmed_roles, roles=roles,
            role_count_options=result.get("role_count_options"))
        terminal_eval = evaluate_terminal(
            assignment, result["ground_truth"], role_counts, roles,
            result.get("adversary_roles"),
            result.get("role_count_options"))
        probability_eval = evaluate_probabilities(
            terminal_beliefs, result["ground_truth"], result["player_ids"],
            roles=roles, adversary_role=result.get("adversary_roles"))
        terminal.append(terminal_eval)
        probabilities.append(probability_eval)
        details.append({
            "game_id": gid,
            "n_seeds": len(row["terminal"]),
            "prediction": assignment,
            "role_probabilities": terminal_beliefs.tolist(),
            "terminal_metrics": terminal_eval["terminal_metrics"],
            "probabilistic_metrics": probability_eval,
            "correction_gate_mean": _mean(row["gates"]),
            "seed_runs": row["seed_scores"],
        })

    summary = aggregate_terminal_evaluations(terminal)
    summary["probabilistic_metrics"] = aggregate_probability_evaluations(
        probabilities)
    summary["seed_aggregation"] = "mean probabilities per game, then decode"
    summary["per_game"] = details
    return summary


def evaluate_probability_pool(corrected_summary, backbone_summary,
                              game_results, correction_weight):
    """Evaluate a bounded OSM correction over the identical GRC backbone."""
    corrected = {row["game_id"]: row
                 for row in corrected_summary["per_game"]}
    backbone = {row["game_id"]: row
                for row in backbone_summary["per_game"]}
    by_id = {row["game_id"]: row for row in game_results}
    if set(corrected) != set(backbone) or set(corrected) != set(by_id):
        raise ValueError("probability-pool inputs must cover identical games")
    terminal, probabilities, details = [], [], []
    for game_id in sorted(corrected):
        result = by_id[game_id]
        snapshot = result["final_grc_snapshot"]
        pooled = logarithmic_probability_pool(
            backbone[game_id]["role_probabilities"],
            corrected[game_id]["role_probabilities"], correction_weight)
        roles = snapshot.role_names
        role_counts = dict(zip(roles, snapshot.role_counts))
        assignment = decode_constrained(
            pooled, result["player_ids"], role_counts,
            snapshot.confirmed_roles, roles=roles,
            role_count_options=result.get("role_count_options"))
        terminal_row = evaluate_terminal(
            assignment, result["ground_truth"], role_counts, roles,
            result.get("adversary_roles"),
            result.get("role_count_options"))
        probability_row = evaluate_probabilities(
            pooled, result["ground_truth"], result["player_ids"],
            roles=roles, adversary_role=result.get("adversary_roles"))
        terminal.append(terminal_row)
        probabilities.append(probability_row)
        details.append({
            "game_id": game_id,
            "prediction": assignment,
            "role_probabilities": pooled,
            "terminal_metrics": terminal_row["terminal_metrics"],
            "probabilistic_metrics": probability_row,
            "osm_correction_weight": float(correction_weight),
            "fusion": "logarithmic_probability_pool",
        })
    summary = aggregate_terminal_evaluations(terminal)
    summary["probabilistic_metrics"] = aggregate_probability_evaluations(
        probabilities)
    summary["per_game"] = details
    summary["osm_correction_weight"] = float(correction_weight)
    summary["fusion"] = "logarithmic_probability_pool"
    return summary


def _grc_training_snapshots(result):
    """Use the terminal public state for the terminal-role training target."""
    final = result.get("final_grc_snapshot")
    return [final] if final is not None else []


def summarize_dhi_without_quota(game_results):
    """Evaluate independent per-player argmax without legal-role decoding."""
    evaluations, details = [], []
    for result in game_results:
        snapshot = result["final_grc_snapshot"]
        roles = snapshot.role_names
        assignment = {
            player: roles[int(snapshot.dhi_beliefs[index].argmax())]
            for index, player in enumerate(result["player_ids"])
        }
        role_counts = dict(zip(roles, snapshot.role_counts))
        terminal = evaluate_terminal(
            assignment, result["ground_truth"], role_counts, roles,
            result.get("adversary_roles"),
            result.get("role_count_options"))
        evaluations.append(terminal)
        details.append({
            "game_id": result["game_id"], "prediction": assignment,
            "terminal_metrics": terminal["terminal_metrics"],
            "role_metrics": terminal["role_metrics"],
            "probabilistic_metrics": result["probabilistic_metrics"],
        })
    summary = aggregate_terminal_evaluations(evaluations)
    summary["probabilistic_metrics"] = aggregate_probability_evaluations(
        [result["probabilistic_metrics"] for result in game_results])
    summary["per_game"] = details
    summary["decoder"] = "independent_argmax_without_role_quota"
    return summary


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="CABAL Full Experiment Runner")
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--osm-dir", default=DEFAULT_OSM_OUTPUT)
    parser.add_argument("--output", default=None)
    parser.add_argument("--games", type=int, default=11)
    parser.add_argument("--workers", type=int, default=DEFAULT_API_WORKERS,
                        help="实际API并发数（默认32，硬上限500）")
    parser.add_argument("--skip-osm", action="store_true")
    parser.add_argument(
        "--osm-efficiency-from", default=None,
        help="copy measured OSM usage from a prior result while replaying "
             "DHI/baselines offline; the source hash is recorded")
    parser.add_argument("--dhi-evidence", choices=("osm", "raw"),
                        default="osm",
                        help="DHI证据：正式OSM双表示或no-OSM原始公开记录")
    parser.add_argument("--dhi-samples", type=int, default=1,
                        help="终局审计采样数；1 为原贪心单样本")
    parser.add_argument("--dhi-temperature", type=float, default=0.0,
                        help="审计采样温度；--dhi-samples>1 时必须为正")
    parser.add_argument("--train-grc", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="GRC 学习率（默认 1e-3）")
    parser.add_argument("--seeds", type=int, default=3,
                        help="GRC 重复训练次数（默认 3）")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--split-manifest", default=None,
                        help="固定的游戏级交叉验证fold JSON")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--baseline", default=None,
                        help="运行baseline；可用逗号选择多个方法，或使用all")
    parser.add_argument("--ablation", default=None,
                        help="运行主消融: dhi_only, dhi_without_quota, "
                             "grc_without_relations, grc_edge_shuffle, "
                             "grc_without_dhi, all")
    parser.add_argument("--ablation-only", action="store_true",
                        help="只训练所选消融，不重复训练完整GRC")
    parser.add_argument("--api-cache-dir", default=None)
    parser.add_argument("--offline", action="store_true",
                        help="只允许命中API缓存，缺失时立即失败")
    parser.add_argument("--max-api-calls", type=int, default=None)
    parser.add_argument("--max-cost-cny", type=float, default=None)
    parser.add_argument("--llm-provider", choices=("deepseek", "ollama"),
                        default="deepseek")
    parser.add_argument("--llm-url", default=None,
                        help="LLM接口地址；Ollama默认本机/api/chat")
    parser.add_argument("--llm-model", default=None,
                        help="覆盖各模块默认模型")
    # GRC 架构超参数
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--n-layers", type=int, default=2,
                        help="GRC 关系消息层数（默认 2）")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="GRC dropout 率（默认 0.1）")
    parser.add_argument("--grc-smoothing", type=float, default=0.05)
    parser.add_argument("--grc-selection-metric", choices=("ria", "loss"),
                        default="ria",
                        help="验证折检查点选择指标（默认主指标RIA）")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--grc-cache-dir", default=None,
                        help="保存终局GRC张量；以后训练无需重跑DHI")
    parser.add_argument(
        "--load-grc-cache-dir", action="append", default=[],
        help="读取已有终局GRC快照；可重复指定，命中游戏不再调用DHI")
    args = parser.parse_args()

    if not 1 <= args.workers <= MAX_API_CONCURRENCY:
        parser.error(f"--workers must be in [1, {MAX_API_CONCURRENCY}]")
    if args.ablation_only and not args.ablation:
        parser.error("--ablation-only requires --ablation")
    if args.dhi_samples < 1:
        parser.error("--dhi-samples must be at least 1")
    if args.dhi_samples > 1 and args.dhi_temperature <= 0:
        parser.error("--dhi-samples > 1 requires a positive --dhi-temperature")
    baseline_methods = []
    if args.baseline:
        baseline_methods = (list(BASELINE_MAP) if args.baseline == "all" else
                            [name.strip() for name in args.baseline.split(",")
                             if name.strip()])
        unknown = [name for name in baseline_methods if name not in BASELINE_MAP]
        if unknown:
            parser.error(
                f"unknown baseline: {', '.join(unknown)}; choices are "
                f"{', '.join(BASELINE_MAP)}, or all")
    if args.ablation and args.ablation != "all":
        valid_ablations = dict(AblationConfig.main_suite())
        unknown = [name.strip() for name in args.ablation.split(",")
                   if name.strip() not in valid_ablations]
        if unknown:
            parser.error(
                f"unknown ablation: {', '.join(unknown)}; choices are "
                "dhi_only, dhi_without_quota, grc_without_relations, "
                "grc_edge_shuffle, grc_without_dhi, or all")
    configure_runtime(cache_dir=args.api_cache_dir,
                      max_api_calls=args.max_api_calls,
                      max_cost_cny=args.max_cost_cny,
                      offline=args.offline, provider=args.llm_provider,
                      api_url=args.llm_url, model=args.llm_model)

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if (args.llm_provider == "deepseek" and not api_key
            and not args.offline):
        print("ERROR: DEEPSEEK_API_KEY required")
        sys.exit(1)
    api_key = api_key or ("ollama" if args.llm_provider == "ollama"
                          else "offline-cache")

    fold_game_ids = None
    if args.split_manifest:
        with open(args.split_manifest, encoding="utf-8") as stream:
            fold_game_ids = json.load(stream)["folds"]
        game_ids = [gid for fold in fold_game_ids for gid in fold]
        available = set(find_games(args.data_dir))
        missing = sorted(set(game_ids) - available)
        if missing:
            parser.error(f"split manifest games missing from data-dir: {missing}")
    else:
        game_ids = find_games(args.data_dir, args.games)
    selected_types = set()
    for game_id in game_ids:
        path = _find_game_path(args.data_dir, game_id)
        if path:
            selected_types.add(common.load_game(path).get("game_type", "werewolf"))
    if len(selected_types) > 1:
        parser.error("one runner invocation must use a single game_type")
    print(f"Found {len(game_ids)} games")

    # ── Step 1: OSM（可选）──
    n_osm_workers = min(getattr(args, 'workers', 4), MAX_API_CONCURRENCY)
    osm_efficiency = None
    if not args.skip_osm and args.dhi_evidence == "osm":
        need_osm = []
        for gid in game_ids:
            if not osm_outputs_ready(args.osm_dir, gid):
                need_osm.append(gid)
        if need_osm:
            osm_started = time.perf_counter()
            print(f"Running OSM on {len(need_osm)} games ({n_osm_workers} workers)...")

            pb_osm = ProgressBar(len(need_osm), desc="OSM", width=20)
            osm_usages = []
            with ThreadPoolExecutor(
                    max_workers=min(args.workers, max(1, len(need_osm) * 5))) as speech_executor:
                with ThreadPoolExecutor(max_workers=n_osm_workers) as osm_executor:
                    def _run_osm_with_shared_pool(gid):
                        usage = {}
                        usage_lock = threading.Lock()

                        def record(values):
                            with usage_lock:
                                for key, value in values.items():
                                    if isinstance(value, (int, float)):
                                        usage[key] = usage.get(key, 0) + value
                        gpath = _find_game_path(args.data_dir, gid)
                        out = os.path.join(args.osm_dir, gid)
                        process_game(gpath, api_key=api_key, output_dir=out,
                                     speech_executor=speech_executor,
                                     usage_callback=record)
                        return gid, usage
                    futures = {osm_executor.submit(_run_osm_with_shared_pool, gid): gid
                               for gid in need_osm}
                    for future in as_completed(futures):
                        try:
                            _, usage = future.result()
                            osm_usages.append(usage)
                        except Exception as e:
                            gid = futures[future]
                            print(f"\n  [OSM] {gid} ERROR: {e}")
                        pb_osm.update(1)
            pb_osm.close()
            combined = {}
            for usage in osm_usages:
                for key, value in usage.items():
                    combined[key] = combined.get(key, 0) + value
            osm_efficiency = compute_efficiency(
                time.perf_counter() - osm_started,
                combined.pop("api_calls", 0), combined,
                _active_llm_pricing())
        else:
            print("OSM: all games already processed")
    elif args.osm_efficiency_from:
        with open(args.osm_efficiency_from, encoding="utf-8") as stream:
            prior = json.load(stream)
        osm_efficiency = prior.get("osm_efficiency")
        if not isinstance(osm_efficiency, dict):
            raise ValueError("--osm-efficiency-from lacks osm_efficiency")

    # ── Step 2: DHI per game（优先复用已验证快照）──
    n_workers = min(getattr(args, 'workers', 4), MAX_API_CONCURRENCY)
    cached_snapshots = {}
    cached_sources = {}
    for cache_dir in args.load_grc_cache_dir:
        loaded = load_snapshot_cache(cache_dir)
        for gid, snapshots in loaded.items():
            if gid not in game_ids:
                continue
            if gid in cached_snapshots:
                raise ValueError(
                    f"duplicate cached snapshot for {gid}: "
                    f"{cached_sources[gid]} and {cache_dir}")
            if len(snapshots) != 1:
                raise ValueError(
                    f"terminal experiment requires one snapshot for {gid}")
            cached_snapshots[gid] = snapshots[0]
            cached_sources[gid] = cache_dir
    print(f"\nRunning terminal DHI on {len(game_ids)} games "
          f"({n_workers} workers; {len(cached_snapshots)} snapshot hits)...")

    # Terminal DHI issues one request per game.
    game_executor = ThreadPoolExecutor(
        max_workers=min(n_workers, max(1, len(game_ids))))
    try:
        game_results = []
        pipeline_errors = []

        def _run_one_game(gid):
            """Run the DHI pipeline for one game."""
            if args.dhi_evidence == "raw":
                path = _find_game_path(args.data_dir, gid)
                if path is None:
                    return None
                game, O_t, G_t = common.load_game(path), None, None
            else:
                game, O_t, G_t = load_game_data(
                    gid, args.data_dir, args.osm_dir)
                if game is None or O_t is None:
                    return None
            if gid in cached_snapshots:
                if args.dhi_evidence == "raw":
                    return result_from_cached_raw_snapshot(
                        game, cached_snapshots[gid], cached_sources[gid])
                return result_from_cached_snapshot(
                    game, O_t, G_t, cached_snapshots[gid],
                    cached_sources[gid])
            return run_dhi_pipeline(
                game, O_t, G_t, api_key, evidence_mode=args.dhi_evidence,
                dhi_samples=args.dhi_samples,
                dhi_temperature=args.dhi_temperature)

        futures = {game_executor.submit(_run_one_game, gid): gid for gid in game_ids}
        pb_bdg = ProgressBar(len(game_ids), desc="DHI", width=20)
        for future in as_completed(futures):
            gid = futures[future]
            try:
                result = future.result()
            except Exception as e:
                print(f"\n  [{gid}] ERROR: {e}")
                pipeline_errors.append((gid, f"{type(e).__name__}: {e}"))
                result = None
            if result is None:
                continue
            game_results.append(result)
            ria_h = result["terminal_metrics"].get("ria", float("nan"))
            pb_bdg.update(1, info=f"final RIA={ria_h:.2%}")
        pb_bdg.close()
        if pipeline_errors or len(game_results) != len(game_ids):
            missing = sorted(set(game_ids) - {
                result["game_id"] for result in game_results})
            raise RuntimeError(
                f"DHI must succeed on the fixed game set; missing={missing}, "
                f"errors={pipeline_errors}")

    finally:
        game_executor.shutdown(wait=True)

    game_results.sort(key=lambda r: game_ids.index(r["game_id"]))
    if args.grc_cache_dir:
        save_snapshot_cache(
            args.grc_cache_dir,
            {result["game_id"]: _grc_training_snapshots(result)
             for result in game_results})

    # ── DHI summary ──
    dhi_evaluations = [{"terminal_metrics": r["terminal_metrics"],
                        "role_metrics": r["role_metrics"]}
                       for r in game_results if r.get("terminal_metrics")]
    dhi_summary = aggregate_terminal_evaluations(dhi_evaluations)
    if dhi_summary:
        dhi_summary["probabilistic_metrics"] = aggregate_probability_evaluations(
            [r["probabilistic_metrics"] for r in game_results])
        dhi_summary["efficiency"] = {
            "elapsed_seconds_mean": _mean([
                r["efficiency"]["elapsed_seconds"] for r in game_results]),
            "api_calls_mean": _mean([
                r["efficiency"]["api_calls"] for r in game_results]),
            "estimated_cost_cny_mean": _mean([
                r["efficiency"]["estimated_cost_cny"] for r in game_results
                if r["efficiency"]["estimated_cost_cny"] is not None]),
        }
    cabal_summary = None
    print("\nTerminal DHI RIA: "
          f"{dhi_summary['terminal_metrics']['ria']:.2%}")

    # ── Step 3: Baselines（可选）──
    baseline_results = {}
    if baseline_methods:
        methods = baseline_methods
        print(f"\n--- Baselines: {', '.join(methods)} ---")

        # 构建全部任务列表: (method, mode_label, filter_fn, game_result)
        # DHI有结果时复用其游戏列表，否则直接使用game_ids。
        baseline_games = game_results if game_results else [
            {"game_id": gid} for gid in game_ids
        ]

        tasks = []
        for method in methods:
            for bg in baseline_games:
                tasks.append((method, "full", bg))

        def _run_one_baseline(task):
            started_at = time.perf_counter()
            begin_usage_scope()
            try:
                method, mode_label, bg = task
                gid = bg["game_id"]
                game, O_t, G_t = load_game_data(
                    gid, args.data_dir, args.osm_dir)
                if game is None:
                    return None
                # Baselines receive the original public utterances directly;
                # they neither depend on nor consume OSM semantic acts.
                speeches = common.extract_public_evidence(game)
                h_true = common.true_hypothesis(game)
                player_ids = sorted(h_true.keys())
                # Native probability methods return their beliefs through the
                # same call. Hard-only methods remain N/A.
                baseline_error = None
                try:
                    result = run_baseline(
                        method, common.public_game_view(game), speeches, api_key,
                        return_beliefs=True)
                except Exception as exc:
                    baseline_error = f"{type(exc).__name__}: {exc}"
                    failure_diagnostics = getattr(exc, "diagnostics", {})
                    result = {"predictions": {}, "beliefs": {},
                              "diagnostics": {
                                  "failure": baseline_error,
                                  **failure_diagnostics}}
            finally:
                api_usage = end_usage_scope()
            preds = result["predictions"]
            context = common.public_game_context(game)
            unified = evaluate_terminal(
                preds, h_true, context.role_count_map, context.role_names,
                context.spec.adversary_role, context.role_count_option_maps)
            probability = evaluate_probabilities(
                result.get("beliefs") or None, h_true, player_ids,
                roles=context.role_names,
                adversary_role=context.spec.adversary_role)
            entry = {"method": method, "mode": mode_label, "game_id": gid,
                     "status": "failed" if baseline_error else "success",
                     "error": baseline_error,
                     "prediction": preds,
                     **unified, "probabilistic_metrics": probability,
                     "method_diagnostics": result.get("diagnostics", {}),
                     "efficiency": compute_efficiency(
                         time.perf_counter() - started_at,
                         api_usage.pop("api_calls", 0), api_usage,
                         _active_llm_pricing())}
            return entry

        # 并行执行所有 baseline 任务
        with ThreadPoolExecutor(
                max_workers=min(MAX_API_CONCURRENCY, max(1, n_workers))) as bl_executor:
            bl_futures = {bl_executor.submit(_run_one_baseline, t): t for t in tasks}
            for future in as_completed(bl_futures):
                try:
                    entry = future.result()
                except Exception as e:
                    raise RuntimeError(
                        f"baseline harness failed for {bl_futures[future]}") from e
                if entry is None:
                    continue
                if not args.quiet:
                    tm = entry["terminal_metrics"]
                    extra = ""
                    pm = entry["probabilistic_metrics"]
                    if pm.get("available"):
                        extra = f" NLL={pm['nll']:.3f} AUC={pm['wolf_auroc']:.2f}"
                    print(f"  [{entry['game_id']}] {entry['method']}: "
                          f"RIA={tm['ria']:.2%} F1={tm['macro_f1']:.2%}{extra}")

        # 按 method+mode 汇总
        grouped = defaultdict(list)
        for future in bl_futures:
            e = future.result()
            if e:
                grouped[(e["method"], e["mode"])].append(e)

        for (method, mode_label), entries in grouped.items():
            key = method
            successful = [e for e in entries if e.get("status") != "failed"]
            # Harness/API/cache failures are missing results, not incorrect
            # role predictions. Report their coverage separately and never
            # fold them into method quality or paired significance tests.
            result = aggregate_terminal_evaluations(successful)
            result["attempted_games"] = len(entries)
            result["successful_games"] = len(successful)
            result["success_rate"] = len(successful) / len(entries) if entries else 0.0
            result["failures"] = [e for e in entries if e.get("status") == "failed"]
            result["probabilistic_metrics"] = aggregate_probability_evaluations(
                [e["probabilistic_metrics"] for e in successful])
            result["probabilistic_metrics"]["coverage"] = (
                result["probabilistic_metrics"].get("n_games", 0) / len(entries)
                if entries else 0.0)
            result["efficiency"] = {
                "elapsed_seconds_mean": _mean([
                    e["efficiency"]["elapsed_seconds"] for e in entries]),
                "api_calls_mean": _mean([
                    e["efficiency"]["api_calls"] for e in entries]),
                "prompt_tokens_mean": _mean([
                    e["efficiency"]["prompt_tokens"] for e in entries]),
                "completion_tokens_mean": _mean([
                    e["efficiency"]["completion_tokens"] for e in entries]),
                "estimated_cost_cny_mean": _mean([
                    e["efficiency"]["estimated_cost_cny"] for e in entries]),
            }
            result["per_game"] = entries
            baseline_results[key] = result

        # Only compare against DHI when no full CABAL result will be built.
        # With --train-grc, the formal comparison is performed after GRC.
        if not args.train_grc or args.ablation_only:
            dhi_by_game = {r["game_id"]: r["terminal_metrics"]
                           for r in game_results if r.get("terminal_metrics")}
            compared = []
            for method in methods:
                result = baseline_results.get(method)
                if not result:
                    continue
                common_entries = [e for e in result["per_game"]
                                  if e["status"] == "success" and
                                  e["game_id"] in dhi_by_game]
                if not common_entries:
                    continue
                result["statistical_comparison"] = {}
                for metric in ("ria", "macro_f1", "wolf_f1"):
                    reference = [dhi_by_game[e["game_id"]][metric]
                                 for e in common_entries]
                    baseline = [e["terminal_metrics"][metric]
                                for e in common_entries]
                    comparison = {
                        "reference": "DHI-only",
                        "bootstrap": paired_bootstrap_ci(reference, baseline),
                        "permutation": paired_permutation_test(
                            reference, baseline),
                    }
                    result["statistical_comparison"][metric] = comparison
                    compared.append(comparison)
            if compared:
                corrected = holm_correction([
                    item["permutation"]["p_value"] for item in compared])
                for comparison, correction in zip(compared, corrected):
                    comparison["holm"] = correction

    # ── Step 4: Ablations（可选）──
    ablation_results = {}
    if args.ablation:
        if args.ablation == "all":
            ablation_configs = AblationConfig.main_suite()
        else:
            # 支持逗号分隔的多个消融项
            names = [n.strip() for n in args.ablation.split(",")]
            all_abl = dict(AblationConfig.main_suite())
            ablation_configs = [(n, all_abl.get(n)) for n in names]
            unknown = [name for name, cfg in ablation_configs if cfg is None]
            if unknown:
                parser.error(
                    f"unknown ablation: {', '.join(unknown)}; "
                    "choices are dhi_only, dhi_without_quota, "
                    "grc_without_relations, grc_edge_shuffle, "
                    "grc_without_dhi, or all")

        if ablation_configs:
            print(f"\n--- Ablations: {len(ablation_configs)} configs × {len(game_results)} games ---")
            for name, cfg in ablation_configs:
                if not args.quiet:
                    print(f"\n  {cfg.label}:")
                if cfg.dhi_only:
                    summary = dict(dhi_summary)
                    summary["per_game"] = [{
                        "game_id": row["game_id"],
                        "terminal_metrics": row["terminal_metrics"],
                        "probabilistic_metrics": row["probabilistic_metrics"],
                    } for row in game_results]
                elif cfg.dhi_without_quota:
                    summary = summarize_dhi_without_quota(game_results)
                else:
                    summary = train_and_eval_grc(
                        game_results, folds=args.folds,
                        seeds=tuple(range(args.base_seed,
                                          args.base_seed + args.seeds)),
                        epochs=args.epochs, lr=args.lr,
                        hidden_dim=args.hidden_dim, n_layers=args.n_layers,
                        dropout=args.dropout, smoothing=args.grc_smoothing,
                        fold_game_ids=fold_game_ids,
                        selection_metric=args.grc_selection_metric,
                        forward_options={
                            "without_relations": cfg.grc_without_relations,
                            "shuffle_relations_seed": (
                                2027 if cfg.grc_edge_shuffle else None),
                            "without_dhi": cfg.grc_without_dhi})
                summary["reused_full_dhi"] = True
                ablation_results[name] = summary
                print(f"    aggregate RIA: "
                      f"{summary['terminal_metrics']['ria']:.2%}")

    # ── Step 5: grouped GRC training ──
    grc_result = None
    if args.train_grc and not args.ablation_only:
        if len(game_results) < args.folds:
            raise ValueError("GRC training requires at least one game per fold")
        checkpoint_dir = args.checkpoint_dir
        if args.save_model and checkpoint_dir is None:
            checkpoint_dir = os.path.join(args.output or PROJECT_ROOT,
                                          "grc_checkpoints")
        print(f"\n--- GRC {args.folds}-fold training ({args.seeds} seeds) ---")
        grc_result = train_and_eval_grc(
            game_results, folds=args.folds,
            seeds=tuple(range(args.base_seed, args.base_seed + args.seeds)),
            epochs=args.epochs, lr=args.lr, hidden_dim=args.hidden_dim,
            n_layers=args.n_layers, dropout=args.dropout,
            smoothing=args.grc_smoothing, checkpoint_dir=checkpoint_dir,
            fold_game_ids=fold_game_ids,
            selection_metric=args.grc_selection_metric)
        print("GRC terminal RIA: "
              f"{grc_result['terminal_metrics']['ria']:.2%}")
        # GRC is the terminal CABAL prediction; DHI remains a module baseline.
        cabal_summary = grc_result
        grc_by_game = {entry["game_id"]: entry["terminal_metrics"]
                       for entry in cabal_summary["per_game"]}
        compared = []
        for method, result in baseline_results.items():
            common_entries = [entry for entry in result.get("per_game", [])
                              if entry.get("status") == "success"
                              and entry["game_id"] in grc_by_game]
            if not common_entries:
                continue
            result["statistical_comparison"] = {}
            for metric in ("ria", "macro_f1", "wolf_f1"):
                reference = [grc_by_game[e["game_id"]][metric]
                             for e in common_entries]
                baseline = [e["terminal_metrics"][metric]
                            for e in common_entries]
                comparison = {
                    "reference": "CABAL",
                    "bootstrap": paired_bootstrap_ci(reference, baseline),
                    "permutation": paired_permutation_test(reference, baseline),
                }
                result["statistical_comparison"][metric] = comparison
                compared.append((comparison, metric))
        if compared:
            corrected = holm_correction([
                comparison["permutation"]["p_value"]
                for comparison, _ in compared])
            for (comparison, _), correction in zip(compared, corrected):
                comparison["holm"] = correction

    # ── Output ──
    if args.output:
        os.makedirs(args.output, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = {
            "timestamp": ts,
            "result_schema_version": 3,
            "purpose": "development_only" if len(game_results) <= 28 else "experiment",
            "source_provenance": compact_provenance(
                source_provenance(PROJECT_ROOT)),
            "config": {
                "git_commit": _git_revision(),
                "game_ids": [result["game_id"] for result in game_results],
                "n_games": len(game_results),
                "cabal_pipeline": "OSM+DHI+GRC",
                "dhi_inference": f"one_call_terminal_global_audit_{args.dhi_evidence}",
                "dhi_samples": args.dhi_samples,
                "dhi_temperature": args.dhi_temperature,
                "train_grc": args.train_grc,
                "epochs": args.epochs,
                "seeds": args.seeds,
                "folds": args.folds,
                "baseline": args.baseline,
                "ablation": args.ablation,
                "grc_hidden_dim": args.hidden_dim,
                "grc_layers": args.n_layers,
                "grc_smoothing": args.grc_smoothing,
                "grc_selection_metric": args.grc_selection_metric,
                "grc_training_scope": "terminal_snapshot_only",
                "loaded_grc_cache_dirs": [os.path.abspath(path)
                                          for path in args.load_grc_cache_dir],
                "loaded_grc_cache_hits": len(cached_snapshots),
                "api_runtime": runtime_diagnostics(),
                "osm_efficiency_source": ({
                    "path": os.path.abspath(args.osm_efficiency_from),
                    "sha256": _sha256(args.osm_efficiency_from),
                } if args.osm_efficiency_from else None),
            },
            "cabal_results": cabal_summary,
            "dhi_results": dhi_summary,
            "osm_efficiency": osm_efficiency,
            "game_results": [
                {k: v for k, v in r.items()
                 if k not in ("G_t", "final_grc_snapshot", "ground_truth")}
                for r in game_results
            ],
        }
        if baseline_results:
            out["baseline_results"] = baseline_results
        if ablation_results:
            out["ablation_results"] = ablation_results
        path = os.path.join(args.output, f"experiment_{ts}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved: {path}")


def _mean(vals):
    if not vals: return float("nan")
    return sum(vals) / len(vals)


def _git_revision():
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
            check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None

if __name__ == "__main__":
    main()
