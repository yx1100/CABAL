"""
OSM — Observation Structuring Module（观测结构化模块）

CABAL Module 1。将原始 game_data.json 转为：
  O_t: 无损、可追溯的公开证据账本
  G_t: 从 O_t 确定性投影的紧凑状态/关系图

设计原则："只记录，不判断"；G_t 不复制证据正文，也不包含真实身份。

用法：
  from relational_grounding import process_game, process_games

  # 单局处理
  O_t, G_t = process_game("path/to/game_data.json", api_key="sk-...")

  # 批量处理
  process_games("data/werewolf_records/", api_key="sk-...",
                output_dir="data/relational_grounding", limit=10)
"""

from .observation_models import Observation, PlayerState, Interaction, GameGraph
from .grounding_pipeline import process_game, process_games, replay_graph, snapshot_at
from .observation_evidence import speech_evidence, death_events
from .validate_grounding import load_osm_pair, output_set_ready
from .normalize_observations import (infer_speech_result, normalize_ledger,
                            normalize_speech_observations)

__all__ = [
    "Observation", "PlayerState", "Interaction", "GameGraph",
    "process_game", "process_games",
    "replay_graph", "snapshot_at",
    "speech_evidence", "death_events",
    "load_osm_pair", "output_set_ready",
    "infer_speech_result", "normalize_ledger",
    "normalize_speech_observations",
]
