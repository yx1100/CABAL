"""Strict loading and integrity validation for OSM schema v2 outputs."""

import json
from typing import List, Tuple

from .observation_models import Observation, GameGraph
from .relation_graph import init_graph, update_graph


def load_osm_pair(ot_path: str, gt_path: str,
                  require_full: bool = True) -> Tuple[List[Observation], GameGraph]:
    observations = []
    with open(ot_path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            try:
                observations.append(Observation.from_dict(json.loads(line)))
            except Exception as exc:
                raise ValueError(f"{ot_path}:{line_number}: 无效 OSM v2 Observation") from exc

    with open(gt_path, encoding="utf-8") as f:
        graph = GameGraph.from_dict(json.load(f))

    if not graph.complete:
        raise ValueError("G_t 未标记为完整输出")
    if require_full and graph.generation_mode != "full":
        raise ValueError("G_t 不是 full 模式输出")
    if len(observations) != graph.observation_count:
        raise ValueError("O_t 与 G_t observation_count 不一致")
    if [o.sequence_index for o in observations] != list(range(len(observations))):
        raise ValueError("O_t sequence_index 不连续")
    ids = [o.observation_id for o in observations]
    if len(ids) != len(set(ids)):
        raise ValueError("O_t observation_id 不唯一")
    last_id = observations[-1].observation_id if observations else None
    if last_id != graph.last_observation_id:
        raise ValueError("O_t 与 G_t last_observation_id 不一致")
    id_set = set(ids)
    if any(edge.observation_id not in id_set for edge in graph.edges):
        raise ValueError("G_t 存在无法回查 O_t 的边")

    speech_groups = {}
    for obs in observations:
        if obs.speech_id is not None:
            speech_groups.setdefault(obs.speech_id, []).append(obs)
    for speech_id, acts in speech_groups.items():
        positions = [obs.sequence_index for obs in acts]
        if positions != list(range(min(positions), max(positions) + 1)):
            raise ValueError(f"{speech_id}: 同一发言的语义动作不连续")
        if sum(obs.raw_text is not None for obs in acts) != 1:
            raise ValueError(f"{speech_id}: 原始发言必须且只能保存一次")
        if [obs.act_index for obs in acts] != list(range(len(acts))):
            raise ValueError(f"{speech_id}: act_index 不连续")

    public_game = {
        "game_id": graph.game_id,
        "config": {"players": [{"id": pid} for pid in sorted(graph.players)]},
    }
    replayed = init_graph(public_game)
    for index, observation in enumerate(observations):
        update_graph(replayed, observation, index)
    projection_matches = (
        replayed.observation_count == graph.observation_count
        and replayed.last_observation_id == graph.last_observation_id
        and replayed.current_round == graph.current_round
        and {pid: state.to_dict() for pid, state in replayed.players.items()}
        == {pid: state.to_dict() for pid, state in graph.players.items()}
        and [edge.to_dict() for edge in replayed.edges]
        == [edge.to_dict() for edge in graph.edges]
    )
    if not projection_matches:
        raise ValueError("G_t 与 O_t 确定性重放结果不一致")

    return observations, graph


def output_set_ready(osm_dir: str, game_id: str,
                     require_full: bool = True) -> bool:
    import os
    base = os.path.join(osm_dir, game_id, game_id)
    try:
        load_osm_pair(f"{base}_O_t.jsonl", f"{base}_G_t.json",
                      require_full=require_full)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return False
    return True
