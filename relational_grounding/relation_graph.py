"""Project the O_t evidence ledger into the compact G_t graph state.

The projection is deterministic and replayable.  G_t stores derived counters,
current state and typed relations; evidence text remains exclusively in O_t.
"""

from typing import Optional
from .observation_models import Observation, PlayerState, Interaction, GameGraph

DEATH_RESULTS = frozenset({
    "elimination", "werewolf_kill", "witch_poison", "hunter_shoot",
    "public_death", "werewolf_suicide", "mafia_kill",
})


def init_graph(game: dict) -> GameGraph:
    players = {
        p["id"]: PlayerState(player_id=p["id"])
        for p in game["config"]["players"]
    }
    return GameGraph(game_id=game.get("game_id", ""), players=players)


def update_graph(graph: GameGraph, obs: Observation, obs_idx: int) -> None:
    """Apply one observation. Calling in O_t order reconstructs the same G_t."""
    graph.observation_count = obs_idx + 1
    graph.last_observation_id = obs.observation_id or None
    graph.current_round = max(graph.current_round, obs.round)

    agent_id = obs.speaker_id
    target_id = obs.target
    if agent_id is not None:
        _ensure_player(graph, agent_id)
        _update_speech_activity(graph.players[agent_id], obs)

    if obs.action == "system_event":
        _handle_system_event(graph, obs)
    elif obs.action == "role_claim":
        _handle_role_claim(graph, agent_id, obs)
    elif obs.action == "check_result":
        _handle_relation(graph, agent_id, target_id, "check_declare", obs, obs_idx)
    elif obs.action == "accusation":
        _handle_relation(graph, agent_id, target_id, "accusation", obs, obs_idx)
    elif obs.action == "defense":
        # Self-defence uses self as target; defending another player preserves
        # the explicit target emitted by OSM.
        _handle_relation(graph, agent_id, target_id or agent_id,
                         "defense", obs, obs_idx)
    elif obs.action == "vote":
        _handle_relation(graph, agent_id, target_id, "vote", obs, obs_idx)
    elif obs.action == "vote_intention":
        _handle_relation(graph, agent_id, target_id, "vote_intention", obs, obs_idx)
    elif obs.action in ("team_proposal", "team_approve", "team_reject",
                        "quest_team", "quest_success_team",
                        "quest_failure_team"):
        _handle_relation(graph, agent_id, target_id, obs.action, obs, obs_idx)
    elif obs.action == "role_reveal":
        _handle_role_reveal(graph, obs)


def _update_speech_activity(ps: PlayerState, obs: Observation) -> None:
    if not obs.is_speech_evidence:
        return
    speech_key = obs.speech_id
    if speech_key not in ps._seen_speech_ids:
        ps._seen_speech_ids.add(speech_key)
        ps.speech_count += 1
    if obs.tag == "Inference":
        ps.inference_count += 1
    elif obs.tag == "Emotional":
        ps.emotional_count += 1


def _parse_role(content: str) -> Optional[str]:
    # Keep legacy replay byte-compatible with saved schema-v2 G_t files.
    # Newly generated/normalized observations carry an explicit result.
    for role_cn, role_en in (
        ("预言家", "seer"), ("女巫", "witch"), ("猎人", "hunter"),
        ("平民", "villager"), ("狼人", "werewolf"),
    ):
        if role_cn in content:
            return role_en
    return None


def _handle_role_reveal(graph: GameGraph, obs: Observation) -> None:
    prefix = "confirmed_role:"
    if obs.target is None or not str(obs.result or "").startswith(prefix):
        return
    _ensure_player(graph, obs.target)
    graph.players[obs.target].confirmed_role = str(obs.result)[len(prefix):]


def _ensure_player(graph: GameGraph, pid: Optional[int]) -> None:
    if pid is not None and pid not in graph.players:
        graph.players[pid] = PlayerState(player_id=pid)


def _handle_system_event(graph: GameGraph, obs: Observation) -> None:
    if obs.result not in DEATH_RESULTS or obs.target is None:
        return
    _ensure_player(graph, obs.target)
    if obs.result == "werewolf_suicide":
        graph.players[obs.target].confirmed_role = "werewolf"
    elif obs.result == "hunter_shoot" and obs.speaker_id is not None:
        _ensure_player(graph, obs.speaker_id)
        graph.players[obs.speaker_id].confirmed_role = "hunter"
    ps = graph.players[obs.target]
    ps.is_alive = False
    if ps.death_round is None or obs.round < ps.death_round:
        ps.death_round = obs.round
        ps.death_cause = obs.result


def _handle_role_claim(graph: GameGraph, agent_id: Optional[int],
                       obs: Observation) -> None:
    if agent_id is None:
        return
    ps = graph.players[agent_id]
    ps.role_claim_count += 1
    ps.last_claim_observation_id = obs.observation_id or None
    role = obs.result or _parse_role(obs.content)
    if role is not None:
        ps.claimed_role = role


def _relation_result(edge_type: str, obs: Observation) -> Optional[str]:
    if obs.result is not None:
        return obs.result
    if edge_type != "check_declare":
        return None
    if any(w in obs.content for w in ("金水", "好人", "银水")):
        return "good"
    if any(w in obs.content for w in ("查杀", "狼人", "铁狼")):
        return "werewolf"
    return None


def _handle_relation(graph: GameGraph, source: Optional[int],
                     target: Optional[int], edge_type: str,
                     obs: Observation, obs_idx: int) -> None:
    if source is None or target is None:
        return
    _ensure_player(graph, source)
    _ensure_player(graph, target)
    src, tgt = graph.players[source], graph.players[target]

    if edge_type == "accusation":
        src.accusations_made += 1
        tgt.accusations_received += 1
    elif edge_type == "defense":
        src.defenses_made += 1
        tgt.defenses_received += 1
    elif edge_type == "vote_intention":
        src.vote_intentions_made += 1
        tgt.vote_intentions_received += 1
    elif edge_type == "vote":
        src.votes_cast += 1
        tgt.votes_received += 1
    elif edge_type == "check_declare":
        src.checks_declared += 1
        tgt.checks_received += 1

    graph.edges.append(Interaction(
        source=source,
        target=target,
        edge_type=edge_type,
        round=obs.round,
        phase=obs.source_phase,
        observation_id=obs.observation_id,
        observation_idx=obs_idx,
        confidence=obs.confidence,
        tag=obs.tag,
        result=_relation_result(edge_type, obs),
    ))
