"""Dataset adapters separating private labels from public inference inputs."""

import json
from collections import Counter

ROLE_CN = {"werewolf": "狼人", "seer": "预言家", "villager": "平民",
           "witch": "女巫", "hunter": "猎人"}

# Death causes a living player can actually tell apart.  A night kill and a
# poisoning look identical from outside the night phase, so reporting them
# separately would hand the auditor a private fact about who acted.
PUBLIC_DEATH_CAUSES = frozenset({
    "public_death", "elimination", "werewolf_suicide", "hunter_shoot",
    "mafia_kill",
})


def public_death_cause(cause):
    """Collapse a death cause to what the public record actually reveals."""
    return cause if cause in PUBLIC_DEATH_CAUSES else "public_death"


def load_game(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def players_roles(game):
    return {player["id"]: player["role"]
            for player in game["config"]["players"]}


def true_hypothesis(game):
    return players_roles(game)


def public_game_context(game):
    from .context import PublicGameContext
    players = game["config"]["players"]
    game_type = game.get("game_type", "werewolf")
    options = ()
    role_counts = tuple(sorted(Counter(
        player["role"] for player in players).items()))
    if game_type == "mafia_ucb":
        n_players = len(players)
        options = tuple(
            (("mafioso", mafia_count),
             ("bystander", n_players - mafia_count))
            for mafia_count in (1, 2) if mafia_count < n_players)
        role_counts = options[0]
    return PublicGameContext(
        game_id=game.get("game_id", "game"),
        player_ids=tuple(sorted(player["id"] for player in players)),
        role_counts=role_counts, game_type=game_type,
        role_count_options=options,
    )


def public_game_view(game):
    context = public_game_context(game)
    return {"game_id": context.game_id, "game_type": context.game_type,
            "player_ids": list(context.player_ids),
            "role_counts": context.role_count_map,
            "role_count_options": list(context.role_count_option_maps),
            "phases": list(game.get("phases", []))}


def extract_public_evidence(game):
    """Return all public speeches, including last words, in phase order."""
    rows, counter = [], 0
    game_id = game.get("game_id", "game")
    for phase in sorted(game["phases"], key=lambda value: value.get("seq", 0)):
        speeches = [(speech["player_id"], speech.get("speech"),
                     speech.get("turn", 0))
                    for speech in phase.get("speeches", [])]
        speeches += [(event["player_id"], event.get("speech"), 999)
                     for event in phase.get("events", [])
                     if event.get("type") == "last_words"]
        for player_id, text, turn in speeches:
            if not text:
                continue
            rows.append({
                "evidence_id": f"{game_id}:S{counter:06d}",
                "round": phase.get("round"), "phase": phase.get("phase"),
                "speaker": player_id, "text": text, "turn": turn})
            counter += 1
    return rows


def mechanical_public_graph(game):
    """Build the raw-only public state without OSM semantic extraction."""
    from relational_grounding.record_extractors import (
        extract_last_words_speeches, extract_speeches, extract_structured_events)
    from relational_grounding.relation_graph import init_graph, update_graph
    from relational_grounding.observation_models import Observation

    graph = init_graph(game)
    index = 0
    for phase in sorted(game.get("phases", ()),
                        key=lambda value: value.get("seq", 0)):
        speeches = extract_speeches(phase)
        structured = extract_structured_events(phase)
        speeches_after = extract_last_words_speeches(phase)
        items = [("speech", row) for row in speeches]
        items += [("structured", row) for row in structured]
        items += [("speech", row) for row in speeches_after]
        for item in items:
            kind, row = item
            if kind == "structured":
                row.assign_identity(graph.game_id, index)
                update_graph(graph, row, index)
                index += 1
                continue
            speech = row
            speech_id = f"{game.get('game_id', 'game')}:RAW{index:06d}"
            observation = Observation(
                agent=f"P{speech['speaker']}", action="general_speech",
                content=speech["text"], raw_text=speech["text"],
                tag="Claim", round=speech["round"],
                turn_in_round=speech["turn"], source_phase=speech["phase"],
                speech_id=speech_id, provenance="structured")
            observation.assign_identity(graph.game_id, index)
            update_graph(graph, observation, index)
            index += 1
    graph.generation_mode = "raw_public_mechanics"
    graph.complete = True
    return graph


def cumulative_deaths_by_speech(speeches, observations):
    speech_sequence, death_sequence = {}, {}
    death_results = {"elimination", "werewolf_kill", "witch_poison",
                     "hunter_shoot", "public_death", "werewolf_suicide",
                     "mafia_kill"}
    for observation in observations:
        if observation.speech_id is not None:
            speech_sequence.setdefault(
                observation.speech_id, observation.sequence_index)
        if observation.action == "system_event" and observation.result in death_results:
            if observation.target is not None:
                death_sequence[observation.target] = min(
                    death_sequence.get(observation.target, float("inf")),
                    observation.sequence_index)
    return [sum(sequence < speech_sequence.get(
                    speech.get("evidence_id"), float("inf"))
                for sequence in death_sequence.values())
            for speech in speeches]
