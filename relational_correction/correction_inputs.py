"""Strict, causal tensor construction for GRC snapshots."""

from dataclasses import dataclass
import math
from typing import Optional

import torch

ROLES = ("werewolf", "seer", "witch", "hunter", "villager")
BASE_RELATIONS = ("accusation", "defense", "vote_intention", "vote",
                  "check_declare")
RELATIONS = BASE_RELATIONS + tuple(f"{name}_reverse" for name in BASE_RELATIONS)
RELATION_TO_ID = {name: index for index, name in enumerate(RELATIONS)}
TAGS = ("Fact", "Claim", "Emotional", "Inference")
RESULTS = ("none", "good", "werewolf", "vote", "not_vote")
NODE_DIM = 26
EDGE_ATTR_DIM = 10


@dataclass(frozen=True)
class GRCSnapshot:
    game_id: str
    player_ids: tuple
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    edge_attr: torch.Tensor
    dhi_beliefs: torch.Tensor
    ess: float
    pool_size: int
    observation_count: int
    sequence_index: int
    role_counts: tuple
    labels: Optional[torch.Tensor] = None
    round_number: int = 0
    confirmed_roles: tuple = ()
    role_names: tuple = ROLES
    relation_names: tuple = BASE_RELATIONS
    role_count_options: tuple = ()


def semantic_column_indices(n_roles):
    """Node columns carrying OSM-derived signal.

    Masking in GRC and merging in the formal protocol must agree on this
    exactly, so both read it from here instead of restating the literals.
    """
    return tuple([2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14]
                 + list(range(15, 15 + n_roles)))


def confirmed_roles_from_graph(graph):
    """Return role facts that are explicitly public under game mechanics."""
    return tuple(sorted(
        (pid, state.confirmed_role) for pid, state in graph.players.items()
        if state.confirmed_role is not None))


def _validate_beliefs(beliefs, n_players, role_names=ROLES):
    values = torch.as_tensor(beliefs, dtype=torch.float32)
    if values.shape != (n_players, len(role_names)):
        raise ValueError(
            f"DHI beliefs must have shape ({n_players}, {len(role_names)})")
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError("DHI beliefs must be finite and non-negative")
    if not torch.allclose(values.sum(-1), torch.ones(n_players), atol=1e-5):
        raise ValueError("each DHI belief row must sum to one")
    return values


def build_snapshot(graph, player_ids, dhi_beliefs, role_counts, *, ess,
                   pool_size, sequence_index, labels=None, round_number=0,
                   semantic_relations=True, role_names=ROLES,
                   relation_names=BASE_RELATIONS, role_count_options=None):
    """Build one immutable GRC input from a same-time G_t/DHI snapshot."""
    player_ids = tuple(player_ids)
    if set(player_ids) != set(graph.players):
        raise ValueError("GRC player list must exactly match G_t players")
    role_names = tuple(role_names)
    relation_names = tuple(relation_names)
    if (not role_names or len(set(role_names)) != len(role_names)
            or set(role_counts) - set(role_names)
            or sum(role_counts.values()) != len(player_ids)):
        raise ValueError("invalid public role quotas")
    option_maps = tuple(dict(option) for option in (
        role_count_options or (role_counts,)))
    if any(set(option) - set(role_names)
           or sum(option.values()) != len(player_ids)
           or any(not isinstance(value, int) or isinstance(value, bool)
                  or value < 0 for value in option.values())
           for option in option_maps):
        raise ValueError("invalid public role quota options")
    option_vectors = tuple(
        tuple(int(option.get(role, 0)) for role in role_names)
        for option in option_maps)
    primary_vector = tuple(int(role_counts.get(role, 0)) for role in role_names)
    if (len(set(option_vectors)) != len(option_vectors)
            or primary_vector not in option_vectors):
        raise ValueError("role quota options must be unique and include primary quota")
    if (not relation_names or len(set(relation_names)) != len(relation_names)):
        raise ValueError("invalid relation schema")
    beliefs = _validate_beliefs(dhi_beliefs, len(player_ids), role_names)
    if pool_size < 1 or not 0 < ess <= pool_size + 1e-6:
        raise ValueError("invalid DHI ESS or pool size")

    node_dim = 16 + 2 * len(role_names)
    belief_start = 15 + len(role_names)
    entropy_column = belief_start + len(role_names)
    node = torch.zeros((len(player_ids), node_dim), dtype=torch.float32)
    for row, pid in enumerate(player_ids):
        ps = graph.players[pid]
        node[row, 0] = float(ps.is_alive)
        node[row, 1] = min(ps.speech_count, 30) / 30
        node[row, 2] = (min(ps.inference_count, 20) / 20
                        if semantic_relations else 0)
        node[row, 3] = (min(ps.emotional_count, 10) / 10
                        if semantic_relations else 0)
        counts = ((ps.accusations_made, ps.accusations_received,
                   ps.defenses_made, ps.defenses_received,
                   ps.vote_intentions_made, ps.vote_intentions_received,
                   ps.votes_cast, ps.votes_received, ps.checks_declared,
                   ps.checks_received, ps.role_claim_count)
                  if semantic_relations else
                  (0, 0, 0, 0, 0, 0, ps.votes_cast, ps.votes_received,
                   0, 0, 0))
        for column, value in enumerate(counts, 4):
            node[row, column] = min(value, 20) / 20
        if semantic_relations and ps.claimed_role is not None:
            if ps.claimed_role not in role_names:
                raise ValueError(f"unknown claimed role: {ps.claimed_role}")
            node[row, 15 + role_names.index(ps.claimed_role)] = 1.0
        node[row, belief_start:entropy_column] = beliefs[row]
        denominator = math.log(len(role_names)) if len(role_names) > 1 else 1.0
        node[row, entropy_column] = -(
            beliefs[row].clamp_min(1e-8).log() * beliefs[row]).sum() / denominator

    pid_to_index = {pid: index for index, pid in enumerate(player_ids)}
    grouped = {}
    pair_events = {}
    for edge in graph.edges:
        if not semantic_relations and edge.edge_type != "vote":
            continue
        if edge.edge_type not in relation_names:
            raise ValueError(f"unknown GRC edge type: {edge.edge_type}")
        if edge.source not in pid_to_index or edge.target not in pid_to_index:
            raise ValueError("GRC edge endpoint is not a game player")
        # Self-relations contain no between-player evidence. Mirroring one
        # below would also create two identical self messages.
        if edge.source == edge.target:
            continue
        if edge.tag not in TAGS:
            raise ValueError(f"unknown epistemic tag: {edge.tag}")
        result = edge.result or "none"
        if result not in RESULTS:
            result = "none"
        age = max(0, sequence_index - int(edge.observation_idx))
        key = (pid_to_index[edge.source], pid_to_index[edge.target],
               edge.edge_type)
        bucket = grouped.setdefault(key, {"count": 0, "confidence": 0.0,
                                          "age": age,
                                          "results": [0.] * len(RESULTS)})
        bucket["count"] += 1
        bucket["confidence"] += float(edge.confidence)
        bucket["age"] = min(bucket["age"], age)
        bucket["results"][RESULTS.index(result)] += 1
        if edge.edge_type == "accusation" or edge.edge_type == "vote":
            stance = -1.0
        elif edge.edge_type == "defense":
            stance = 1.0
        elif edge.edge_type == "vote_intention":
            stance = 1.0 if result == "not_vote" else -1.0
        elif edge.edge_type == "check_declare":
            stance = (1.0 if result == "good" else
                      -1.0 if result == "werewolf" else 0.0)
        else:
            stance = 0.0
        pair_events.setdefault(key[:2], []).append(
            (int(edge.observation_idx), stance))

    sources, targets, types, attrs = [], [], [], []
    for (source, target, relation), bucket in grouped.items():
        count = bucket["count"]
        events = sorted(pair_events[(source, target)])
        stances = [stance for _, stance in events if stance]
        switches = sum(left != right for left, right in zip(
            stances, stances[1:]))
        switch_rate = switches / max(1, len(stances) - 1)
        latest_stance = stances[-1] if stances else 0.0
        attr = [math.log1p(count) / 4,
                bucket["confidence"] / count,
                math.log1p(bucket["age"]) / 8]
        attr += [value / count for value in bucket["results"]]
        attr += [switch_rate, latest_stance]
        relation_id = relation_names.index(relation)
        sources += [source, target]
        targets += [target, source]
        types += [relation_id, relation_id + len(relation_names)]
        attrs += [attr, attr]

    edge_index = (torch.tensor([sources, targets], dtype=torch.long)
                  if sources else torch.zeros((2, 0), dtype=torch.long))
    edge_type = (torch.tensor(types, dtype=torch.long) if types
                 else torch.zeros(0, dtype=torch.long))
    edge_attr = (torch.tensor(attrs, dtype=torch.float32) if attrs
                 else torch.zeros((0, EDGE_ATTR_DIM), dtype=torch.float32))
    label_tensor = None if labels is None else torch.as_tensor(labels, dtype=torch.long)
    if label_tensor is not None and label_tensor.shape != (len(player_ids),):
        raise ValueError("labels must contain one role id per player")
    if label_tensor is not None and ((label_tensor < 0).any() or
                                     (label_tensor >= len(role_names)).any()):
        raise ValueError("labels contain an unknown role id")
    return GRCSnapshot(
        game_id=graph.game_id, player_ids=player_ids, node_features=node,
        edge_index=edge_index, edge_type=edge_type, edge_attr=edge_attr,
        dhi_beliefs=beliefs, ess=float(ess), pool_size=int(pool_size),
        observation_count=int(graph.observation_count),
        sequence_index=int(sequence_index),
        role_counts=tuple(int(role_counts.get(role, 0)) for role in role_names),
        labels=label_tensor, round_number=int(round_number),
        confirmed_roles=confirmed_roles_from_graph(graph),
        role_names=role_names, relation_names=relation_names,
        role_count_options=option_vectors)
