"""Small belief-guided relational residual model with exact quota decoding."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .correction_inputs import (BASE_RELATIONS, EDGE_ATTR_DIM, RELATIONS, ROLES,
                       semantic_column_indices)


VOTE_RELATION_ID = BASE_RELATIONS.index("vote")


@lru_cache(maxsize=32)
def _legal_assignments(n_players, role_counts):
    rows = []
    remaining = list(role_counts)
    current = [0] * n_players

    def visit(index):
        if index == n_players:
            rows.append(tuple(current))
            return
        for role, count in enumerate(remaining):
            if count:
                remaining[role] -= 1
                current[index] = role
                visit(index + 1)
                remaining[role] += 1
    visit(0)
    return tuple(rows)


@lru_cache(maxsize=32)
def _legal_assignment_tensor(n_players, role_counts):
    """Cache the immutable CPU tensor; 9-player enumeration is reused often."""
    return torch.tensor(_legal_assignments(n_players, role_counts),
                        dtype=torch.long)


def _snapshot_assignment_tensor(snapshot):
    options = tuple(dict.fromkeys(
        tuple(option) for option in (
            snapshot.role_count_options or (snapshot.role_counts,))))
    tensors = [_legal_assignment_tensor(len(snapshot.player_ids), option)
               for option in options]
    return tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)


@dataclass
class GRCOutput:
    role_probabilities: torch.Tensor
    map_assignment: dict
    assignment_log_probs: torch.Tensor
    residual_logits: torch.Tensor
    correction_gate: torch.Tensor
    diagnostics: dict


class RelationalLayer(nn.Module):
    def __init__(self, hidden_dim, n_relations=len(RELATIONS), relation_dim=8,
                 dropout=.1):
        super().__init__()
        self.relations = nn.Embedding(n_relations, relation_dim)
        self.message = nn.Sequential(
            nn.Linear(hidden_dim + relation_dim + EDGE_ATTR_DIM, hidden_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.self_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.raw_decay = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x, edge_index, edge_type, edge_attr):
        if edge_index.shape[1] == 0:
            return F.gelu(self.norm(self.self_proj(x)))
        source, target = edge_index
        relation = self.relations(edge_type)
        message = self.message(torch.cat([x[source], relation, edge_attr], -1))
        decay = F.softplus(self.raw_decay)
        # Extractor confidence is an input feature, not a calibrated
        # probability.  Do not hard-wire it into message strength.
        weight = edge_attr[:, 0] * torch.exp(-decay * edge_attr[:, 2])
        weighted = message * weight.unsqueeze(-1)
        aggregated = torch.zeros_like(x).index_add(0, target, weighted)
        normalizer = torch.zeros((len(x), 1), dtype=x.dtype, device=x.device)
        normalizer.index_add_(0, target, weight.unsqueeze(-1))
        aggregated = aggregated / normalizer.clamp_min(1e-6)
        return F.gelu(self.norm(self.self_proj(x) + aggregated))


class GRCModel(nn.Module):
    def __init__(self, hidden_dim=32, n_layers=2, dropout=.1,
                 smoothing=.05, residual_clip=3.0, role_names=ROLES,
                 relation_names=BASE_RELATIONS, gating="separate",
                 fusion="late"):
        super().__init__()
        # Rebuttal ablation flags; the defaults are the locked CABAL design.
        if gating not in ("separate", "none", "shared") or fusion not in (
                "late", "early"):
            raise ValueError("invalid GRC gating/fusion variant")
        self.gating, self.fusion = gating, fusion
        if hidden_dim < 1 or n_layers < 1 or not 0 <= smoothing < 1:
            raise ValueError("invalid GRC hyperparameters")
        self.smoothing = smoothing
        self.residual_clip = residual_clip
        self.role_names = tuple(role_names)
        self.relation_names = tuple(relation_names)
        if not self.role_names or not self.relation_names:
            raise ValueError("GRC role and relation schemas must be non-empty")
        node_dim = 16 + 2 * len(self.role_names)
        # The mechanical expert and the OSM expert must not share an encoder:
        # otherwise a single gate cannot reject noisy semantic relations
        # without also discarding reliable public votes and death state.
        self.node_proj = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.GELU())
        self.layers = nn.ModuleList(
            RelationalLayer(hidden_dim, 2 * len(self.relation_names),
                            dropout=dropout) for _ in range(n_layers))
        self.residual_head = nn.Linear(hidden_dim, len(self.role_names))
        self.osm_node_proj = nn.Sequential(
            nn.Linear(node_dim, hidden_dim), nn.GELU())
        self.osm_layers = nn.ModuleList(
            RelationalLayer(hidden_dim, 2 * len(self.relation_names),
                            dropout=dropout) for _ in range(n_layers))
        self.osm_residual_head = nn.Linear(hidden_dim, len(self.role_names))
        # Message passing can only turn relations into unary player scores.
        # This small CRF term additionally scores the role pair connected by
        # each public relation (for example wolf->wolf accusation versus
        # wolf->villager accusation) when legal complete assignments are
        # compared.
        pair_dim = len(self.role_names) ** 2
        self.pairwise_relation = nn.Embedding(len(self.relation_names), pair_dim)
        self.pairwise_attr = nn.Linear(EDGE_ATTR_DIM, pair_dim, bias=False)
        self.pairwise_raw_decay = nn.Parameter(torch.tensor(-2.0))
        self.osm_pairwise_relation = nn.Embedding(
            len(self.relation_names), pair_dim)
        self.osm_pairwise_attr = nn.Linear(
            EDGE_ATTR_DIM, pair_dim, bias=False)
        self.osm_pairwise_raw_decay = nn.Parameter(torch.tensor(-2.0))
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim + 4, 16), nn.GELU(), nn.Linear(16, 1))
        self.osm_gate = nn.Sequential(
            nn.Linear(hidden_dim + 4, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.osm_residual_head.weight)
        nn.init.zeros_(self.osm_residual_head.bias)
        nn.init.zeros_(self.pairwise_relation.weight)
        nn.init.zeros_(self.pairwise_attr.weight)
        nn.init.zeros_(self.osm_pairwise_relation.weight)
        nn.init.zeros_(self.osm_pairwise_attr.weight)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -2.0)
        nn.init.zeros_(self.osm_gate[-1].weight)
        # The OSM heads and pair potentials are exactly zero at
        # initialization, so a neutral gate is already a safe no-op.  A very
        # negative gate here only suppresses the gradient into the semantic
        # expert and makes useful relations unnecessarily hard to learn.
        nn.init.zeros_(self.osm_gate[-1].bias)

    def forward(self, snapshot, *, without_relations=False,
                shuffle_relations_seed=None, without_dhi=False,
                osm_scale=1.0):
        if without_relations and shuffle_relations_seed is not None:
            raise ValueError("relation removal and shuffling are exclusive")
        if (isinstance(osm_scale, bool)
                or not isinstance(osm_scale, (int, float))
                or not math.isfinite(osm_scale) or osm_scale < 0):
            raise ValueError("osm_scale must be a finite non-negative number")
        if (tuple(snapshot.role_names) != self.role_names
                or tuple(snapshot.relation_names) != self.relation_names):
            raise ValueError("GRC snapshot schema does not match model schema")
        roles = self.role_names
        relations = self.relation_names
        belief_start = 15 + len(roles)
        entropy_column = belief_start + len(roles)
        node_features = snapshot.node_features
        quota_options = (snapshot.role_count_options
                         or (snapshot.role_counts,))
        prior = snapshot.dhi_beliefs.new_tensor(quota_options).mean(0)
        prior = prior / len(snapshot.player_ids)
        beliefs = snapshot.dhi_beliefs
        if without_dhi:
            beliefs = prior.expand(len(snapshot.player_ids), -1)
            node_features = node_features.clone()
            node_features[:, belief_start:entropy_column] = beliefs
            denominator = math.log(len(roles)) if len(roles) > 1 else 1.0
            prior_entropy = -(
                prior.clamp_min(1e-8).log() * prior).sum() / denominator
            node_features[:, entropy_column] = prior_entropy
        edge_index, edge_type, edge_attr = (snapshot.edge_index,
                                            snapshot.edge_type,
                                            snapshot.edge_attr)
        if edge_index.shape[1]:
            non_self = edge_index[0] != edge_index[1]
            edge_index = edge_index[:, non_self]
            edge_type = edge_type[non_self]
            edge_attr = edge_attr[non_self]
        base_type = edge_type.remainder(len(relations))
        vote_relation_id = (relations.index("vote")
                            if "vote" in relations else -1)
        semantic_edges = base_type != vote_relation_id
        semantic_columns = semantic_column_indices(len(roles))
        # Epistemic tags are excluded: the human audit found them too noisy
        # to be used as predictive features.  The remaining columns encode
        # explicit actors, targets, checks, stances and role claims.
        osm_signal_columns = tuple(
            column for column in semantic_columns if column not in (2, 3))
        relation_permutation = None
        if shuffle_relations_seed is not None and semantic_edges.any():
            digest = hashlib.sha256(
                f"{shuffle_relations_seed}:{snapshot.game_id}".encode()
            ).digest()
            generator = torch.Generator().manual_seed(
                int.from_bytes(digest[:8], "big") % (2**63 - 1))
            permutation = torch.randperm(
                len(snapshot.player_ids), generator=generator).to(
                    edge_index.device)
            relation_permutation = permutation.detach().cpu().tolist()
            edge_index = edge_index.clone()
            edge_index[:, semantic_edges] = permutation[
                edge_index[:, semantic_edges]]
            node_features = node_features.clone()
            relation_values = node_features[:, osm_signal_columns].clone()
            shuffled_values = torch.zeros_like(relation_values)
            shuffled_values[permutation] = relation_values
            node_features[:, osm_signal_columns] = shuffled_values

        mechanical_keep = ~semantic_edges
        if self.fusion == "early" and not without_relations:
            # One encoder/head/pairwise set over vote and semantic edges.
            mechanical_keep = torch.ones_like(semantic_edges)
        mechanical_index = edge_index[:, mechanical_keep]
        mechanical_type = edge_type[mechanical_keep]
        mechanical_attr = edge_attr[mechanical_keep]
        osm_keep = semantic_edges & (not without_relations)
        osm_index = edge_index[:, osm_keep]
        osm_type = edge_type[osm_keep]
        osm_attr = edge_attr[osm_keep]

        mechanical_node = node_features.clone()
        mechanical_node[:, semantic_columns] = 0
        if self.fusion == "early" and not without_relations:
            mechanical_node[:, osm_signal_columns] = (
                node_features[:, osm_signal_columns])
        x = self.node_proj(mechanical_node)
        for layer in self.layers:
            x = layer(x, mechanical_index, mechanical_type, mechanical_attr)
        residual = self.residual_head(x)
        residual = (residual - residual.mean(-1, keepdim=True)).clamp(
            -self.residual_clip, self.residual_clip)

        osm_signal = (self.fusion == "late" and not without_relations and (
            osm_index.shape[1] > 0
            or bool(node_features[:, osm_signal_columns].abs().sum() > 0)))
        osm_x = torch.zeros_like(x)
        osm_residual = torch.zeros_like(residual)
        if osm_signal:
            osm_node = torch.zeros_like(node_features)
            osm_node[:, :2] = node_features[:, :2]
            osm_node[:, osm_signal_columns] = node_features[:, osm_signal_columns]
            osm_node[:, belief_start:entropy_column + 1] = (
                node_features[:, belief_start:entropy_column + 1])
            osm_x = self.osm_node_proj(osm_node)
            for layer in self.osm_layers:
                osm_x = layer(osm_x, osm_index, osm_type, osm_attr)
            osm_residual = self.osm_residual_head(osm_x)
            osm_residual = (osm_residual - osm_residual.mean(
                -1, keepdim=True)).clamp(
                    -self.residual_clip, self.residual_clip)

        smoothed = (1 - self.smoothing) * beliefs + self.smoothing * prior
        denominator = math.log(len(roles)) if len(roles) > 1 else 1.0
        entropy = -(
            beliefs.clamp_min(1e-8).log() * beliefs).sum(-1).mean() / denominator
        global_gate_features = beliefs.new_tensor([
            float(entropy.detach()),
            0.0 if without_dhi else 1 - snapshot.ess / snapshot.pool_size,
            math.log1p(mechanical_index.shape[1] // 2) / 8,
            math.log1p(snapshot.observation_count) / 8,
        ])
        gate_features = global_gate_features.expand(len(x), -1)
        if without_dhi or self.gating == "none":
            player_gates = x.new_ones(len(x))
        else:
            gate_input = x + osm_x if self.gating == "shared" else x
            player_gates = torch.sigmoid(
                self.gate(torch.cat([gate_input, gate_features], -1))
            ).squeeze(-1)
        osm_player_gates = x.new_zeros(len(x))
        if osm_signal:
            osm_global_features = global_gate_features.clone()
            osm_global_features[2] = math.log1p(
                osm_index.shape[1] // 2) / 8
            osm_gate_features = osm_global_features.expand(len(osm_x), -1)
            if without_dhi or self.gating == "none":
                osm_player_gates = x.new_ones(len(x))
            elif self.gating == "shared":
                osm_player_gates = player_gates
            else:
                osm_player_gates = torch.sigmoid(self.osm_gate(torch.cat(
                    [osm_x, osm_gate_features], -1))).squeeze(-1)
        osm_player_gates = osm_player_gates * float(osm_scale)
        gate = osm_player_gates.mean()
        # Raw DHI is the stable backbone.  Reliable mechanics and semantic
        # OSM relations are separate residual experts, so the latter can be
        # rejected without suppressing the former.
        dhi_evidence = (smoothed.clamp_min(1e-8).log()
                        - prior.clamp_min(1e-8).log())
        dhi_evidence = dhi_evidence - dhi_evidence.mean(-1, keepdim=True)
        if without_dhi:
            dhi_evidence = torch.zeros_like(dhi_evidence)
        logits = (dhi_evidence + player_gates[:, None] * residual
                  + osm_player_gates[:, None] * osm_residual)

        assignments = _snapshot_assignment_tensor(snapshot).to(logits.device)
        allowed = torch.ones(len(assignments), dtype=torch.bool,
                             device=assignments.device)
        player_index = {pid: index for index, pid in enumerate(snapshot.player_ids)}
        for player, role in snapshot.confirmed_roles:
            if player not in player_index or role not in roles:
                raise ValueError("invalid public confirmed role")
            allowed &= assignments[:, player_index[player]] == roles.index(role)
        if not allowed.any():
            raise ValueError("public confirmed roles contradict role quotas")
        scores = logits.unsqueeze(0).expand(len(assignments), -1, -1).gather(
            2, assignments.unsqueeze(-1)).squeeze(-1).sum(-1)
        forward_edges = edge_type < len(relations)

        def add_pairwise(group, gates, relation_layer, attr_layer, raw_decay):
            nonlocal scores
            if not group.any():
                return
            pair_index = edge_index[:, group]
            pair_type = edge_type[group]
            pair_attr = edge_attr[group]
            potentials = relation_layer(pair_type) + attr_layer(pair_attr)
            potentials = potentials - potentials.mean(-1, keepdim=True)
            decay = F.softplus(raw_decay)
            weights = (pair_attr[:, 0]
                       * torch.exp(-decay * pair_attr[:, 2]))
            source_roles = assignments[:, pair_index[0]]
            target_roles = assignments[:, pair_index[1]]
            role_pairs = source_roles * len(roles) + target_roles
            values = potentials.unsqueeze(0).expand(
                len(assignments), -1, -1).gather(
                    2, role_pairs.unsqueeze(-1)).squeeze(-1)
            edge_gates = (gates[pair_index[0]]
                          + gates[pair_index[1]]) / 2
            gated_weights = weights * edge_gates
            scores = scores + ((values * gated_weights).sum(-1)
                               / gated_weights.sum().clamp_min(1e-6).sqrt())

        mechanical_pairs = forward_edges & mechanical_keep
        semantic_pairs = forward_edges & semantic_edges & osm_signal
        add_pairwise(mechanical_pairs, player_gates,
                     self.pairwise_relation, self.pairwise_attr,
                     self.pairwise_raw_decay)
        add_pairwise(semantic_pairs, osm_player_gates,
                     self.osm_pairwise_relation, self.osm_pairwise_attr,
                     self.osm_pairwise_raw_decay)
        scores = scores.masked_fill(~allowed, float("-inf"))
        assignment_log_probs = scores.log_softmax(0)
        assignment_probs = assignment_log_probs.exp()
        probabilities = torch.stack([
            (assignment_probs[:, None] * (assignments == role)).sum(0)
            for role in range(len(roles))], dim=-1)
        best = assignments[assignment_log_probs.argmax()]
        mapping = {pid: roles[int(role)]
                   for pid, role in zip(snapshot.player_ids, best)}
        return GRCOutput(
            role_probabilities=probabilities, map_assignment=mapping,
            assignment_log_probs=assignment_log_probs,
            residual_logits=torch.cat([residual, osm_residual], dim=-1),
            correction_gate=gate,
            diagnostics={"n_legal_assignments": int(allowed.sum()),
                         "n_graph_edges": (mechanical_index.shape[1]
                                           + osm_index.shape[1]) // 2,
                         "n_mechanical_edges": mechanical_index.shape[1] // 2,
                         "n_osm_edges": osm_index.shape[1] // 2,
                         "n_pairwise_edges": int((mechanical_pairs
                                                  | semantic_pairs).sum()),
                         "without_relations": without_relations,
                         "osm_scale": float(osm_scale),
                         "shuffle_relations_seed": shuffle_relations_seed,
                         "relation_permutation": relation_permutation,
                         "without_dhi": without_dhi,
                         "fusion": "raw_dhi_plus_mechanics_plus_osm_residual",
                         "mechanical_player_gates": player_gates.detach(
                             ).cpu().tolist(),
                         "osm_player_gates": osm_player_gates.detach(
                             ).cpu().tolist()})


def structured_loss(output, snapshot, residual_weight=1e-3):
    if snapshot.labels is None:
        raise ValueError("training snapshot is missing ground-truth labels")
    assignments = _snapshot_assignment_tensor(snapshot).to(snapshot.labels.device)
    match = (assignments == snapshot.labels.unsqueeze(0)).all(-1)
    if match.sum() != 1:
        raise ValueError("ground truth is not a unique legal assignment")
    nll = -output.assignment_log_probs[match.nonzero(as_tuple=True)[0][0]]
    penalty = output.residual_logits.square().mean()
    return nll + residual_weight * penalty
