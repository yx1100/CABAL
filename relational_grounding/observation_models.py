"""OSM v2 data contracts.

O_t is the immutable, loss-minimising evidence ledger.  G_t is a derived,
compact state/relation projection that only keeps features useful for graph
reasoning plus references back to O_t.  G_t deliberately does not copy
evidence text or ground-truth roles.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Set

SCHEMA_VERSION = 2

ACTION_TYPES = frozenset({
    "role_claim", "check_result", "vote", "accusation", "defense",
    "vote_intention", "general_speech", "system_event", "role_reveal",
    "team_proposal", "team_approve", "team_reject", "quest_team",
    "quest_success_team", "quest_failure_team",
})

EPISTEMIC_TAGS = frozenset({"Fact", "Claim", "Emotional", "Inference"})

PHASES_WITH_SPEECHES = frozenset({
    "DAY_DISCUSSION", "DAY_FREE_DISCUSSION", "PK_DISCUSSION",
    "AVALON_DISCUSSION", "MAFIA_DAY_DISCUSSION",
})

PHASES_STRUCTURED = frozenset({
    "DAY_ANNOUNCE", "VOTING", "PK_VOTING", "DAY_RESULT",
})


@dataclass
class Observation:
    """One immutable public evidence unit in O_t.

    Stable identity, provenance and raw-text linkage let downstream modules
    consume public evidence without returning to the raw game log.
    """

    agent: str
    action: str
    content: str
    target: Optional[int] = None
    result: Optional[str] = None
    tag: str = "Claim"
    round: int = 0
    turn_in_round: int = 0
    confidence: float = 0.5
    source_phase: str = ""
    schema_version: int = SCHEMA_VERSION
    observation_id: str = ""
    sequence_index: int = -1
    phase_sequence: int = -1
    speech_id: Optional[str] = None
    act_index: int = 0
    raw_text: Optional[str] = None
    provenance: str = "unknown"  # structured | llm | fallback
    visibility: str = "public"

    def __post_init__(self):
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"仅支持 OSM schema v{SCHEMA_VERSION}")
        if self.action not in ACTION_TYPES:
            raise ValueError(f"非法 action: {self.action}")
        if self.tag not in EPISTEMIC_TAGS:
            raise ValueError(f"非法 tag: {self.tag}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence 越界: {self.confidence}")

    def assign_identity(self, game_id: str, sequence_index: int) -> None:
        """Assign a deterministic identity after chronological assembly."""
        self.sequence_index = sequence_index
        if not self.observation_id:
            self.observation_id = f"{game_id}:O{sequence_index:06d}"

    @property
    def speaker_id(self) -> Optional[int]:
        if self.agent == "SYSTEM":
            return None
        try:
            return int(self.agent.lstrip("P"))
        except (TypeError, ValueError):
            return None

    @property
    def is_speech_evidence(self) -> bool:
        return self.speech_id is not None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Observation":
        """Load and validate an OSM v2 observation."""
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"仅支持 OSM schema v{SCHEMA_VERSION} Observation")
        fields = cls.__dataclass_fields__
        unknown = set(data) - set(fields)
        if unknown:
            raise ValueError(f"Observation 含未知字段: {sorted(unknown)}")
        clean = {k: v for k, v in data.items() if k in fields}
        obs = cls(**clean)
        if not obs.observation_id or obs.sequence_index < 0:
            raise ValueError("无效 OSM v2 Observation：缺少稳定 ID/序号")
        return obs


@dataclass
class PlayerState:
    """A compact derived node state in G_t (never an evidence store)."""

    player_id: int
    is_alive: bool = True
    death_round: Optional[int] = None
    death_cause: Optional[str] = None
    confirmed_role: Optional[str] = None
    claimed_role: Optional[str] = None
    role_claim_count: int = 0
    last_claim_observation_id: Optional[str] = None

    speech_count: int = 0
    inference_count: int = 0
    emotional_count: int = 0
    accusations_made: int = 0
    accusations_received: int = 0
    defenses_made: int = 0
    defenses_received: int = 0
    vote_intentions_made: int = 0
    vote_intentions_received: int = 0
    votes_cast: int = 0
    votes_received: int = 0
    checks_declared: int = 0
    checks_received: int = 0

    _seen_speech_ids: Set[str] = field(default_factory=set, repr=False)

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("_seen_speech_ids", None)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "PlayerState":
        return cls(**data)


@dataclass
class Interaction:
    """A relational projection in G_t, linked to its source observation."""

    source: int
    target: int
    edge_type: str
    round: int
    observation_id: str = ""
    observation_idx: int = 0
    confidence: float = 1.0
    tag: str = "Claim"
    result: Optional[str] = None
    phase: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Interaction":
        return cls(**data)


@dataclass
class GameGraph:
    """Derived graph state at a particular public-evidence checkpoint."""

    game_id: str = ""
    players: Dict[int, PlayerState] = field(default_factory=dict)
    edges: List[Interaction] = field(default_factory=list)
    observation_count: int = 0
    schema_version: int = SCHEMA_VERSION
    last_observation_id: Optional[str] = None
    current_round: int = 0
    generation_mode: str = "full"
    parser_model: str = ""
    parser_prompt_version: str = ""
    complete: bool = False
    evidence_digest: str = ""

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "game_id": self.game_id,
            "generation": {
                "mode": self.generation_mode,
                "parser_model": self.parser_model,
                "parser_prompt_version": self.parser_prompt_version,
                "complete": self.complete,
                "evidence_digest": self.evidence_digest,
            },
            "as_of": {
                "observation_count": self.observation_count,
                "last_observation_id": self.last_observation_id,
                "round": self.current_round,
            },
            "players": {str(pid): ps.to_dict() for pid, ps in self.players.items()},
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GameGraph":
        """Load and validate a complete OSM v2 graph."""
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"仅支持 OSM schema v{SCHEMA_VERSION} G_t")
        as_of = data["as_of"]
        generation = data.get("generation", {})
        return cls(
            game_id=data.get("game_id", ""),
            players={int(k): PlayerState.from_dict(v)
                     for k, v in data.get("players", {}).items()},
            edges=[Interaction.from_dict(v) for v in data.get("edges", [])],
            observation_count=as_of["observation_count"],
            schema_version=SCHEMA_VERSION,
            last_observation_id=as_of.get("last_observation_id"),
            current_round=as_of.get("round", 0),
            generation_mode=generation.get("mode", ""),
            parser_model=generation.get("parser_model", ""),
            parser_prompt_version=generation.get(
                "parser_prompt_version", ""),
            complete=bool(generation.get("complete", False)),
            evidence_digest=generation.get("evidence_digest", ""),
        )

    def get_alive_players(self) -> List[int]:
        return sorted(pid for pid, ps in self.players.items() if ps.is_alive)

    def get_player_claimed_role(self, player_id: int) -> Optional[str]:
        ps = self.players.get(player_id)
        return ps.claimed_role if ps else None
