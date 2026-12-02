"""Public rule schemas for every game supported by CABAL.

The legacy Werewolf ordering is intentionally frozen: existing tensors and
checkpoints keep exactly the same shapes unless a game explicitly declares a
different ``game_type``.
"""

from dataclasses import dataclass


LEGACY_ROLES = ("werewolf", "seer", "witch", "hunter", "villager")
LEGACY_RELATIONS = ("accusation", "defense", "vote_intention", "vote",
                    "check_declare")
BASE_SPEECH_ACTIONS = ("role_claim", "accusation", "defense",
                       "vote_intention", "general_speech")


@dataclass(frozen=True)
class GameSpec:
    game_type: str
    display_name: str
    roles: tuple
    role_labels: tuple
    speech_phases: frozenset
    relations: tuple = LEGACY_RELATIONS
    adversary_roles: tuple = ()
    public_rule_summary: str = ""
    speech_actions: tuple = BASE_SPEECH_ACTIONS
    speech_action_guidance: str = ""

    @property
    def role_label_map(self):
        return dict(self.role_labels)

    @property
    def adversary_role(self):
        """Backward-compatible metric argument (one role or a role tuple)."""
        return (self.adversary_roles[0] if len(self.adversary_roles) == 1
                else self.adversary_roles)


WEREWOLF = GameSpec(
    game_type="werewolf",
    display_name="Werewolf",
    roles=LEGACY_ROLES,
    role_labels=(("werewolf", "狼人"), ("seer", "预言家"),
                 ("witch", "女巫"), ("hunter", "猎人"),
                 ("villager", "平民")),
    speech_phases=frozenset({"DAY_DISCUSSION", "DAY_FREE_DISCUSSION",
                             "PK_DISCUSSION"}),
    adversary_roles=("werewolf",),
    public_rule_summary="狼人阵营与好人阵营对抗；角色配额公开，身份分配未知。",
)

AVALON = GameSpec(
    game_type="avalon_nlu",
    display_name="Avalon",
    roles=("merlin", "percival", "morgana", "assassin", "servant"),
    role_labels=(("merlin", "Merlin"), ("percival", "Percival"),
                 ("morgana", "Morgana"), ("assassin", "Assassin"),
                 ("servant", "Servant")),
    speech_phases=frozenset({"AVALON_DISCUSSION"}),
    relations=LEGACY_RELATIONS + ("team_proposal", "team_approve",
                                  "team_reject", "quest_success_team",
                                  "quest_failure_team"),
    adversary_roles=("morgana", "assassin"),
    public_rule_summary=(
        "Six-player Avalon has one Merlin, Percival, Morgana and Assassin, "
        "plus two Servants. Merlin, Percival and Servants are Good; Morgana "
        "and Assassin are Evil. Merlin knows which two players are Evil. "
        "Percival sees the two players who are Merlin and Morgana but cannot "
        "distinguish Merlin from Morgana. Morgana and Assassin know each "
        "other; Servants have no special identity knowledge. Team proposals, "
        "party-approval votes, quest membership and aggregate quest outcomes "
        "are public, but individual quest votes are not. Good normally wins "
        "after three successful quests; the Assassin can give Evil the win by "
        "correctly identifying Merlin. Evil also wins after three failed "
        "quests or when a quest cannot be undertaken."),
    speech_actions=("role_claim", "accusation", "defense",
                    "vote_intention", "team_proposal", "general_speech"),
    speech_action_guidance=(
        "Use accusation for an explicit Evil-role allegation and defense for "
        "an explicit Good-role or trust claim. Use team_proposal when the "
        "speaker proposes named quest members; emit one action per proposed "
        "team member. Use vote_intention for an explicit intended party vote. "
        "Keep quest reasoning, agreement and critique as general_speech when "
        "none of those actions applies."),
)

MAFIA = GameSpec(
    game_type="mafia_ucb",
    display_name="Mafia",
    roles=("mafioso", "bystander"),
    role_labels=(("mafioso", "Mafioso"), ("bystander", "Bystander")),
    speech_phases=frozenset({"MAFIA_DAY_DISCUSSION"}),
    adversary_roles=("mafioso",),
    public_rule_summary=(
        "Mafiosi oppose Bystanders. The public rules allow one or two "
        "Mafiosi, without revealing which quota applies to a game. Mafiosi "
        "know the identities of all Mafiosi and therefore the Bystanders; "
        "Bystanders have no special identity knowledge. Night communication "
        "and night votes are private and excluded. The night victim becomes "
        "public the next day without a role reveal. Day speech and votes are "
        "public, and the affiliation of a daytime elimination is publicly "
        "revealed at the following phase transition. Mafia wins when living "
        "Mafiosi are at least as numerous as Bystanders; Bystanders win by "
        "eliminating every Mafioso."),
    speech_action_guidance=(
        "Use accusation for an explicit Mafioso allegation, defense for an "
        "explicit Bystander, innocence or trust claim, and vote_intention for "
        "an explicit intended daytime vote. Do not turn references to private "
        "night communication into facts."),
)

_SPECS = {spec.game_type: spec for spec in (WEREWOLF, AVALON, MAFIA)}


def get_game_spec(game_or_type=None):
    """Resolve a spec; missing ``game_type`` is the legacy Werewolf path."""
    if isinstance(game_or_type, dict):
        game_type = game_or_type.get("game_type", "werewolf")
    else:
        game_type = game_or_type or "werewolf"
    try:
        return _SPECS[game_type]
    except KeyError as exc:
        raise ValueError(f"unsupported game_type: {game_type}") from exc
