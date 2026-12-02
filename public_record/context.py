"""Public data contract for DHI inference."""

from dataclasses import dataclass
from typing import Dict, Tuple

from .game_specs import get_game_spec

ROLE_CN = {"werewolf": "狼人", "seer": "预言家", "villager": "平民",
           "witch": "女巫", "hunter": "猎人"}
SUPPORTED_ROLES = frozenset(ROLE_CN)


@dataclass(frozen=True)
class PublicGameContext:
    """Public rules only; never contains a player-to-role assignment."""

    game_id: str
    player_ids: Tuple[int, ...]
    role_counts: Tuple[Tuple[str, int], ...]
    game_type: str = "werewolf"
    role_count_options: Tuple[Tuple[Tuple[str, int], ...], ...] = ()

    def __post_init__(self):
        if not self.player_ids or len(set(self.player_ids)) != len(self.player_ids):
            raise ValueError("PublicGameContext 需要非空且唯一的玩家编号")
        if any(not role or not isinstance(count, int) or isinstance(count, bool)
               or count < 1 for role, count in self.role_counts):
            raise ValueError("PublicGameContext 角色配额必须是正整数")
        if len({role for role, _ in self.role_counts}) != len(self.role_counts):
            raise ValueError("PublicGameContext 角色配额不能重复角色")
        spec = get_game_spec(self.game_type)
        unknown = {role for role, _ in self.role_counts} - set(spec.roles)
        if unknown:
            raise ValueError(f"不支持的角色: {sorted(unknown)}")
        if sum(count for _, count in self.role_counts) != len(self.player_ids):
            raise ValueError("PublicGameContext 角色配额总数必须等于玩家数")
        options = self.role_count_options or (self.role_counts,)
        normalized_options = tuple(tuple(sorted(option)) for option in options)
        if (len(set(normalized_options)) != len(normalized_options)
                or tuple(sorted(self.role_counts)) not in normalized_options):
            raise ValueError("PublicGameContext 可选角色配额必须唯一且包含主配额")
        for option in options:
            if (len({role for role, _ in option}) != len(option)
                    or {role for role, _ in option} - set(spec.roles)
                    or any(not isinstance(count, int) or isinstance(count, bool)
                           or count < 0 for _, count in option)
                    or sum(count for _, count in option) != len(self.player_ids)):
                raise ValueError("PublicGameContext 可选角色配额无效")

    @property
    def role_count_map(self) -> Dict[str, int]:
        return dict(self.role_counts)

    @property
    def role_names(self):
        return get_game_spec(self.game_type).roles

    @property
    def role_count_option_maps(self):
        return tuple(dict(option) for option in (
            self.role_count_options or (self.role_counts,)))

    @property
    def spec(self):
        return get_game_spec(self.game_type)

def public_game_desc(context: PublicGameContext) -> str:
    labels = context.spec.role_label_map
    descriptions = []
    for option in (context.role_count_options or (context.role_counts,)):
        parts = [f"{count}名{labels.get(role, role)}"
                 for role, count in option]
        descriptions.append("、".join(parts))
    if len(descriptions) == 1:
        return f"{len(context.player_ids)}人局（{descriptions[0]}）"
    return f"{len(context.player_ids)}人局（公开允许配额：{' 或 '.join(descriptions)}）"
