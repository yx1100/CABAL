from typing import List

from sdg_framework import RoleSchema

ROLE_COUNTS = {
    "werewolf": 3,
    "seer":     1,
    "witch":    1,
    "hunter":   1,
    "villager": 3,
}
GOOD_ROLES = ["seer", "witch", "hunter", "villager"]

SCHEMA = RoleSchema(ROLE_COUNTS, GOOD_ROLES)

# ---------- helper predicates ----------
def role_is(player: str, role: str):
    return lambda a, p=player, r=role: a[p] == r

def role_not(player: str, role: str):
    return lambda a, p=player, r=role: a[p] != r

def wolf_at_least(team: List[str], k: int = 1):
    return lambda a, T=team, K=k: sum(a[x] == "werewolf" for x in T) >= K

def is_good_pred(player: str):
    return lambda a, p=player: a[p] in GOOD_ROLES

def is_wolf_pred(player: str):
    return lambda a, p=player: a[p] == "werewolf"
