"""Standard-library enumeration of legal public role assignments."""

from itertools import combinations
from typing import Dict, List, Optional


class CSPSolver:
    def __init__(self, player_ids: List[int], role_counts: Dict[str, int]):
        self.player_ids = list(player_ids)
        self.role_counts = dict(role_counts)
        if (sum(self.role_counts.values()) != len(self.player_ids)
                or any(count < 0 for count in self.role_counts.values())):
            raise ValueError("role quotas must match the player list")

    def solve(self, fixed: Optional[Dict[int, str]] = None,
              max_solutions: Optional[int] = None) -> List[Dict[int, str]]:
        fixed = dict(fixed or {})
        if set(fixed) - set(self.player_ids):
            return []
        remaining = dict(self.role_counts)
        for role in fixed.values():
            if role not in remaining:
                return []
            remaining[role] -= 1
            if remaining[role] < 0:
                return []
        free = [player for player in self.player_ids if player not in fixed]
        if len(free) != sum(remaining.values()):
            return []
        items = [(role, count) for role, count in remaining.items() if count]
        solutions = []

        def visit(index, players, assignment):
            if max_solutions is not None and len(solutions) >= max_solutions:
                return
            if index == len(items):
                solutions.append(dict(assignment))
                return
            role, count = items[index]
            for chosen in combinations(players, count):
                chosen_set = set(chosen)
                assignment.update({player: role for player in chosen})
                visit(index + 1,
                      [player for player in players if player not in chosen_set],
                      assignment)
                for player in chosen:
                    del assignment[player]

        visit(0, free, fixed)
        return solutions


def marginalize(assignments, probabilities, player_ids, role_list):
    marginals = {player: {role: 0.0 for role in role_list}
                 for player in player_ids}
    for assignment, probability in zip(assignments, probabilities):
        for player, role in assignment.items():
            marginals[player][role] += probability
    return marginals
