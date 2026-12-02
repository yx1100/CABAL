"""ReAct baseline adapted from Yao et al. (ICLR 2023).

The method alternates model-generated Thought/Action with observations from a
read-only environment.  The environment exposes only public game records.
"""

import json
import re
from typing import Dict, List

from .base import (EN2CN, call_llm, game_spec, get_player_ids,
                   get_role_count_options, get_role_counts,
                   parse_role_assignment, public_timeline_rows,
                   require_or_repair_assignment)


class WerewolfEnv:
    """Backward-compatible name for the public-evidence search environment."""

    def __init__(self, game: dict, speeches: List[dict]):
        self.player_ids = set(get_player_ids(game))
        self.timeline = public_timeline_rows(game, speeches)

    def execute(self, action: str) -> str:
        m = re.fullmatch(r"(SearchPlayer|SearchRound|SearchEvents)\[(?:P)?(\d+)\]", action.strip(), re.I)
        if not m:
            return "Invalid action. Use SearchPlayer[Pn], SearchRound[n], or SearchEvents[n]."
        name, number = m.group(1).lower(), int(m.group(2))
        if name == "searchplayer":
            if number not in self.player_ids:
                return f"P{number}不存在。"
            rows = [self._line(row) for row in self.timeline
                    if row.get("speaker") == number]
        elif name == "searchround":
            rows = [self._line(row) for row in self.timeline
                    if row.get("round") == number]
        else:
            rows = [self._line(row) for row in self.timeline
                    if row.get("round") == number and row.get("kind") == "event"]
        return "\n".join(rows) if rows else "没有匹配的公开记录。"

    @staticmethod
    def _line(row):
        return f"[第{row['round']}轮/{row['phase']}] {row['text']}"


REACT_SYSTEM = """你使用ReAct方法，仅根据公开记录推断狼人杀角色。
每次只输出一组：
Thought: 简洁说明下一步需要什么公开证据
Action: SearchPlayer[Pn] 或 SearchRound[n] 或 SearchEvents[n]
系统随后返回Observation。你可以反复检索。信息足够时输出：
Thought: 简洁汇总证据
Action: Finish[{\"P1\":\"角色\",...}]
不得猜测工具结果，不得查询真实身份。死亡不代表身份公开。最终分配须完整且满足公开配额。"""

REACT_EXAMPLE_USER = """3人局，玩家P1/P2/P3，角色配额为1狼人、2平民；共有2轮公开记录。开始推断。"""
REACT_EXAMPLE_ASSISTANT = """Thought: 我需要先查看第一轮发言。\nAction: SearchRound[1]"""
REACT_EXAMPLE_OBSERVATION = """Observation: [第1轮] P1指控P2；P2否认；P3未表态。"""
REACT_EXAMPLE_FINISH = """Thought: 在有限证据下P2最可疑，并按配额补全。\nAction: Finish[{\"P1\":\"平民\",\"P2\":\"狼人\",\"P3\":\"平民\"}]"""


def _cross_game_prompts(game):
    spec = game_spec(game)
    system = f"""Use ReAct to infer {spec.display_name} roles from public records only.
On each turn output exactly one Thought and one Action. Actions are SearchPlayer[Pn], SearchRound[n], SearchEvents[n], or Finish[{{"P1":"canonical_role",...}}]. Never invent tool results or query private identities. A final assignment must cover every player and satisfy one public quota option. Canonical roles: {', '.join(spec.roles)}. Public rules: {spec.public_rule_summary}"""
    example_user = "Unrelated illustrative game; begin public-record search."
    example_assistant = "Thought: I should inspect the first round.\nAction: SearchRound[1]"
    example_observation = "Observation: [round 1] P1 accuses P2; P2 denies it."
    if spec.game_type == "avalon_nlu":
        example_assignment = {
            "P101": "merlin", "P102": "percival", "P103": "morgana",
            "P104": "assassin", "P105": "servant", "P106": "servant",
        }
    else:
        example_assignment = {
            "P101": "mafioso", "P102": "bystander",
            "P103": "bystander", "P104": "bystander",
        }
    example_finish = (
        "Thought: I have enough public evidence to return one legal "
        f"hypothesis.\nAction: Finish[{json.dumps(example_assignment)}]")
    return (system, example_user, example_assistant,
            example_observation, example_finish)


def infer_react(game: dict, speeches: List[dict], api_key: str,
                max_turns: int = 8) -> Dict[int, str]:
    """Run the Thought→Action→Observation loop, then legalize its hard answer."""
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1")
    env = WerewolfEnv(game, speeches)
    players = get_player_ids(game)
    rounds = sorted({s.get("round", 0) for s in speeches})
    cross_game = game.get("game_type", "werewolf") != "werewolf"
    if cross_game:
        spec = game_spec(game)
        descriptions = [", ".join(f"{count} {role}"
                                    for role, count in option.items())
                        for option in get_role_count_options(game)]
        task = (f"{spec.display_name}; {len(players)} players; quota options: "
                f"{' OR '.join(descriptions)}; players: "
                f"{', '.join('P'+str(p) for p in players)}; "
                f"{len(speeches)} public utterances; rounds: {rounds}. Begin.")
        prompts = _cross_game_prompts(game)
    else:
        counts = get_role_counts(game)
        description = "、".join(
            f"{count}名{EN2CN.get(role, role)}" for role, count in counts.items())
        task = (f"{len(players)}人局（{description}）；玩家："
                f"{', '.join('P'+str(p) for p in players)}；"
                f"公开发言{len(speeches)}条；轮次：{rounds}。开始ReAct推断。")
        prompts = (REACT_SYSTEM, REACT_EXAMPLE_USER, REACT_EXAMPLE_ASSISTANT,
                   REACT_EXAMPLE_OBSERVATION, REACT_EXAMPLE_FINISH)
    system, example_user, example_assistant, example_observation, example_finish = prompts
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": example_user},
        {"role": "assistant", "content": example_assistant},
        {"role": "user", "content": example_observation},
        {"role": "assistant", "content": example_finish},
        {"role": "user", "content": task},
    ]
    parsed = {}
    seen_actions = set()
    for _ in range(max_turns):
        text = call_llm(messages, api_key, json_mode=False)
        if not text:
            break
        messages.append({"role": "assistant", "content": text})
        finish = re.search(r"Action\s*:\s*Finish\[(\{.*?\})\]", text, re.I | re.S)
        if finish:
            parsed = parse_role_assignment(finish.group(1), game)
            break
        action_match = re.search(
            r"Action\s*:\s*((?:SearchPlayer|SearchRound|SearchEvents)\[(?:P)?\d+\])",
            text, re.I)
        if not action_match:
            messages.append({"role": "user", "content": "Observation: Invalid action format."})
            continue
        action = action_match.group(1)
        if action.lower() in seen_actions:
            observation = "该查询已执行，请选择不同查询或Finish。"
        else:
            seen_actions.add(action.lower())
            observation = env.execute(action)
        messages.append({"role": "user", "content": f"Observation: {observation}"})

    if not parsed:
        # One explicit finalization call mirrors the ReAct paper's bounded
        # fallback: the accumulated trajectory, not hidden data, is used.
        messages.append({"role": "user", "content": (
            "Use Action: Finish[{...}] now to return a legal assignment."
            if cross_game else
            "请现在使用Action: Finish[{...}]给出最终合法分配。")})
        text = call_llm(messages, api_key, json_mode=False)
        messages.append({"role": "assistant", "content": text or ""})
        parsed = parse_role_assignment(text or "", game)
    legal, diagnostics = require_or_repair_assignment(
        parsed, game, "react", api_key, messages, call_llm)
    return {"predictions": legal, "diagnostics": diagnostics}
