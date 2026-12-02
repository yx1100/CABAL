"""Shared, leak-free infrastructure for all baseline adaptations."""

import json
import math
import re
from collections import Counter
from typing import Dict, List, Optional

from public_record import game_data as common
from public_record.game_specs import get_game_spec
from support.api_client import call_deepseek

MAX_TOKENS = 4096
TIMEOUT = 120
CN2EN = {value: key for key, value in common.ROLE_CN.items()}
EN2CN = common.ROLE_CN
ALL_ROLES_EN = list(common.ROLE_CN)


class BaselineOutputError(RuntimeError):
    """A hard-output baseline did not produce an evaluable assignment.

    The experiment harness treats exceptions as failed games.  Keeping the
    structured details on the exception lets callers distinguish an API
    failure from an incomplete or quota-violating model answer without
    silently inventing the missing predictions.
    """

    def __init__(self, method: str, reason: str, **details):
        self.diagnostics = {
            "status": "failed",
            "method": method,
            "reason": reason,
            **details,
        }
        message = json.dumps(self.diagnostics, ensure_ascii=False,
                             sort_keys=True)
        super().__init__(message)


def call_llm(messages: List[dict], api_key: str, json_mode: bool = False,
             temperature: float = 0.0, max_tokens: int = MAX_TOKENS,
             timeout: int = TIMEOUT, user_id: str = "") -> Optional[str]:
    # A non-empty user_id enters the request body, giving each
    # self-consistency sample its own deterministic cache entry.
    return call_deepseek(
        messages, api_key, max_tokens=max_tokens, temperature=temperature,
        json_mode=json_mode, timeout=timeout, user_id=user_id)


def game_spec(game=None):
    return get_game_spec((game or {}).get("game_type", "werewolf"))


def get_roles(game=None):
    return game_spec(game).roles


def parse_role_assignment(text: str, game=None) -> Dict[int, str]:
    if not text:
        return {}
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", value).strip()
    match = re.search(r"\{.*\}", value, re.DOTALL)
    if match:
        try:
            result = _convert_dict(json.loads(match.group()), game)
            if result:
                return result
        except json.JSONDecodeError:
            pass
    result = {}
    pattern = re.compile(
        r'''["']?P?(\d+)["']?\s*[:：]\s*["']?([^"',}\s]+)["']?''')
    for line in value.splitlines():
        match = pattern.search(line)
        if match:
            role = _resolve_role(match.group(2).strip(), game)
            if role:
                result[int(match.group(1))] = role
    return result


def _convert_dict(raw, game=None):
    result = {}
    for key, value in raw.items():
        try:
            player_id = int(str(key).lstrip("Pp"))
        except (ValueError, AttributeError):
            continue
        role = _resolve_role(str(value).strip(), game)
        if role:
            result[player_id] = role
    return result


def _resolve_role(value, game=None):
    roles = get_roles(game)
    labels = game_spec(game).role_label_map
    if value in CN2EN and CN2EN[value] in roles:
        return CN2EN[value]
    lowered = value.lower()
    for role in roles:
        if role in lowered:
            return role
    for role, label in labels.items():
        if role in roles and label.lower() in lowered:
            return role
    return None


def _validate_public_game(game):
    if "config" in game or any("role" in player
                               for player in game.get("players", [])):
        raise ValueError("baseline inference accepts public_game_view only")
    if not game.get("player_ids") or not game.get("role_counts"):
        raise ValueError("public game is missing players or role quotas")


def get_player_ids(game: dict) -> List[int]:
    _validate_public_game(game)
    return sorted(int(player_id) for player_id in game["player_ids"])


def get_role_counts(game: dict) -> Dict[str, int]:
    _validate_public_game(game)
    counts = game["role_counts"]
    if set(counts) - set(get_roles(game)):
        raise ValueError("public game contains unknown roles")
    return {role: int(count) for role, count in counts.items()}


def get_role_count_options(game: dict) -> List[Dict[str, int]]:
    """Return every public quota hypothesis without exposing the true one."""
    _validate_public_game(game)
    raw = game.get("role_count_options") or [game["role_counts"]]
    roles, players = set(get_roles(game)), get_player_ids(game)
    options = []
    for value in raw:
        option = {str(role): int(count) for role, count in value.items()}
        if (set(option) - roles or any(count < 0 for count in option.values())
                or sum(option.values()) != len(players)):
            raise ValueError("public game contains an invalid role quota option")
        if option not in options:
            options.append(option)
    if get_role_counts(game) not in options:
        raise ValueError("public role quota options must include role_counts")
    return options


def enumerate_legal_worlds(game: dict, fixed=None):
    """Enumerate the union of public quota options with equal option priors."""
    from .solver import CSPSolver
    options = get_role_count_options(game)
    worlds, priors = [], []
    for option in options:
        option_worlds = CSPSolver(get_player_ids(game), option).solve(fixed)
        if not option_worlds:
            continue
        prior = 1.0 / len(options) / len(option_worlds)
        worlds.extend(option_worlds)
        priors.extend([prior] * len(option_worlds))
    total = sum(priors)
    if total > 0:
        priors = [value / total for value in priors]
    return worlds, priors


def public_confirmed_roles(game: dict) -> Dict[int, str]:
    """Return roles explicitly revealed by public game mechanics."""
    facts = {}
    for phase in game.get("phases", []):
        for event in phase.get("events", []):
            role, player = None, None
            if event.get("type") == "werewolf_suicide":
                role, player = "werewolf", event.get("player_id")
            elif (event.get("type") == "hunter_shoot"
                  and event.get("player_id") is not None):
                role, player = "hunter", event.get("player_id")
            if player is not None:
                player = int(player)
                if player in facts and facts[player] != role:
                    raise ValueError("contradictory public role facts")
                facts[player] = role
        for event in phase.get("public_events", []):
            result = str(event.get("result") or "")
            if (event.get("action") != "role_reveal"
                    or not result.startswith("confirmed_role:")):
                continue
            player = event.get("target")
            role = result.split(":", 1)[1]
            if player is None or role not in get_roles(game):
                raise ValueError("invalid public role reveal")
            player = int(player)
            if player in facts and facts[player] != role:
                raise ValueError("contradictory public role facts")
            facts[player] = role
    return facts


def public_timeline_rows(game: dict, speeches: List[dict],
                         include_deaths: bool = True) -> List[dict]:
    """Render each public record once in the source phase order."""
    get_player_ids(game)
    grouped = {}
    for index, speech in enumerate(speeches):
        key = (speech.get("round"), speech.get("phase", ""))
        grouped.setdefault(key, []).append((index, speech))
    for rows in grouped.values():
        rows.sort(key=lambda item: (
            item[1].get("turn", 0), item[1].get("sequence_index", 10**9),
            item[0]))

    timeline, seen_eliminations = [], set()

    def add(rnd, phase, kind, text, speaker=None):
        timeline.append({"round": rnd, "phase": phase, "kind": kind,
                         "speaker": speaker, "text": text})

    def add_speech(rnd, phase, speech, last_words=False):
        speaker = int(speech.get("speaker"))
        label = "遗言" if last_words else "发言"
        add(rnd, phase, "speech", f"P{speaker}{label}：{speech.get('text', '')}",
            speaker)

    def add_event(rnd, phase, event):
        kind = event.get("type", "unknown")
        pid, target = event.get("player_id"), event.get("target")
        if kind == "death":
            if include_deaths:
                cause = event.get("cause")
                add(rnd, phase, "event", f"P{pid}死亡，原因="
                    + (common.public_death_cause(cause)
                       if cause is not None else "未知"))
        elif kind == "elimination":
            key = (rnd, pid)
            if key not in seen_eliminations:
                seen_eliminations.add(key)
                add(rnd, phase, "event", f"P{pid}被放逐")
        elif kind == "werewolf_suicide":
            add(rnd, phase, "event", f"P{pid}自爆并公开确认为狼人")
        elif kind == "hunter_shoot":
            actor = f"猎人P{pid}" if pid is not None else "有猎人"
            add(rnd, phase, "event", f"{actor}开枪带走P{target}")
        elif kind != "last_words":
            add(rnd, phase, "event",
                json.dumps(event, ensure_ascii=False, sort_keys=True))

    for phase in sorted(game.get("phases", []), key=lambda p: p.get("seq", 0)):
        rnd, phase_name = phase.get("round", 0), phase.get("phase", "")
        key = (rnd, phase_name)
        phase_speeches = grouped.pop(key, [])
        if game.get("game_type", "werewolf") != "werewolf":
            seen_text = set()
            for event in phase.get("public_events", []):
                content = str(event.get("content") or "").strip()
                if not content or content in seen_text:
                    continue
                seen_text.add(content)
                action = event.get("action")
                agent, target = event.get("agent"), event.get("target")
                if action == "vote" and str(agent).startswith("P"):
                    text = f"{agent} voted for P{target}"
                    try:
                        speaker = int(str(agent)[1:])
                    except ValueError:
                        speaker = None
                elif action == "role_reveal":
                    role = str(event.get("result") or "").split(":", 1)[-1]
                    text = f"P{target} identity publicly revealed as {role}"
                    speaker = None
                else:
                    text, speaker = content, None
                add(rnd, phase_name, "event", text, speaker)
            for _, speech in phase_speeches:
                speaker = int(speech.get("speaker"))
                add(rnd, phase_name, "speech",
                    f"P{speaker} says: {speech.get('text', '')}", speaker)
            continue
        if phase_name == "DAY_ANNOUNCE":
            events = phase.get("events", [])
            if phase.get("message") and not any(
                    event.get("type") == "death" for event in events):
                add(rnd, phase_name, "event", phase["message"])
            for event in events:
                add_event(rnd, phase_name, event)
        elif phase_name in ("VOTING", "PK_VOTING"):
            for vote in phase.get("votes", []):
                add(rnd, phase_name, "event",
                    f"P{vote.get('voter_id')}投票P{vote.get('target')}")
            eliminated = phase.get("result", {}).get("eliminated")
            if eliminated is not None:
                seen_eliminations.add((rnd, eliminated))
                add(rnd, phase_name, "event", f"P{eliminated}被放逐")
        elif phase_name == "DAY_RESULT":
            unused = list(phase_speeches)
            for event in phase.get("events", []):
                if event.get("type") == "last_words":
                    player_id = event.get("player_id")
                    match = next((item for item in unused
                                  if item[1].get("speaker") == player_id), None)
                    if match is not None:
                        unused.remove(match)
                        add_speech(rnd, phase_name, match[1], last_words=True)
                    elif event.get("speech"):
                        add(rnd, phase_name, "speech",
                            f"P{player_id}遗言：{event['speech']}", player_id)
                else:
                    add_event(rnd, phase_name, event)
            phase_speeches = unused

        for _, speech in phase_speeches:
            add_speech(rnd, phase_name, speech)

    for rows in grouped.values():
        for _, speech in rows:
            add_speech(speech.get("round", 0), speech.get("phase", ""), speech)
    return timeline


def build_game_context(game: dict, speeches: List[dict],
                       include_deaths: bool = True) -> str:
    player_ids = get_player_ids(game)
    counts = get_role_counts(game)
    timeline = public_timeline_rows(game, speeches, include_deaths)
    if game.get("game_type", "werewolf") != "werewolf":
        spec = game_spec(game)
        options = get_role_count_options(game)
        descriptions = [", ".join(
            f"{count} {spec.role_label_map.get(role, role)}"
            for role, count in option.items()) for option in options]
        lines = [f"[round {row['round']}/{row['phase']}] {row['text']}"
                 for row in timeline]
        parts = [f"Game: {spec.display_name}",
                 f"Public rules: {spec.public_rule_summary}",
                 f"Configuration: {len(player_ids)} players; public quota "
                 f"options: {' OR '.join(descriptions)}",
                 f"Canonical roles: {', '.join(spec.roles)}",
                 f"Players: {', '.join(f'P{pid}' for pid in player_ids)}",
                 f"There are {len(speeches)} public utterances.",
                 "\n=== Public timeline ===", "\n".join(lines),
                 "=== End public record ==="]
        return "\n".join(parts)
    description = "、".join(
        f"{count}名{EN2CN.get(role, role)}" for role, count in counts.items())
    lines = [f"[第{row['round']}轮/{row['phase']}] {row['text']}"
             for row in timeline]
    parts = [f"游戏配置：{len(player_ids)}人局（{description}）",
             f"玩家列表：{', '.join(f'P{pid}' for pid in player_ids)}"]
    parts.extend([f"共 {len(speeches)} 条公开发言。", "\n=== 公开时间线 ===",
                  "\n".join(lines), "=== 日志结束 ==="])
    return "\n".join(parts)


def output_format_instruction(game=None) -> str:
    if game and game.get("game_type", "werewolf") != "werewolf":
        roles = ", ".join(get_roles(game))
        return ("Return one JSON object mapping every P<n> player to a "
                f"canonical role. Legal role values: {roles}. Return JSON only.")
    return ("请输出每个玩家的最终角色推断，格式为 JSON：\n"
            '{"P1": "预言家", "P2": "狼人", ...}\n'
            "合法角色值：狼人 / 预言家 / 女巫 / 猎人 / 平民\n"
            "只输出 JSON 对象，不要任何其他文字。")


def complete_legal_assignment(predictions: Dict[int, str], game: dict):
    """Project a partial preference map onto a legal assignment.

    This helper is useful for constrained probabilistic decoding.  It must not
    be used to repair CoT/ReAct text: doing so turns an unparsable answer into
    an apparently successful prediction.
    """
    player_ids = get_player_ids(game)
    fixed = public_confirmed_roles(game)
    if set(fixed) - set(player_ids) or any(role not in get_roles(game)
                                           for role in fixed.values()):
        raise ValueError("invalid public role facts")
    worlds, _ = enumerate_legal_worlds(game, fixed)
    if not worlds:
        raise ValueError("no legal role assignment exists")
    return max(worlds, key=lambda world: sum(
        world[player] == predictions.get(player) for player in player_ids))


def require_complete_legal_assignment(predictions: Dict[int, str], game: dict,
                                      method: str) -> Dict[int, str]:
    """Accept an LLM hard answer only when it is already complete and legal."""
    player_ids = get_player_ids(game)
    expected_players = set(player_ids)
    parsed_players = set(predictions)
    missing = sorted(expected_players - parsed_players)
    extra = sorted(parsed_players - expected_players)
    options = get_role_count_options(game)
    actual_counts = Counter(
        role for player, role in predictions.items()
        if player in expected_players)
    quota_valid = any(actual_counts == Counter(option) for option in options)
    quota_mismatches = {} if quota_valid else {
        role: {"allowed": [option.get(role, 0) for option in options],
               "actual": actual_counts.get(role, 0)}
        for role in get_roles(game)}
    fixed = public_confirmed_roles(game)
    public_fact_conflicts = {
        player: {"expected": role, "actual": predictions.get(player)}
        for player, role in fixed.items()
        if predictions.get(player) != role
    }
    if missing or extra:
        raise BaselineOutputError(
            method, "incomplete_player_assignment",
            parsed_players=sorted(parsed_players), missing_players=missing,
            extra_players=extra, quota_mismatches=quota_mismatches)
    if quota_mismatches:
        raise BaselineOutputError(
            method, "role_quota_mismatch",
            parsed_players=sorted(parsed_players), missing_players=[],
            extra_players=[], quota_mismatches=quota_mismatches)
    if public_fact_conflicts:
        raise BaselineOutputError(
            method, "public_role_fact_conflict",
            public_fact_conflicts=public_fact_conflicts)
    return {player: predictions[player] for player in player_ids}


def require_or_repair_assignment(predictions, game, method, api_key,
                                 messages, llm_call):
    """Validate a hard answer, with one explicit public-only repair request."""
    try:
        return require_complete_legal_assignment(
            predictions, game, method), {"legalization_repair": False}
    except BaselineOutputError as initial:
        repair = {
            "task": "仅修复候选分配的完整性、公开角色配额和公开确定身份；不要使用隐藏身份",
            "players": [f"P{pid}" for pid in get_player_ids(game)],
            "public_confirmed_roles": {
                f"P{pid}": role
                for pid, role in public_confirmed_roles(game).items()
            },
            "candidate": {f"P{pid}": role
                          for pid, role in predictions.items()},
            "validation_error": initial.diagnostics,
            "output": "只输出一个完整JSON对象，键为P1等玩家，值为角色",
        }
        options = get_role_count_options(game)
        repair["role_counts" if len(options) == 1
               else "role_count_options"] = (options[0] if len(options) == 1
                                               else options)
        repaired_text = llm_call(
            [*messages, {"role": "user", "content": json.dumps(
                repair, ensure_ascii=False)}],
            api_key, json_mode=True, max_tokens=1024)
        repaired = parse_role_assignment(repaired_text or "", game)
        try:
            legal = require_complete_legal_assignment(repaired, game, method)
        except BaselineOutputError as final:
            if set(repaired) == set(get_player_ids(game)):
                return complete_legal_assignment(repaired, game), {
                    "legalization_repair": True,
                    "legalization_projection": True,
                    "initial_failure_reason": initial.diagnostics["reason"],
                    "repair_failure_reason": final.diagnostics["reason"],
                }
            final.diagnostics.update({
                "legalization_repair": True,
                "initial_failure_reason": initial.diagnostics["reason"],
            })
            raise
        return legal, {
            "legalization_repair": True,
            "legalization_projection": False,
            "initial_failure_reason": initial.diagnostics["reason"],
        }


def decode_beliefs(beliefs, game):
    player_ids = get_player_ids(game)
    worlds, _ = enumerate_legal_worlds(game)
    fixed = public_confirmed_roles(game)
    worlds = [world for world in worlds
              if all(world.get(player) == role for player, role in fixed.items())]
    if not worlds:
        raise ValueError("no legal role assignment exists")
    return max(worlds, key=lambda world: sum(
        math.log(max(1e-12, float(beliefs.get(pid, {}).get(role, 0.0))))
        for pid, role in world.items()))
