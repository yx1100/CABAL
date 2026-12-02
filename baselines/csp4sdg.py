"""CSP4SDG adaptation (Xu et al., AAAI 2026).

Faithful core: four constraint classes, hard-world filtering, conditional
assertions/hypotheses, information-gain weights, and the official
multiplicative/additive posterior scoring rule.
"""

import json
import math
import re
from typing import List

from .base import (ALL_ROLES_EN, build_game_context, call_llm,
                   enumerate_legal_worlds, game_spec, get_player_ids,
                   get_roles, public_confirmed_roles)
from .solver import marginalize


SYSTEM = """你是CSP4SDG的语言约束提取器。把完整狼人杀公开时间线中的玩家语言转换为软约束。
系统可验证的Evidence/Phenomenon由程序从游戏事件构造，你不得从身份声明、查验声明、遗言、
死亡或放逐中创造硬身份事实。只输出JSON对象：
{"assertions":[{"speaker":1,"subject":2,"op":"role_is","role":"werewolf"}],
 "hypotheses":[{"speaker":3,"subject":2,"op":"role_not","role":"seer"}]}。
Assertion仅表示明确断言、自称或明确查验声明；Hypothesis表示猜测、弱怀疑、维护或投票倾向。
role只能是werewolf/seer/witch/hunter/villager，op只能是role_is/role_not。
逐条保留可解释的约束，不要根据整局记录直接推断任何隐藏身份。"""

EXAMPLE_USER = """公开记录：[第1轮] P1：我是预言家，P2是查杀。P3：我觉得P1可能是假预言家。"""
EXAMPLE_ASSISTANT = """{"assertions":[
{"speaker":1,"subject":1,"op":"role_is","role":"seer"},
{"speaker":1,"subject":2,"op":"role_is","role":"werewolf"}],
"hypotheses":[{"speaker":3,"subject":1,"op":"role_not","role":"seer"}]}"""


def _cross_game_prompts(game):
    spec = game_spec(game)
    system = f"""You are CSP4SDG's language-constraint extractor for {spec.display_name}. Convert player language in the complete public timeline into soft constraints. Program code constructs Evidence/Phenomenon only from verified public mechanics; never create hard identity facts from claims, deaths, votes or outcomes. Return JSON only: {{"assertions":[{{"speaker":1,"subject":2,"op":"role_is","role":"{spec.roles[0]}"}}],"hypotheses":[]}}. Assertion means an explicit claim; Hypothesis means suspicion, uncertainty, defense or voting tendency. role must be one of {', '.join(spec.roles)} and op must be role_is or role_not. Public rules: {spec.public_rule_summary}"""
    example_user = (f"Public record: P1 says 'I am {spec.roles[0]}'. "
                    f"P2 says 'P1 may not be {spec.roles[0]}'.")
    example_assistant = json.dumps({
        "assertions": [{"speaker": 1, "subject": 1, "op": "role_is",
                        "role": spec.roles[0]}],
        "hypotheses": [{"speaker": 2, "subject": 1, "op": "role_not",
                        "role": spec.roles[0]}]}, separators=(",", ":"))
    return system, example_user, example_assistant


def _parse(text, players, roles=ALL_ROLES_EN):
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return []
    try:
        payload = json.loads(match.group())
    except json.JSONDecodeError:
        return []
    clean = []
    if not isinstance(payload, dict):
        return clean
    rows = [(kind, item)
            for key, kind in (("assertions", "assertion"),
                              ("hypotheses", "hypothesis"))
            for item in (payload.get(key) or [])]
    for kind, item in rows:
        if not isinstance(item, dict):
            continue
        subject, speaker = item.get("subject"), item.get("speaker")
        role, op = item.get("role"), item.get("op", "role_is")
        if (subject not in players or role not in roles
                or op not in {"role_is", "role_not"}):
            continue
        if speaker not in players:
            continue
        clean.append({"type": kind, "speaker": speaker, "subject": subject,
                      "role": role, "op": op})
    return clean


def extract_constraints(game: dict, speeches: List[dict], api_key: str) -> List[dict]:
    if game.get("game_type", "werewolf") == "werewolf":
        system, example_user, example_assistant = (
            SYSTEM, EXAMPLE_USER, EXAMPLE_ASSISTANT)
    else:
        system, example_user, example_assistant = _cross_game_prompts(game)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": example_user},
        {"role": "assistant", "content": example_assistant},
        {"role": "user", "content": build_game_context(game, speeches)},
    ]
    soft = _parse(call_llm(messages, api_key, json_mode=True),
                  set(get_player_ids(game)), get_roles(game))
    hard = [{"type": "evidence", "subject": player, "role": role,
             "op": "role_is", "source": "verified_public_mechanic"}
            for player, role in public_confirmed_roles(game).items()]
    return hard + soft


def _predicate(constraint):
    subject, role = constraint["subject"], constraint["role"]
    if constraint["op"] == "role_is":
        return lambda world: world[subject] == role
    return lambda world: world[subject] != role


def _conditional(constraint, good_roles):
    predicate, speaker = _predicate(constraint), constraint["speaker"]
    return lambda world: world[speaker] not in good_roles or predicate(world)


def _binary_entropy(probability):
    if probability <= 0.0 or probability >= 1.0:
        return 0.0
    return -probability * math.log2(probability) - (1 - probability) * math.log2(1 - probability)


def infer_csp4sdg(game: dict, speeches: List[dict], api_key: str,
                  perspective: str = "objective") -> dict:
    if perspective != "objective":
        raise ValueError("CABAL comparison uses only the leak-free objective perspective")
    players, roles = get_player_ids(game), get_roles(game)
    constraints = extract_constraints(game, speeches, api_key)
    hard = [c for c in constraints if c["type"] in {"evidence", "phenomenon"}]
    all_worlds, all_priors = enumerate_legal_worlds(game)
    kept = [(world, prior) for world, prior in zip(all_worlds, all_priors)
            if all(_predicate(c)(world) for c in hard)]
    worlds = [world for world, _ in kept]
    priors = [prior for _, prior in kept]
    if not worlds:  # Invalid LLM hard constraints are rejected as a group.
        worlds, priors = all_worlds, all_priors

    good_roles = set(roles) - set(game_spec(game).adversary_roles)
    assertions = [_conditional(c, good_roles) for c in constraints
                  if c["type"] == "assertion"]
    hypotheses = [_conditional(c, good_roles) for c in constraints
                  if c["type"] == "hypothesis"]
    hypothesis_weights = []
    for predicate in hypotheses:
        p = sum(predicate(w) for w in worlds) / len(worlds)
        hypothesis_weights.append(_binary_entropy(p))

    log_scores = []
    for world, prior in zip(worlds, priors):
        satisfied_assertions = sum(predicate(world) for predicate in assertions)
        additive = sum(weight for predicate, weight in zip(hypotheses, hypothesis_weights)
                       if predicate(world))
        log_scores.append(math.log(max(prior, 1e-300))
                          + satisfied_assertions * math.log(10000.0)
                          + math.log1p(additive))
    peak = max(log_scores)
    raw = [math.exp(value - peak) for value in log_scores]
    total = sum(raw)
    probabilities = [value / total for value in raw]
    beliefs = marginalize(worlds, probabilities, players, roles)
    # Probability rows must explicitly cover every public role.
    beliefs = {pid: {role: beliefs[pid].get(role, 0.0) for role in roles}
               for pid in players}
    best_world = worlds[max(range(len(worlds)), key=probabilities.__getitem__)]
    degraded = not constraints
    return {"predictions": best_world, "beliefs": beliefs,
            "diagnostics": {
                "status": "degraded" if degraded else "ok",
                "degraded": degraded,
                "degradation_reasons": (["no_valid_constraints"]
                                        if degraded else []),
                "n_worlds": len(worlds),
                "n_constraints": len(constraints),
                "n_hard_constraints": len(hard),
                "n_assertions": len(assertions),
                "n_hypotheses": len(hypotheses),
                "ig_mode": "binary_entropy_official_default",
                "map_source": "maximum_posterior_world"}}
