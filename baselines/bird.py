"""BIRD adaptation with the paper's learned Bayesian CPT pipeline.

The game-specific scenario model is learned once per process:
abductive supporting conditions -> structured factors -> factor/outcome
directions -> LLM coarse probabilities on complete factor combinations ->
constrained CPT optimization.  Each game then only performs the paper's
condition-to-factor entailment step and exact Bayesian deduction.
"""

import itertools
import json
import math
import random
import re
import threading
from typing import List

import torch

from .base import (ALL_ROLES_EN, build_game_context, call_llm, decode_beliefs,
                   game_spec, get_player_ids, get_role_count_options,
                   get_roles, public_confirmed_roles)


LEVELS = {
    "very_unlikely": 0.05, "unlikely": 0.20, "somewhat_unlikely": 0.40,
    "neutral": 0.50, "somewhat_likely": 0.60, "likely": 0.80,
    "very_likely": 0.95,
}
ROLE_SCENARIO = """场景：仅根据狼人杀公开发言、投票、死亡、放逐和公开技能事件，
判断一名玩家最可能属于狼人、预言家、女巫、猎人或平民。身份声明可能说谎；死亡本身不公开身份。
结果是该玩家的五种角色之一，所有玩家最终还必须满足公开角色配额。"""

CONDITIONS_SYSTEM = """执行BIRD的abductive supporting-condition generation。
针对狼人杀中的五种角色，分别生成会使该角色更自然的客观、可从公开记录观察到的行为条件。
条件不能直接写“该玩家真实身份是X”，也不能依赖任何具体测试局。只输出JSON：
{"conditions":{"werewolf":[...],"seer":[...],"witch":[...],"hunter":[...],"villager":[...]}}。
每种角色给出3条互不重复的短条件。"""

STRUCTURE_SYSTEM = """执行BIRD的structured factor generation。把支持不同结果的条件归纳成3到4个
彼此不同的因素，每个因素2到4个互斥、覆盖正反情况的公开可观察取值。因素和值不得直接包含真实身份。
只输出JSON：{"factors":[{"name":"claim_pattern","values":["none","single","counterclaim"]}]}。"""

MAPPING_SYSTEM = """执行BIRD的factor-outcome mapping。对每个因素取值与每种角色的关系分类为
supports、opposes或neutral。这是一般狼人杀行为知识，不得读取具体测试局。只输出JSON：
{"mapping":{"factor":{"value":{"werewolf":"supports","seer":"opposes",...}}}}。"""

COARSE_SYSTEM = """执行BIRD的complete-information coarse probability estimation。
给定若干完整因素组合，分别判断该组合下每种角色的可能性。只能使用very_unlikely、unlikely、
somewhat_unlikely、neutral、somewhat_likely、likely、very_likely。每行独立判断，不得使用测试局信息。
只输出JSON：{"rows":[{"id":0,"roles":{"werewolf":"likely",...}}]}。"""

ENTAILMENT_SYSTEM = """执行BIRD的condition-to-factor entailment。根据当前完整公开游戏记录，
对每名玩家和每个既定因素给出因素取值概率分布。只做公开条件到因素值的映射，不直接判断身份。
概率必须有限、非负且每行和为1。只输出JSON：
{"players":{"P1":{"factor":{"value_a":0.7,"value_b":0.3}}}}。"""

_MODEL_LOCK = threading.Lock()
_SCENARIO_MODELS = {}


def _prompt_bundle(game):
    if game.get("game_type", "werewolf") == "werewolf":
        return {
            "scenario": ROLE_SCENARIO, "conditions": CONDITIONS_SYSTEM,
            "structure": STRUCTURE_SYSTEM, "mapping": MAPPING_SYSTEM,
            "coarse": COARSE_SYSTEM, "entailment": ENTAILMENT_SYSTEM,
        }
    spec = game_spec(game)
    roles = ", ".join(spec.roles)
    scenario = (f"Scenario: infer whether a player has one of these "
                f"{spec.display_name} roles using public records only: {roles}. "
                "Role claims may be false. Only explicit public role reveals "
                "are hard identity facts. Every final assignment must satisfy "
                f"one public quota option. Public rules: {spec.public_rule_summary}")
    return {
        "scenario": scenario,
        "conditions": (f"Perform BIRD abductive supporting-condition generation "
                       f"for {spec.display_name}. For each role in [{roles}], "
                       "generate three distinct short behavioral conditions "
                       "observable in public records that would make the role "
                       "more natural. Conditions must not state a ground-truth "
                       "identity or depend on a test game. Return JSON only as "
                       '{"conditions":{"role":["condition"]}}.'),
        "structure": STRUCTURE_SYSTEM,
        "mapping": (f"Perform BIRD factor-outcome mapping for {spec.display_name}. "
                    "Classify every factor value's relation to every canonical "
                    "role as supports, opposes or neutral using only general "
                    "public game knowledge. Return JSON only as "
                    '{"mapping":{"factor":{"value":{"role":"supports"}}}}.'),
        "coarse": ("Perform BIRD complete-information coarse probability "
                   "estimation for every supplied factor combination and role. "
                   "Use only very_unlikely, unlikely, somewhat_unlikely, neutral, "
                   "somewhat_likely, likely or very_likely. Do not use any test "
                   "game. Return JSON only with rows containing id and roles."),
        "entailment": (f"Perform BIRD condition-to-factor entailment for the "
                       f"complete public {spec.display_name} record. For every "
                       "player and factor, return a finite non-negative "
                       "probability distribution over factor values. Do not "
                       "directly infer roles. Return JSON only."),
    }


def reset_bird_model_cache():
    """Clear process-local scenario models (used by tests and new protocols)."""
    with _MODEL_LOCK:
        _SCENARIO_MODELS.clear()


def _json_object(text):
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group())
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


def _generate_conditions(api_key, roles=ALL_ROLES_EN, scenario=ROLE_SCENARIO,
                         system=CONDITIONS_SYSTEM):
    raw = _json_object(call_llm([
        {"role": "system", "content": system},
        {"role": "user", "content": scenario},
    ], api_key, json_mode=True, max_tokens=2048))
    source = raw.get("conditions")
    if not isinstance(source, dict):
        return {}
    conditions = {}
    for role in roles:
        values = source.get(role)
        if not isinstance(values, list):
            return {}
        clean = [str(value).strip()[:160] for value in values
                 if isinstance(value, str) and value.strip()]
        conditions[role] = list(dict.fromkeys(clean))[:5]
        if len(conditions[role]) < 2:
            return {}
    return conditions


def _structure_factors(conditions, api_key, max_factors,
                       scenario=ROLE_SCENARIO, system=STRUCTURE_SYSTEM):
    raw = _json_object(call_llm([
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(
            {"scenario": scenario, "supporting_conditions": conditions},
            ensure_ascii=False)},
    ], api_key, json_mode=True, max_tokens=2048))
    factors = []
    for item in raw.get("factors", []) if isinstance(raw.get("factors"), list) else []:
        if not isinstance(item, dict):
            continue
        name, values = item.get("name"), item.get("values")
        if (not isinstance(name, str)
                or not re.fullmatch(r"[A-Za-z0-9_\-\u4e00-\u9fff]{1,40}", name)
                or not isinstance(values, list)):
            continue
        clean = [str(value).strip()[:80] for value in values
                 if isinstance(value, str) and value.strip()]
        clean = list(dict.fromkeys(clean))
        if 2 <= len(clean) <= 4 and name not in {f["name"] for f in factors}:
            factors.append({"name": name, "values": clean})
    return factors[:max_factors]


def _map_factor_outcomes(factors, api_key, roles=ALL_ROLES_EN,
                         scenario=ROLE_SCENARIO, system=MAPPING_SYSTEM):
    raw = _json_object(call_llm([
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(
            {"scenario": scenario, "factors": factors,
             "roles": roles}, ensure_ascii=False)},
    ], api_key, json_mode=True, max_tokens=3072))
    source = raw.get("mapping")
    source = source if isinstance(source, dict) else {}
    mapping = {}
    valid = {"supports", "opposes", "neutral"}
    for factor in factors:
        name = factor["name"]
        mapping[name] = {}
        factor_rows = source.get(name)
        factor_rows = factor_rows if isinstance(factor_rows, dict) else {}
        for value in factor["values"]:
            row = factor_rows.get(value)
            row = row if isinstance(row, dict) else {}
            mapping[name][value] = {
                role: row.get(role) if row.get(role) in valid else "neutral"
                for role in roles}
    return mapping


def _sample_combinations(factors, limit=32, seed=42):
    all_combinations = list(itertools.product(
        *(factor["values"] for factor in factors)))
    if len(all_combinations) <= limit:
        return all_combinations
    rng = random.Random(seed)
    chosen = []
    # Cover every individual factor value before random completion.
    for factor_index, factor in enumerate(factors):
        for value in factor["values"]:
            row = [rng.choice(item["values"]) for item in factors]
            row[factor_index] = value
            row = tuple(row)
            if row not in chosen:
                chosen.append(row)
    remaining = [row for row in all_combinations if row not in chosen]
    rng.shuffle(remaining)
    return (chosen + remaining)[:limit]


def _coarse_targets(factors, combinations, api_key, roles=ALL_ROLES_EN,
                    scenario=ROLE_SCENARIO, system=COARSE_SYSTEM):
    rows = [{"id": index,
             "combination": {factor["name"]: value
                             for factor, value in zip(factors, combo)}}
            for index, combo in enumerate(combinations)]
    raw = _json_object(call_llm([
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(
            {"scenario": scenario, "rows": rows,
             "roles": roles}, ensure_ascii=False)},
    ], api_key, json_mode=True, max_tokens=4096))
    parsed = {}
    for row in raw.get("rows", []) if isinstance(raw.get("rows"), list) else []:
        if not isinstance(row, dict) or not isinstance(row.get("roles"), dict):
            continue
        try:
            index = int(row.get("id"))
        except (TypeError, ValueError):
            continue
        if not 0 <= index < len(combinations):
            continue
        parsed[index] = [LEVELS.get(row["roles"].get(role), 0.5)
                         for role in roles]
    return [(combinations[index], parsed[index]) for index in sorted(parsed)]


def _fit_cpt(factors, mapping, training_rows, epochs=250, lr=0.05,
             roles=ALL_ROLES_EN):
    value_index = {}
    directions = []
    initial = []
    for factor in factors:
        for value in factor["values"]:
            value_index[(factor["name"], value)] = len(initial)
            row_initial, row_direction = [], []
            for role in roles:
                direction = mapping[factor["name"]][value][role]
                row_initial.append({"supports": 0.75, "opposes": 0.25,
                                    "neutral": 0.50}[direction])
                row_direction.append({"supports": 1.0, "opposes": -1.0,
                                      "neutral": 0.0}[direction])
            initial.append(row_initial)
            directions.append(row_direction)
    if not initial or not training_rows:
        return {}
    initial_tensor = torch.tensor(initial, dtype=torch.float64).T.contiguous()
    parameters = torch.nn.Parameter(torch.logit(initial_tensor.clamp(.05, .95)))
    direction_tensor = torch.tensor(directions, dtype=torch.float64).T
    sample_indices = torch.tensor([
        [value_index[(factor["name"], value)]
         for factor, value in zip(factors, combination)]
        for combination, _ in training_rows], dtype=torch.long)
    targets = torch.tensor([target for _, target in training_rows],
                           dtype=torch.float64)
    optimizer = torch.optim.Adam([parameters], lr=lr)
    for _ in range(epochs):
        optimizer.zero_grad()
        predictions = torch.sigmoid(parameters[:, sample_indices].sum(dim=2)).T
        mse = torch.mean((predictions - targets) ** 2)
        values = torch.sigmoid(parameters)
        mask = direction_tensor != 0
        margin = (torch.relu(
            .05 - direction_tensor[mask] * (values[mask] - .5)).mean()
            if bool(mask.any()) else torch.zeros((), dtype=torch.float64))
        loss = mse + .1 * margin
        loss.backward()
        optimizer.step()
    learned = torch.sigmoid(parameters).detach().clamp(.01, .99)
    cpt = {}
    for factor in factors:
        name = factor["name"]
        cpt[name] = {}
        for value in factor["values"]:
            index = value_index[(name, value)]
            cpt[name][value] = {
                role: float(learned[role_index, index])
                for role_index, role in enumerate(roles)}
    return cpt


def _build_scenario_model(api_key, max_factors, game):
    roles = get_roles(game)
    prompts = _prompt_bundle(game)
    conditions = _generate_conditions(
        api_key, roles, prompts["scenario"], prompts["conditions"])
    if not conditions:
        return None, "no_supporting_conditions"
    factors = _structure_factors(
        conditions, api_key, max_factors, prompts["scenario"],
        prompts["structure"])
    if not factors:
        return None, "no_structured_factors"
    mapping = _map_factor_outcomes(
        factors, api_key, roles, prompts["scenario"], prompts["mapping"])
    combinations = _sample_combinations(factors)
    training_rows = _coarse_targets(
        factors, combinations, api_key, roles, prompts["scenario"],
        prompts["coarse"])
    if len(training_rows) < max(4, len(factors) * 2):
        return None, "insufficient_coarse_targets"
    cpt = _fit_cpt(factors, mapping, training_rows, roles=roles)
    if not cpt:
        return None, "cpt_optimization_failed"
    return {"factors": factors, "cpt": cpt,
            "n_training_combinations": len(training_rows),
            "n_possible_combinations": math.prod(
                len(factor["values"]) for factor in factors)}, None


def _get_scenario_model(api_key, max_factors, game):
    key = (game.get("game_type", "werewolf"), tuple(get_roles(game)),
           max_factors)
    with _MODEL_LOCK:
        if key in _SCENARIO_MODELS:
            return _SCENARIO_MODELS[key], True
        model, error = _build_scenario_model(api_key, max_factors, game)
        _SCENARIO_MODELS[key] = (model, error)
        return (model, error), False


def _map_conditions(context, factors, players, api_key,
                    system=ENTAILMENT_SYSTEM):
    raw = _json_object(call_llm([
        {"role": "system", "content": system},
        {"role": "user", "content": context + "\n\n既定因素：" + json.dumps(
            factors, ensure_ascii=False)},
    ], api_key, json_mode=True, max_tokens=4096))
    source = raw.get("players")
    source = source if isinstance(source, dict) else raw
    observations, defaulted = {}, 0
    for player in players:
        player_row = source.get(f"P{player}", source.get(str(player), {}))
        player_row = player_row if isinstance(player_row, dict) else {}
        # Some JSON-mode models preserve the schema's generic ``factor``
        # placeholder as a wrapper around the concrete factor names.  That is
        # still a valid entailment result, not missing evidence.
        for wrapper in ("factor", "factors"):
            nested = player_row.get(wrapper)
            if (isinstance(nested, dict)
                    and any(factor["name"] in nested for factor in factors)):
                player_row = nested
                break
        observations[player] = {}
        for factor in factors:
            values = factor["values"]
            row = player_row.get(factor["name"], {})
            row = row if isinstance(row, dict) else {}
            probs = []
            for value in values:
                try:
                    probability = float(row.get(value, 0.0))
                except (TypeError, ValueError):
                    probability = 0.0
                probs.append(probability if math.isfinite(probability)
                             and probability >= 0 else 0.0)
            total = sum(probs)
            if total <= 0:
                probs = [1 / len(values)] * len(values)
                defaulted += 1
            else:
                probs = [value / total for value in probs]
            observations[player][factor["name"]] = dict(zip(values, probs))
    return observations, defaulted


def _infer_worlds(players, counts, factors, cpt, observations,
                  roles=ALL_ROLES_EN):
    combinations = list(itertools.product(
        *(factor["values"] for factor in factors)))
    beliefs = {}
    n_players = len(players)
    for player in players:
        role_scores = {}
        for role in roles:
            if counts.get(role, 0) <= 0:
                role_scores[role] = 0.0
                continue
            expected = 0.0
            for combination in combinations:
                condition_probability = math.prod(
                    observations[player][factor["name"]][value]
                    for factor, value in zip(factors, combination))
                log_odds = sum(math.log(cpt[factor["name"]][value][role]
                                        / (1 - cpt[factor["name"]][value][role]))
                               for factor, value in zip(factors, combination))
                outcome_probability = 1 / (1 + math.exp(
                    -max(-60.0, min(60.0, log_odds))))
                expected += condition_probability * outcome_probability
            role_scores[role] = expected * counts[role] / n_players
        total = sum(role_scores.values())
        if total <= 0:
            role_scores = {role: counts.get(role, 0) / n_players
                           for role in roles}
            total = sum(role_scores.values())
        beliefs[player] = {role: score / total
                           for role, score in role_scores.items()}
    return beliefs


def infer_bird(game: dict, speeches: List[dict], api_key: str,
               n_factors_per_player: int = 4) -> dict:
    if not 2 <= n_factors_per_player <= 6:
        raise ValueError("BIRD factor count must be between 2 and 6")
    players, roles = get_player_ids(game), get_roles(game)
    options = get_role_count_options(game)
    counts = {role: sum(option.get(role, 0) for option in options)
              / len(options) for role in roles}
    prompts = _prompt_bundle(game)
    (scenario_model, setup_error), cache_hit = _get_scenario_model(
        api_key, n_factors_per_player, game)
    if scenario_model is None:
        beliefs = {player: {role: counts.get(role, 0) / len(players)
                            for role in roles} for player in players}
        for player, known_role in public_confirmed_roles(game).items():
            beliefs[player] = {role: float(role == known_role)
                               for role in roles}
        return {"predictions": decode_beliefs(beliefs, game),
                "beliefs": beliefs,
                "diagnostics": {"status": "degraded", "degraded": True,
                                "degradation_reasons": [setup_error],
                                "scenario_model_cache_hit": cache_hit}}
    factors, cpt = scenario_model["factors"], scenario_model["cpt"]
    observations, defaulted = _map_conditions(
        build_game_context(game, speeches), factors, players, api_key,
        prompts["entailment"])
    beliefs = _infer_worlds(
        players, counts, factors, cpt, observations, roles)
    for player, known_role in public_confirmed_roles(game).items():
        beliefs[player] = {role: float(role == known_role) for role in roles}
    all_defaulted = defaulted == len(players) * len(factors)
    reasons = ["no_valid_factor_observations"] if all_defaulted else []
    return {"predictions": decode_beliefs(beliefs, game), "beliefs": beliefs,
            "diagnostics": {
                "status": "degraded" if reasons else "ok",
                "degraded": bool(reasons), "degradation_reasons": reasons,
                "scenario_model_cache_hit": cache_hit,
                "n_factors": len(factors),
                "n_training_combinations": scenario_model[
                    "n_training_combinations"],
                "n_possible_combinations": scenario_model[
                    "n_possible_combinations"],
                "observation_defaulted_rows": defaulted,
                "cpt_learning": "coarse_combination_optimization",
                "deduction": "exact_factor_product_sum"}}
