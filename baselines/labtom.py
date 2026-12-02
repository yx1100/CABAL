"""Social-deduction adaptation of LaBToM's neuro-symbolic architecture.

Natural-language actions are parsed into a validated finite ELoT AST.  A
sequential Bayesian theory-of-mind model then tracks public beliefs, augments
them with role-conditioned private knowledge and goals, evaluates a rational
speech/action policy, and inverts that model over every legal role world.
"""

import json
import math
import re
from collections import defaultdict
from typing import List

from .base import (ALL_ROLES_EN, call_llm, enumerate_legal_worlds, game_spec,
                   get_player_ids, get_roles, public_confirmed_roles,
                   public_timeline_rows)
from .solver import marginalize


ELOT_SYSTEM = """把编号的狼人杀公开时间线中的玩家发言翻译为受限Epistemic Language of Thought。
只进行语义翻译，不推断真实身份。每个公式必须严格使用以下有限语法：
operator = asserts | believes | knows_that | uncertain_if；
proposition = role(subject, role) 或 not(role(subject, role))。
查验式确定陈述使用knows_that；弱判断使用believes；明确不确定使用uncertain_if；自称和强断言使用asserts。
只输出JSON：{"claims":[{"source_index":1,"operator":"believes","subject":2,
"role":"werewolf","polarity":"is","strength":0.7}]}。
source_index对应输入T编号；role只能是werewolf/seer/witch/hunter/villager；polarity只能is/is_not；
strength表示语言强度且范围0到1。不要翻译系统事件或投票，程序会直接处理它们。"""

ELOT_EXAMPLE_USER = """T1 [第1轮/DAY_DISCUSSION] P1发言：我是预言家，查验P2是狼人。
T2 [第1轮/DAY_DISCUSSION] P3发言：我不确定P2是不是狼。"""
ELOT_EXAMPLE_ASSISTANT = """{"claims":[
{"source_index":1,"operator":"asserts","subject":1,"role":"seer","polarity":"is","strength":1.0},
{"source_index":1,"operator":"knows_that","subject":2,"role":"werewolf","polarity":"is","strength":1.0},
{"source_index":2,"operator":"uncertain_if","subject":2,"role":"werewolf","polarity":"is","strength":0.5}]}"""

OPERATORS = {"asserts", "believes", "knows_that", "uncertain_if"}


def _claim_roles(game):
    roles = list(get_roles(game))
    if game.get("game_type", "werewolf") != "werewolf":
        roles += ["adversary", "cooperative"]
        if game.get("game_type") == "avalon_nlu":
            roles.append("merlin_or_morgana")
    return tuple(roles)


def _elot_prompts(game):
    if game.get("game_type", "werewolf") == "werewolf":
        return ELOT_SYSTEM, ELOT_EXAMPLE_USER, ELOT_EXAMPLE_ASSISTANT
    spec = game_spec(game)
    allowed = _claim_roles(game)
    system = f"""Translate player utterances in the numbered public {spec.display_name} timeline into a finite Epistemic Language of Thought. Translate semantics only; never infer ground-truth identities. Operators: asserts, believes, knows_that, uncertain_if. Propositions are role(subject, role) or not(role(subject, role)). Exact self-claims and strong allegations use asserts; weak judgments use believes; explicit uncertainty uses uncertain_if; use knows_that only when the speaker explicitly presents information as known. role must be one of {', '.join(allowed)}. adversary means any of {', '.join(spec.adversary_roles)}; cooperative means any other canonical role. source_index must reference a speech T row. strength is in [0,1]. Do not translate system events or votes; code handles them. Public rules: {spec.public_rule_summary}. Return JSON only as {{"claims":[{{"source_index":1,"operator":"believes","subject":2,"role":"adversary","polarity":"is","strength":0.7}}]}}."""
    example_user = ("T1 [round 1/DISCUSSION] P1 says: P2 is probably on the "
                    "adversary side.\nT2 [round 1/DISCUSSION] P3 says: I am "
                    f"{spec.roles[0]}.")
    example_assistant = json.dumps({"claims": [
        {"source_index": 1, "operator": "believes", "subject": 2,
         "role": "adversary", "polarity": "is", "strength": .7},
        {"source_index": 2, "operator": "asserts", "subject": 3,
         "role": spec.roles[0], "polarity": "is", "strength": 1.0},
    ]}, separators=(",", ":"))
    return system, example_user, example_assistant


def _json_object(text):
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group())
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


def _indexed_timeline(game, speeches):
    rows = public_timeline_rows(game, speeches)
    lines = [f"T{index} [第{row['round']}轮/{row['phase']}] {row['text']}"
             for index, row in enumerate(rows, 1)]
    return rows, "\n".join(lines)


def translate_to_elot(game, speeches, api_key):
    rows, timeline = _indexed_timeline(game, speeches)
    system, example_user, example_assistant = _elot_prompts(game)
    raw = _json_object(call_llm([
        {"role": "system", "content": system},
        {"role": "user", "content": example_user},
        {"role": "assistant", "content": example_assistant},
        {"role": "user", "content": timeline},
    ], api_key, json_mode=True, max_tokens=4096))
    players = set(get_player_ids(game))
    claims = []
    for claim in raw.get("claims", []) if isinstance(raw.get("claims"), list) else []:
        if not isinstance(claim, dict):
            continue
        try:
            source_index = int(claim.get("source_index"))
            strength = float(claim.get("strength", .5))
        except (TypeError, ValueError):
            continue
        if not 1 <= source_index <= len(rows):
            continue
        source = rows[source_index - 1]
        speaker = source.get("speaker")
        if (source.get("kind") != "speech" or speaker not in players
                or claim.get("operator") not in OPERATORS
                or claim.get("subject") not in players
                or claim.get("role") not in _claim_roles(game)
                or claim.get("polarity") not in {"is", "is_not"}
                or not math.isfinite(strength)):
            continue
        claims.append({
            "source_index": source_index, "speaker": speaker,
            "operator": claim["operator"], "subject": claim["subject"],
            "role": claim["role"], "polarity": claim["polarity"],
            "strength": max(.05, min(1.0, strength)), "kind": "speech",
        })
    claims.sort(key=lambda claim: claim["source_index"])
    return rows, claims


def _role_truth(world_role, claimed_role, spec):
    if claimed_role == "adversary":
        return world_role in spec.adversary_roles
    if claimed_role == "cooperative":
        return world_role not in spec.adversary_roles
    if claimed_role == "merlin_or_morgana":
        return world_role in {"merlin", "morgana"}
    return world_role == claimed_role


def _public_probability(public_beliefs, subject, role, spec):
    if role == "adversary":
        return sum(public_beliefs[subject].get(value, 0.0)
                   for value in spec.adversary_roles)
    if role == "cooperative":
        return sum(public_beliefs[subject].get(value, 0.0)
                   for value in spec.roles
                   if value not in spec.adversary_roles)
    if role == "merlin_or_morgana":
        return sum(public_beliefs[subject].get(value, 0.0)
                   for value in ("merlin", "morgana"))
    return public_beliefs[subject].get(role, 0.0)


def _subjective_probability(world, claim, public_beliefs, spec):
    speaker, subject, role = claim["speaker"], claim["subject"], claim["role"]
    speaker_role = world[speaker]
    # Agents know their own role; wolves know their team; a claimed seer check
    # is treated as private knowledge only in worlds where the speaker is seer.
    truth = float(_role_truth(world[subject], role, spec))
    if subject == speaker:
        probability = truth
    elif spec.game_type == "werewolf" and speaker_role == "werewolf" and role == "werewolf":
        probability = truth
    elif (spec.game_type == "werewolf"
          and claim["operator"] == "knows_that" and speaker_role == "seer"):
        probability = truth
    elif (spec.game_type == "mafia_ucb"
          and speaker_role in spec.adversary_roles):
        probability = truth
    elif spec.game_type == "avalon_nlu" and (
            (speaker_role == "merlin" and role in {"adversary", "cooperative"})
            or (speaker_role in spec.adversary_roles
                and role in {"adversary", "cooperative", "morgana", "assassin"})
            or (speaker_role == "percival" and role == "merlin_or_morgana")):
        probability = truth
    else:
        probability = _public_probability(public_beliefs, subject, role, spec)
    return probability if claim["polarity"] == "is" else 1 - probability


def _action_likelihood(world, claim, public_beliefs, rationality, spec):
    q = _subjective_probability(world, claim, public_beliefs, spec)
    speaker_role = world[claim["speaker"]]
    operator = claim["operator"]
    if spec.game_type == "werewolf":
        if operator == "uncertain_if":
            utility = 1.0 - 2.0 * abs(q - .5)
        elif speaker_role != "werewolf":
            utility = 2.0 * q - 1.0
            if operator == "believes":
                utility *= .75
            elif operator == "knows_that" and speaker_role != "seer":
                utility -= .5
        else:
            subject_is_wolf = world[claim["subject"]] == "werewolf"
            if claim["role"] == "werewolf":
                desired_polarity = "is_not" if subject_is_wolf else "is"
                utility = 1.0 if claim["polarity"] == desired_polarity else -1.0
            elif (claim["subject"] == claim["speaker"]
                  and claim["polarity"] == "is"):
                utility = .8 if claim["role"] != "werewolf" else -1.0
            else:
                utility = 1.0 - 2.0 * q
        base = 1.0 / (1.0 + math.exp(-rationality * utility))
        modality_weight = {"asserts": 1.0, "knows_that": 1.0,
                           "believes": .75, "uncertain_if": .5}[operator]
        return max(1e-8, base) ** (claim["strength"] * modality_weight)

    speaker_is_adversary = speaker_role in spec.adversary_roles
    if operator == "uncertain_if":
        utility = 1.0 - 2.0 * abs(q - .5)
    elif not speaker_is_adversary:
        utility = 2.0 * q - 1.0
        if operator == "believes":
            utility *= .75
    else:
        subject_is_adversary = world[claim["subject"]] in spec.adversary_roles
        claim_marks_adversary = (claim["role"] == "adversary"
                                 or claim["role"] in spec.adversary_roles)
        if claim_marks_adversary:
            desired_polarity = "is_not" if subject_is_adversary else "is"
            utility = 1.0 if claim["polarity"] == desired_polarity else -1.0
        elif (claim["subject"] == claim["speaker"]
              and claim["polarity"] == "is"):
            utility = .8 if not claim_marks_adversary else -1.0
        else:
            utility = 1.0 - 2.0 * q
    base = 1.0 / (1.0 + math.exp(-rationality * utility))
    modality_weight = {"asserts": 1.0, "knows_that": 1.0,
                       "believes": .75, "uncertain_if": .5}[operator]
    return max(1e-8, base) ** (claim["strength"] * modality_weight)


def _normalize(probabilities):
    total = sum(probabilities)
    if total <= 0 or not math.isfinite(total):
        return None
    return [probability / total for probability in probabilities]


def _event_fact(row):
    text = row.get("text", "")
    match = re.search(r"P(\d+)自爆并公开确认为狼人", text)
    if match:
        return int(match.group(1)), "werewolf"
    match = re.search(r"猎人P(\d+)开枪", text)
    if match:
        return int(match.group(1)), "hunter"
    match = re.fullmatch(r"P(\d+) identity publicly revealed as ([a-z_]+)", text)
    if match:
        return int(match.group(1)), match.group(2)
    return None


def _vote_claim(row, source_index, spec):
    match = re.fullmatch(r"P(\d+)(?:投票| voted for )P(\d+)",
                         row.get("text", ""))
    if not match:
        return None
    role = "werewolf" if spec.game_type == "werewolf" else "adversary"
    return {"source_index": source_index, "speaker": int(match.group(1)),
            "operator": "believes", "subject": int(match.group(2)),
            "role": role, "polarity": "is", "strength": .25,
            "kind": "vote"}


def _apply_claim(worlds, probabilities, claim, players, roles, rationality,
                 spec):
    public_beliefs = marginalize(worlds, probabilities, players, roles)
    updated = [probability * _action_likelihood(
        world, claim, public_beliefs, rationality, spec)
        for world, probability in zip(worlds, probabilities)]
    return _normalize(updated) or probabilities


def infer_labtom(game: dict, speeches: List[dict], api_key: str,
                 rationality: float = 1.5) -> dict:
    if rationality <= 0:
        raise ValueError("rationality must be positive")
    players, roles = get_player_ids(game), get_roles(game)
    spec = game_spec(game)
    worlds, probabilities = enumerate_legal_worlds(game)
    rows, claims = translate_to_elot(game, speeches, api_key)
    by_source = defaultdict(list)
    for claim in claims:
        by_source[claim["source_index"]].append(claim)
    n_actions = n_public_facts = 0
    for source_index, row in enumerate(rows, 1):
        fact = _event_fact(row)
        if fact:
            player, role = fact
            filtered = [probability if world.get(player) == role else 0.0
                        for world, probability in zip(worlds, probabilities)]
            probabilities = _normalize(filtered) or probabilities
            n_public_facts += 1
        vote = _vote_claim(row, source_index, spec)
        actions = ([vote] if vote and vote["speaker"] in players
                   and vote["subject"] in players else [])
        actions.extend(by_source.get(source_index, []))
        for claim in actions:
            probabilities = _apply_claim(
                worlds, probabilities, claim, players, roles, rationality, spec)
            n_actions += 1
    # Enforce any verified public mechanic not represented by a timeline row.
    for player, role in public_confirmed_roles(game).items():
        filtered = [probability if world.get(player) == role else 0.0
                    for world, probability in zip(worlds, probabilities)]
        probabilities = _normalize(filtered) or probabilities
    beliefs = marginalize(worlds, probabilities, players, roles)
    beliefs = {player: {role: beliefs[player].get(role, 0.0)
                        for role in roles} for player in players}
    best_world = worlds[max(range(len(worlds)), key=probabilities.__getitem__)]
    degraded = n_actions == 0 and n_public_facts == 0
    return {"predictions": best_world, "beliefs": beliefs,
            "diagnostics": {
                "status": "degraded" if degraded else "ok",
                "degraded": degraded,
                "degradation_reasons": (["no_valid_epistemic_actions"]
                                        if degraded else []),
                "n_worlds": len(worlds), "n_elot_claims": len(claims),
                "n_action_updates": n_actions,
                "n_public_fact_updates": n_public_facts,
                "semantic_parser": "validated_finite_elot_ast",
                "inference": "sequential_bayesian_inverse_action"}}
