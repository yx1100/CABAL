"""One-call public terminal DHI over the complete O_t/G_t evidence."""

from collections import Counter
import json
import re

from support.api_client import call_deepseek

from .record_rendering import graph_summary, public_timeline, raw_public_timeline
from public_record.context import ROLE_CN, public_game_desc

ROLES = ("werewolf", "seer", "witch", "hunter", "villager")
MAX_TOKENS = 2048
JOINT_PROPOSAL_WEIGHT = .03


def _json_object(text):
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group())
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _bounded_records(text, budget=24000):
    """Keep complete records from both ends of a long public timeline."""
    records = []
    for line in text.splitlines():
        if line.startswith("[") or not records:
            records.append(line)
        else:
            records[-1] += "\n" + line
    if sum(len(row) + 1 for row in records) <= budget:
        return "\n".join(records), 0
    kept, used, left, right = [], 0, 0, len(records) - 1
    take_left = True
    while left <= right:
        index = left if take_left else right
        row = records[index]
        if used + len(row) + 1 > budget:
            break
        kept.append((index, row))
        used += len(row) + 1
        if take_left:
            left += 1
        else:
            right -= 1
        take_left = not take_left
    kept.sort()
    return "\n".join(row for _, row in kept), len(records) - len(kept)


def _record_truncation(diagnostics, dropped, graph_dropped, budget):
    """Surface how much evidence the character budget removed.

    The counts are already interpolated into the prompt text, but a number
    buried in a prompt cannot be aggregated afterwards.  Callers that care
    pass a dict; everyone else keeps the plain string return.
    """
    if diagnostics is None:
        return
    diagnostics.update(dropped_records=dropped,
                       graph_dropped_records=graph_dropped,
                       truncated=bool(dropped or graph_dropped),
                       timeline_budget_chars=budget)


def build_global_audit_prompt(context, observations, graph, *, budget=24000,
                              diagnostics=None):
    if context.game_type != "werewolf":
        return _build_cross_game_prompt(
            context, public_timeline(observations), graph_summary(graph),
            budget, diagnostics=diagnostics)
    timeline, dropped = _bounded_records(public_timeline(observations), budget)
    graph_text, graph_dropped = graph_summary(graph)
    _record_truncation(diagnostics, dropped, graph_dropped, budget)
    role_keys = "、".join(f"{role}={ROLE_CN[role]}" for role in ROLES)
    confirmed = [f"P{pid}={state.confirmed_role}"
                 for pid, state in sorted(graph.players.items())
                 if state.confirmed_role]
    return f"""你是狼人杀终局全局一致性审计器。只使用下面给出的公开信息，比较满足角色配额的完整角色分配。

公开规则：{public_game_desc(context)}；玩家={list(context.player_ids)}。
角色键：{role_keys}。

约束：
1. 真实身份不是输入。死亡、放逐和被投票本身不公开身份；只有“公开确认身份”可作为硬事实。
2. 原始发言是主要证据。OSM动作和G_t只是可能有噪声的结构化摘要，不得把角色声明当成真实身份。
3. 综合检查知识边界、技能声明与查验链、前后矛盾、投票、指控、维护、互踩和可能的狼人协作。
4. 在内部比较至少两种合法完整分配，避免逐玩家互相独立地猜测；最终assignment必须完整并严格满足配额。
5. players中的数值是当前全部公开证据对角色的相对支持度，每名玩家五项均为0到100且合计100。

公开确认身份：{confirmed or '无'}。
时间线共丢弃{dropped}条完整记录；G_t摘要丢弃{graph_dropped}条完整记录。

公开时间线：
{timeline}

最终公开G_t摘要：
{graph_text}

只输出JSON，不要输出JSON以外的文字：
{{"evidence":["最多6条简短关键依据"],"players":{{"P1":{{"werewolf":20,"seer":20,"witch":20,"hunter":20,"villager":20}}}},"assignment":{{"P1":"villager"}}}}
players和assignment必须覆盖全部玩家。"""


def build_raw_global_audit_prompt(context, public_view, *, budget=24000,
                                  diagnostics=None, graph=None):
    """Build the no-OSM audit from raw public records and mechanics only.

    ``graph`` opts into the topology-only arm: raw utterances stay the
    evidence, but the per-player relational aggregates from G_t are supplied
    precomputed.  Tallying who accused or defended whom across a whole game
    is bookkeeping a single forward pass does poorly, so this isolates that
    contribution from the inline per-utterance OSM annotations.
    """
    if context.game_type != "werewolf":
        return _build_cross_game_prompt(
            context, raw_public_timeline(public_view), ("", 0), budget,
            raw_only=True, diagnostics=diagnostics)
    timeline, dropped = _bounded_records(
        raw_public_timeline(public_view), budget)
    graph_text, graph_dropped = (graph_summary(graph) if graph is not None
                                 else ("", 0))
    _record_truncation(diagnostics, dropped, graph_dropped, budget)
    # The section carries its own separating newlines so that graph=None
    # renders the exact production prompt: the cached audits are keyed by
    # the prompt bytes, and a stray blank line orphans every cached entry.
    topology_section = ("" if graph is None else
                        f"\n\n公开关系统计（由公开记录汇总，可能有噪声）：\n{graph_text}\n")
    evidence_rule = (
        "2. 本消融没有OSM语义动作，也没有G_t关系摘要。不得自行假定存在未给出的结构化关系。"
        if graph is None else
        "2. 原始发言是主要证据。公开关系统计只是由公开记录汇总的计数，可能有噪声，"
        "不得把角色声明次数当成真实身份。")
    role_keys = "、".join(f"{role}={ROLE_CN[role]}" for role in ROLES)
    return f"""你是狼人杀终局全局一致性审计器。只使用下面给出的原始公开发言和公开机械事件，比较满足角色配额的完整角色分配。

公开规则：{public_game_desc(context)}；玩家={list(context.player_ids)}。
角色键：{role_keys}。

约束：
1. 真实身份不是输入。死亡、放逐和被投票本身不公开身份；只有公开自爆或明确公开技能结果可作为硬事实。
{evidence_rule}
3. 直接从原始发言检查知识边界、技能声明、查验链、前后矛盾、投票和可能的狼人协作。
4. 在内部比较至少两种合法完整分配，避免逐玩家互相独立地猜测；最终assignment必须完整并严格满足配额。
5. players中的数值是当前全部公开证据对角色的相对支持度，每名玩家五项均为0到100且合计100。

原始公开时间线共丢弃{dropped}条完整记录：
{timeline}{topology_section}

只输出JSON，不要输出JSON以外的文字：
{{"evidence":["最多6条简短关键依据"],"players":{{"P1":{{"werewolf":20,"seer":20,"witch":20,"hunter":20,"villager":20}}}},"assignment":{{"P1":"villager"}}}}
players和assignment必须覆盖全部玩家。"""


def _build_cross_game_prompt(context, timeline_text, graph_render, budget,
                             raw_only=False, diagnostics=None):
    timeline, dropped = _bounded_records(timeline_text, budget)
    graph_text, graph_dropped = graph_render
    _record_truncation(diagnostics, dropped, graph_dropped, budget)
    roles = context.role_names
    labels = context.spec.role_label_map
    role_keys = ", ".join(f"{role}={labels.get(role, role)}" for role in roles)
    graph_section = ("" if raw_only else
                     f"\nFinal public G_t summary:\n{graph_text}\n")
    evidence_constraint = (
        "3. No OSM actions or G_t graph are provided in this raw-only "
        "ablation. Reason directly from raw public utterances and public "
        "mechanical events."
        if raw_only else
        "3. Treat OSM actions and G_t as noisy summaries; raw public "
        "utterances remain the primary evidence.")
    omission_note = (
        f"The public timeline omitted {dropped} complete records."
        if raw_only else
        f"The public timeline omitted {dropped} complete records; the graph "
        f"summary omitted {graph_dropped} records.")
    return f"""You are a terminal global consistency auditor for {context.spec.display_name}.
Use only the public evidence below to compare complete role assignments that satisfy the public quotas.

Public rules: {context.spec.public_rule_summary}
Configuration: {public_game_desc(context)}; players={list(context.player_ids)}.
Role keys: {role_keys}.

Constraints:
1. Ground-truth assignments, private messages and private annotations are not inputs. A role claim is not a confirmed identity.
2. Respect the information boundary at each event. Only explicit public role_reveal events are hard identity facts.
{evidence_constraint}
4. Internally compare at least two legal complete assignments. The final assignment must cover every player and exactly satisfy quotas.
5. For each player, provide one non-negative score per role; the scores will be normalized downstream.

{omission_note}
Public timeline:
{timeline}
{graph_section}
Return JSON only:
{{"evidence":["up to 6 short reasons"],"players":{{"P1":{{"{roles[0]}":1}}}},"assignment":{{"P1":"{roles[0]}"}}}}
players and assignment must cover every player; every players entry must contain exactly: {', '.join(roles)}."""


def _assignment_proposal(raw, context, roles=None):
    roles = tuple(roles or context.role_names)
    value = raw.get("assignment")
    if not isinstance(value, dict):
        return None
    proposal = {}
    for key, role in value.items():
        try:
            player = int(str(key).lstrip("Pp"))
        except (TypeError, ValueError):
            return None
        if role not in roles:
            return None
        proposal[player] = role
    return proposal if set(proposal) == set(context.player_ids) else None


def blend_joint_proposal(beliefs, proposal, player_ids,
                         weight=JOINT_PROPOSAL_WEIGHT, roles=ROLES):
    """Keep a joint LLM proposal as a weak preference before quota decoding."""
    if not 0 <= weight < 1:
        raise ValueError("joint proposal weight must be in [0, 1)")
    if proposal is None:
        return beliefs
    return [[(1 - weight) * value + weight * float(proposal[player] == role)
             for role, value in zip(roles, row)]
            for player, row in zip(player_ids, beliefs)]


def parse_global_audit(text, context, *, joint_weight=JOINT_PROPOSAL_WEIGHT):
    raw = _json_object(text)
    if raw is None or not isinstance(raw.get("players"), dict):
        return None
    players = raw["players"]
    roles = context.role_names
    rows, imputed = [], []
    options = context.role_count_option_maps
    prior = [sum(option.get(role, 0) for option in options)
             / (len(options) * len(context.player_ids)) for role in roles]
    for player in context.player_ids:
        values = players.get(f"P{player}", players.get(str(player)))
        if not isinstance(values, dict) or set(values) != set(roles):
            return None
        scores = [values[role] for role in roles]
        if any(not isinstance(value, (int, float)) or isinstance(value, bool)
               or value < 0 for value in scores):
            return None
        total = sum(scores)
        if total <= 0:
            rows.append(prior)
            imputed.append(player)
        else:
            rows.append([float(value) / total for value in scores])
    if len(players) != len(context.player_ids):
        return None
    proposal = _assignment_proposal(raw, context, roles)
    quota_valid = (proposal is not None and any(
        Counter(proposal.values()) == Counter(option)
        for option in context.role_count_option_maps))
    beliefs = blend_joint_proposal(
        rows, proposal, context.player_ids, joint_weight, roles)
    return {"beliefs": beliefs,
            "marginal_beliefs": rows,
            "evidence": list(raw.get("evidence") or ())[:6],
            "assignment_proposal": proposal,
            "assignment_quota_valid": quota_valid,
            "joint_proposal_weight": joint_weight,
            "imputed_players": imputed}


def _score_prompt(prompt, context, api_key, usage_callback=None,
                  *, max_repairs=1, temperature=0.0, user_id=""):
    """Call the audit and repair one structurally invalid JSON response.

    ``temperature``/``user_id`` support sampled audit pools: a non-empty
    ``user_id`` enters the request body, so each sample index gets its own
    deterministic cache entry instead of colliding on an identical request.
    """
    messages = [{"role": "user", "content": prompt}]
    text = call_deepseek(
        messages, api_key, max_tokens=MAX_TOKENS, temperature=temperature,
        json_mode=True, usage_callback=usage_callback, user_id=user_id)
    parsed = parse_global_audit(text, context)
    repairs = 0
    while parsed is None and text and repairs < max_repairs:
        repairs += 1
        required = ", ".join(f"P{player}" for player in context.player_ids)
        roles = context.role_names
        if context.game_type == "werewolf":
            repair = (
                "上一个JSON不满足输出Schema。只修复JSON结构，不增加新证据。"
                f"players和assignment都必须且只能覆盖这些玩家：{required}；"
                f"players中每名玩家必须恰好包含{', '.join(roles)}五个非负数。"
                "只输出修复后的完整JSON。")
        else:
            repair = (
                "The previous JSON violates the output schema. Repair structure only; "
                "do not add evidence. players and assignment must cover exactly "
                f"{required}; each players entry must contain exactly "
                f"{', '.join(roles)} as non-negative numbers. Return JSON only.")
        messages = [messages[0], {"role": "assistant", "content": text},
                    {"role": "user", "content": repair}]
        text = call_deepseek(
            messages, api_key, max_tokens=MAX_TOKENS, temperature=temperature,
            json_mode=True, usage_callback=usage_callback, user_id=user_id)
        parsed = parse_global_audit(text, context)
    if parsed is not None:
        parsed["format_repair_attempts"] = repairs
    return parsed


def score_global_audit(context, observations, graph, api_key,
                       usage_callback=None):
    truncation = {}
    prompt = build_global_audit_prompt(context, observations, graph,
                                       diagnostics=truncation)
    parsed = _score_prompt(prompt, context, api_key, usage_callback)
    if parsed is not None:
        parsed["truncation"] = truncation
    return parsed


def score_raw_global_audit(context, public_view, api_key,
                           usage_callback=None, *, temperature=0.0,
                           user_id=""):
    truncation = {}
    prompt = build_raw_global_audit_prompt(context, public_view,
                                           diagnostics=truncation)
    parsed = _score_prompt(prompt, context, api_key, usage_callback,
                           temperature=temperature, user_id=user_id)
    if parsed is not None:
        parsed["truncation"] = truncation
    return parsed


def _pool_disagreement(belief_rows):
    """Mean pairwise total-variation distance between sample belief matrices."""
    distances = []
    for i in range(len(belief_rows)):
        for j in range(i + 1, len(belief_rows)):
            per_player = [
                .5 * sum(abs(a - b) for a, b in zip(row_i, row_j))
                for row_i, row_j in zip(belief_rows[i], belief_rows[j])]
            distances.append(sum(per_player) / len(per_player))
    return sum(distances) / len(distances) if distances else 0.0


def score_raw_global_audit_pool(context, public_view, api_key, *, samples=1,
                                temperature=0.0, usage_callback=None):
    """Pool K stochastic raw audits into one belief matrix.

    ``samples=1`` is exactly the historical single greedy audit.  For K > 1
    the per-player belief rows are averaged and the pool's disagreement is
    summarised as an effective sample size: identical samples give
    ess == n_parsed, maximally disagreeing samples approach ess == 1.  GRC's
    gate consumes ``1 - ess/pool_size``, so higher audit disagreement lets
    the learned correction act more strongly.
    """
    if samples < 1:
        raise ValueError("audit pool needs at least one sample")
    if samples == 1:
        audit = score_raw_global_audit(
            context, public_view, api_key, usage_callback,
            temperature=temperature)
        if audit is not None:
            audit["pool"] = {"pool_size": 1, "n_parsed": 1, "ess": 1.0,
                             "mean_pairwise_tv": 0.0,
                             "temperature": temperature}
        return audit
    audits = [score_raw_global_audit(
        context, public_view, api_key, usage_callback,
        temperature=temperature, user_id=f"audit-sample-{index}")
        for index in range(samples)]
    parsed = [audit for audit in audits if audit is not None]
    if not parsed:
        return None
    beliefs = [audit["beliefs"] for audit in parsed]
    pooled_beliefs = [
        [sum(rows[player][role] for rows in beliefs) / len(beliefs)
         for role in range(len(beliefs[0][0]))]
        for player in range(len(beliefs[0]))]
    disagreement = _pool_disagreement(beliefs)
    pooled = {
        "beliefs": pooled_beliefs,
        "marginal_beliefs": pooled_beliefs,
        "evidence": parsed[0].get("evidence", []),
        "assignment_proposal": None,
        "assignment_quota_valid": sum(
            bool(audit.get("assignment_quota_valid"))
            for audit in parsed) / len(parsed),
        "joint_proposal_weight": parsed[0].get("joint_proposal_weight"),
        "imputed_players": sorted({player for audit in parsed
                                   for player in audit["imputed_players"]}),
        "format_repair_attempts": sum(
            audit.get("format_repair_attempts", 0) for audit in parsed),
        "truncation": parsed[0].get("truncation", {}),
        "pool": {"pool_size": samples, "n_parsed": len(parsed),
                 "ess": 1 + (len(parsed) - 1) * (1 - disagreement),
                 "mean_pairwise_tv": disagreement,
                 "temperature": temperature},
    }
    return pooled
