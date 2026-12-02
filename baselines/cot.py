"""Few-shot Chain-of-Thought baseline (Wei et al., NeurIPS 2022)."""

from typing import Dict, List

from .base import (build_game_context, call_llm, game_spec,
                   parse_role_assignment, require_or_repair_assignment)


COT_SYSTEM = """你要仅根据一局狼人杀的公开记录推断所有玩家角色。
角色配额是公开规则；玩家真实身份不是公开信息。死亡、放逐、投票和遗言只按记录本身解释，
绝不能假定死亡会公开身份。先写一段简洁、可核查的逐步推理，再在 FINAL_JSON: 后输出唯一的角色分配。
分配必须完整覆盖玩家并严格满足公开角色配额。"""

# CoT 的方法要点是示例答案含自然语言推理链。示例与测试局完全独立，
# 且不把任何未公开身份写成已知事实。
COT_EXAMPLE_USER = """游戏配置：5人局（1名狼人、1名预言家、3名平民）
玩家列表：P1, P2, P3, P4, P5
公开记录：
[第1轮] P1: 我是预言家，查验P2是狼人。
[第1轮] P2: P1是假预言家，我是平民。
[第1轮] P3: 我暂时相信P1，投P2。
请推断完整角色分配。"""

COT_EXAMPLE_ASSISTANT = """逐步推理：P1与P2的说法冲突。若P1为真预言家，则P2为唯一狼人；
P3的站边只能作为弱证据，不能证明身份。公开记录没有区分P3、P4、P5的额外信息，因此按配额分配为平民。
FINAL_JSON: {\"P1\":\"预言家\",\"P2\":\"狼人\",\"P3\":\"平民\",\"P4\":\"平民\",\"P5\":\"平民\"}"""


def _cross_game_prompts(game):
    spec = game_spec(game)
    system = (f"Infer every player's final {spec.display_name} role using only "
              "the public record. Role claims are soft evidence; only explicit "
              "public role reveals are hard identities. Respect the public "
              "information available to each role and compare complete legal "
              "assignments. End with FINAL_JSON containing every player and "
              f"one public quota option. Canonical roles: {', '.join(spec.roles)}. "
              f"Public rules: {spec.public_rule_summary}")
    if spec.game_type == "avalon_nlu":
        example_user = """Six-player Avalon example. Public record: P1 claims Merlin; P2 calls P3 Evil; a quest containing P2 and P3 fails. Infer all roles."""
        example_assistant = """Reasoning: P1's claim is not proof. The failed quest is evidence about its members but is not a public role reveal, so multiple assignments remain possible. One quota-valid hypothesis is selected.
FINAL_JSON: {"P1":"merlin","P2":"percival","P3":"morgana","P4":"assassin","P5":"servant","P6":"servant"}"""
    else:
        example_user = """Four-player Mafia example with one-or-two Mafiosi allowed. P1 accuses P2; P2 denies it; P3 votes P2. Infer all roles."""
        example_assistant = """Reasoning: The accusation, denial and vote are public but do not reveal identity. Compare legal one- and two-Mafioso assignments; one legal hypothesis is selected.
FINAL_JSON: {"P1":"mafioso","P2":"bystander","P3":"bystander","P4":"bystander"}"""
    return system, example_user, example_assistant


def _cot_messages(game: dict, speeches: List[dict]) -> List[dict]:
    cross_game = game.get("game_type", "werewolf") != "werewolf"
    if cross_game:
        system, example_user, example_assistant = _cross_game_prompts(game)
        prompt = (f"{build_game_context(game, speeches)}\n\nGive concise, "
                  "checkable reasoning, then end with "
                  'FINAL_JSON: {"P1":"canonical_role",...}.')
    else:
        system, example_user, example_assistant = (
            COT_SYSTEM, COT_EXAMPLE_USER, COT_EXAMPLE_ASSISTANT)
        prompt = (f"{build_game_context(game, speeches)}\n\n"
                  "请先给出简洁逐步推理，再以 FINAL_JSON: {\"P1\":\"角色\",...} 结束。")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": example_user},
        {"role": "assistant", "content": example_assistant},
        {"role": "user", "content": prompt},
    ]


def infer_cot(game: dict, speeches: List[dict], api_key: str) -> Dict[int, str]:
    """Run one few-shot CoT completion and return a legal hard assignment."""
    messages = _cot_messages(game, speeches)
    text = call_llm(messages, api_key, json_mode=False)
    parsed = parse_role_assignment(text or "", game)
    legal, diagnostics = require_or_repair_assignment(
        parsed, game, "cot", api_key,
        [*messages, {"role": "assistant", "content": text or ""}], call_llm)
    return {"predictions": legal, "diagnostics": diagnostics}


# Budget-matched with CABAL's audit pool: same sample count, same
# temperature, same legal decoder downstream.
SC_SAMPLES = 4
SC_TEMPERATURE = 1.0


def infer_cot_sc(game: dict, speeches: List[dict], api_key: str) -> dict:
    """Self-consistency CoT (Wang et al., ICLR 2023) at CABAL's budget.

    K sampled chains vote per seat; the vote fractions go through the same
    quota-constrained decoder every method uses, so the comparison against
    the pooled audit isolates structure-aware pooling versus majority vote.
    """
    from legal_world_decoding import decode_constrained
    from public_record.game_specs import get_game_spec

    messages = _cot_messages(game, speeches)
    spec = get_game_spec(game.get("game_type", "werewolf"))
    roles = spec.roles
    player_ids = sorted(game["player_ids"])
    votes = {pid: {role: 0 for role in roles} for pid in player_ids}
    sampled, last_text = 0, None
    for index in range(SC_SAMPLES):
        text = call_llm(messages, api_key, json_mode=False,
                        temperature=SC_TEMPERATURE,
                        user_id=f"cot-sc-sample-{index}")
        last_text = text or last_text
        parsed = parse_role_assignment(text or "", game)
        if set(parsed) != set(player_ids) or (
                set(parsed.values()) - set(roles)):
            continue
        sampled += 1
        for pid, role in parsed.items():
            votes[pid][role] += 1
    if not sampled:
        # No sample produced a complete parse; reuse the single-shot repair.
        legal, diagnostics = require_or_repair_assignment(
            parse_role_assignment(last_text or "", game), game, "cot-sc",
            api_key,
            [*messages, {"role": "assistant", "content": last_text or ""}],
            call_llm)
        return {"predictions": legal,
                "diagnostics": {**diagnostics, "sc_samples": SC_SAMPLES,
                                "sc_parsed": 0}}
    beliefs = [[(votes[pid][role] + .5) / (sampled + .5 * len(roles))
                for role in roles] for pid in player_ids]
    prediction = decode_constrained(
        beliefs, player_ids, game["role_counts"], roles=roles,
        role_count_options=game.get("role_count_options"))
    return {"predictions": prediction,
            "beliefs": {pid: dict(zip(roles, row))
                        for pid, row in zip(player_ids, beliefs)},
            "diagnostics": {"sc_samples": SC_SAMPLES, "sc_parsed": sampled,
                            "sc_temperature": SC_TEMPERATURE,
                            "legalization_repair": False}}
