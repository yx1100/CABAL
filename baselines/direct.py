"""Direct LLM-Global baseline over the complete public game record.

This is the LLM-only/GChat control: one model sees the player list, public
role quotas, and the complete raw public timeline, then predicts one legal
role assignment.  It receives no OSM semantics, DHI hypotheses, GRC features,
tools, or requested chain of thought.
"""

from typing import Dict, List

from .base import (build_game_context, call_llm, game_spec,
                   parse_role_assignment, require_or_repair_assignment)


DIRECT_SYSTEM = """你只根据完整的狼人杀公开记录直接预测所有玩家的最终角色。
角色配额是公开规则；真实身份不是输入。不要输出分析、推理过程或解释，不要假定死亡会公开身份。
输出必须完整覆盖全部玩家，并严格满足公开角色配额。只输出一个JSON对象。"""


def _system_prompt(game):
    if game.get("game_type", "werewolf") == "werewolf":
        return DIRECT_SYSTEM
    spec = game_spec(game)
    return (f"Infer every player's final role in {spec.display_name} using only "
            "the complete public record below. Public quota options and game "
            "rules may be used; ground-truth identities, private messages and "
            "private annotations are not inputs. Do not provide analysis. The "
            "assignment must cover every player and satisfy one public quota "
            f"option. Legal roles: {', '.join(spec.roles)}. Return JSON only.")


def infer_direct_llm_global(game: dict, speeches: List[dict],
                            api_key: str) -> Dict[int, str]:
    cross_game = game.get("game_type", "werewolf") != "werewolf"
    output = ('\n\nReturn {"P1":"canonical_role",...} and no other text.'
              if cross_game else
              '\n\n直接输出 {"P1":"角色",...}，不要输出其他文字。')
    messages = [{"role": "system", "content": _system_prompt(game)},
                {"role": "user", "content":
                 build_game_context(game, speeches) + output}]
    text = call_llm(messages, api_key, json_mode=True, max_tokens=1024)
    parsed = parse_role_assignment(text or "", game)
    legal, diagnostics = require_or_repair_assignment(
        parsed, game, "llm-global", api_key,
        [*messages, {"role": "assistant", "content": text or ""}], call_llm)
    return {"predictions": legal, "diagnostics": diagnostics}
