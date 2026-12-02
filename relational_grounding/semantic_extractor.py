"""
OSM LLM 解析器 — 使用 DeepSeek API 将 NL 发言转为结构化 Observation。

- JSON mode + thinking=disabled + temperature=0
- 失败时自动降级 prompt 重试（L0→L1→L2）
- 所有输出 Observation 的 tag≠Fact（Fact 仅来自系统事件）
"""

import json
import re
import sys
import os
from typing import List

# 语义提取器共享项目级 API 客户端。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from support.api_client import call_deepseek

from .observation_models import Observation, ACTION_TYPES, EPISTEMIC_TAGS
from .normalize_observations import (infer_speech_result,
                            normalize_speech_observations)
from public_record.game_specs import get_game_spec

# ── API 配置 ──────────────────────────────────────────────
MODEL = "deepseek-v4-flash"
MAX_TOKENS = 1024
# v3: the doubly-annotated gold audit measured defense recall at 0.30 for
# both annotators while accusation recall was 0.97, i.e. the extractor
# reported a 3.7:1 accusation:defense world where the annotated truth is
# 0.9-1.5:1.  v3 adds the oblique defense vocabulary, a per-mentioned-player
# stance check with an explicit neutral-mention exit, and a vote-history
# counterexample.  Defense recall recovers to 0.78-0.79 against both
# annotators; an intermediate revision without the neutral exit was never
# released.
PARSER_PROMPT_VERSION = "werewolf-compact-calibrated-v3"

# 日志开关
_VERBOSE = False


def set_verbose(v: bool = True):
    global _VERBOSE
    _VERBOSE = v


# ── LLM API 调用 ─────────────────────────────────────────

def _call_deepseek(prompt: str, api_key: str, usage_callback=None,
                   game_type="werewolf", speech_text=None) -> List[dict]:
    """调用 DeepSeek API，返回解析后的 JSON dict 列表，失败返回空列表。

    重试降级链（每次失败后用更短的 prompt）：
      L0: 完整 few-shot prompt（示例 + 系统指令）
      L1: 系统指令 + action 定义（无 few-shot 示例）
      L2: 最小指令（仅 action 类型定义 + 输出格式）
    """
    # The caller supplies the source utterance directly so embedded quotes do
    # not corrupt retry prompts.  Keep a conservative fallback for private
    # callers that only provide a prompt.
    speech_text = prompt[-200:] if speech_text is None else str(speech_text)
    rendered_speech = json.dumps(speech_text, ensure_ascii=False)

    if game_type == "werewolf":
        backup_l1 = (
            f"{SYSTEM_INSTRUCTION}\n\n{ACTION_DEFINITIONS}\n\n"
            f"请解析以下发言，输出一个 JSON 数组：\n"
            f"{rendered_speech}")
        backup_l2 = (
            f"将以下狼人杀发言解析为 JSON 数组。"
            f"action 必须是以下之一：role_claim, check_result, accusation, defense, "
            f"vote_intention, general_speech。"
            f"输出格式：[{{action, content, target, result, tag, confidence}}, ...]。"
            f"只输出 JSON，不要其他文字。\n\n发言："
            f"{rendered_speech}")
    else:
        spec = get_game_spec(game_type)
        actions = ", ".join(spec.speech_actions)
        backup_l1 = backup_l2 = (
            f"Extract public speech acts from this {spec.display_name} utterance. "
            f"Allowed actions: {actions}. Canonical roles: {', '.join(spec.roles)}. "
            f"Game-specific interpretation: {spec.speech_action_guidance} "
            "For role_claim set result to the canonical role; otherwise result may be null. "
            "Return only a JSON array of objects with action, content, target, result, "
            f"tag and confidence. Utterance: {rendered_speech}")

    text = call_deepseek(
        [{"role": "user", "content": prompt}],
        api_key,
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        json_mode=True,
        backup_prompts=[backup_l1, backup_l2],
        model=MODEL,
        usage_callback=usage_callback,
    )
    if text is None:
        return []
    return _parse_llm_output(text)


def _coerce_action(raw):
    """Accept the legacy object schema and the compact production schema."""
    if isinstance(raw, dict) and isinstance(raw.get("action"), str):
        return raw
    if isinstance(raw, list) and raw and isinstance(raw[0], str):
        return {
            "action": raw[0],
            "target": raw[1] if len(raw) > 1 else None,
            "result": raw[2] if len(raw) > 2 else None,
        }
    return None


def _parse_llm_output(text: str) -> List[dict]:
    """从 LLM 返回文本中提取 JSON 并校验字段。

    支持两种格式：
      - JSON 数组：[{...}, {...}]（多观测拆解，优先）
      - 单个对象：{...}（模型偶发省略数组时包装为单元素列表）
    """
    if not text:
        return []
    t = text.strip()

    # 去掉可能的 markdown 围栏
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t).strip()

    # 尝试解析 JSON 数组
    arr_m = re.search(r"\[.*\]", t, re.DOTALL)
    if arr_m:
        try:
            raw = json.loads(arr_m.group())
            if isinstance(raw, list):
                rows = [_coerce_action(r) for r in raw]
                return [r for r in rows if _is_valid_obs(r)]
        except json.JSONDecodeError:
            pass

    # 容错：模型偶发省略最外层数组。
    m = re.search(r"\{.*\}", t, re.DOTALL)
    if not m:
        return []

    try:
        raw = json.loads(m.group())
    except json.JSONDecodeError:
        return []

    if _is_valid_obs(raw):
        return [raw]
    return []


def _is_valid_obs(raw: dict) -> bool:
    """校验 observation dict 的必要字段。"""
    return isinstance(raw, dict) and isinstance(raw.get("action"), str)


# ── 主入口 ────────────────────────────────────────────────

def _make_observations(speech: dict, raw_list: list,
                       game_type="werewolf") -> List[Observation]:
    spec = get_game_spec(game_type)
    observations = []
    for act_index, raw in enumerate(raw_list):
        target = raw.get("target")
        if isinstance(target, str):
            try:
                target = int(target.strip().lstrip("Pp"))
            except ValueError:
                target = None
        elif not isinstance(target, int):
            target = None
        action = raw.get("action", "general_speech")
        action = action if action in ACTION_TYPES else "general_speech"
        tag = raw.get("tag", "Claim")
        tag = tag if tag in EPISTEMIC_TAGS else "Claim"
        try:
            confidence = max(0.0, min(1.0, float(raw.get("confidence", .5))))
        except (TypeError, ValueError):
            confidence = .5
        content = raw.get("content")
        if not isinstance(content, str) or not content.strip():
            content = speech.get("text", "")[:200]
        result = infer_speech_result(action, content, raw.get("result"))
        if action == "role_claim" and result not in spec.roles:
            result = None
        observations.append(Observation(
            agent=f"P{speech.get('speaker', 0)}", action=action,
            content=content, target=target, result=result, tag=tag,
            round=speech.get("round", 0), turn_in_round=speech.get("turn", 0),
            confidence=confidence, speech_id=speech.get("speech_id"),
            source_phase=speech.get("phase", ""),
            raw_text=speech.get("text", "") if act_index == 0 else None,
            provenance="llm", act_index=act_index))
    return observations

def parse_speech(speech: dict, api_key: str, usage_callback=None,
                 game_type="werewolf") -> List[Observation]:
    """将单条公开发言解析为结构化 Observation 列表。

    一条发言可能包含多个言语行为（如既声明角色又报查验），
    此时返回多条 Observation。

    Args:
        speech: {"round": int, "phase": str, "speaker": int, "text": str, "turn": int}
        api_key: DeepSeek API key

    Returns:
        Observation 列表（LLM 和 regex 均失败时返回空列表）
    """
    # LLM 解析（全部发言走 LLM，确保多动作拆分）
    prompt = (build_few_shot_prompt(speech) if game_type == "werewolf"
              else _build_cross_game_prompt(speech, game_type))
    raw_list = _call_deepseek(
        prompt, api_key, usage_callback, game_type, speech.get("text", ""))

    if raw_list:
        return normalize_speech_observations(
            _make_observations(speech, raw_list, game_type))

    # LLM 失败 → 返回空列表
    return []


def parse_speeches_batch(speeches: list, api_key: str, usage_callback=None,
                         game_type="werewolf") -> list:
    """Parse several independent speeches in one request; missing items are None."""
    if not speeches:
        return []
    inputs = [{"id": i, "speaker": speech.get("speaker"),
               "text": speech.get("text", "")}
              for i, speech in enumerate(speeches)]
    if game_type != "werewolf":
        spec = get_game_spec(game_type)
        prompt = f"""Extract structured public speech acts from independent {spec.display_name} utterances. Record what the text says; never decide truth or add hidden information.
Allowed actions: {', '.join(spec.speech_actions)}. Canonical roles: {', '.join(spec.roles)}. Game-specific interpretation: {spec.speech_action_guidance} For role_claim, result must be the canonical role; otherwise result may be null. Split distinct targets and distinct acts. Tags: Claim, Inference, Emotional; never Fact for player speech.
Input: {json.dumps(inputs, ensure_ascii=False, separators=(',', ':'))}
Return JSON only: {{"items":[{{"id":0,"actions":[{{"action":"general_speech","content":"...","target":null,"result":null,"tag":"Inference","confidence":0.8}}]}}]}}. Every id must occur exactly once."""
    else:
        prompt = f"""你是狼人杀公开发言的语义动作提取器。逐句完整扫描下列相互独立的发言，只记录文本表达，不判断真假、不补充上下文，也不要只摘要最显眼的动作。
动作定义：
- role_claim：说话者明确肯定自己的身份。
- check_result：说话者明确声称已经查验某人并报告金水/好人或查杀/狼人。
- accusation：明确怀疑、指控、否定某玩家，或主张该玩家应被出局；包括“像狼/匪/不认/逻辑爆/今天出”。
- defense：明确认为自己或某玩家偏好人、可信、应被保护或不应出局；包括“好人/认下/保/站边/偏好”，也包括口语化的“过了/没问题/身份干净/信这个号/是个好人位/发言可以”。自我辩护target=null。
- vote_intention：明确表示投、出、下某玩家，或明确表示不投/不出。
- general_speech：整条发言没有以上任何动作。
完整性规则：同一发言中的角色声明、查验、多个指控、多个维护和多个投票必须全部拆开输出；不同目标分别输出；同一(action,target,result)不要重复；只要有具体动作就不得输出general_speech。对发言中点到的每个玩家号码，逐一判断说话者立场是指控、维护还是仅中性提及；仅中性提及不输出任何动作。维护常用弱化措辞夹在长发言中段，最容易漏；但也不要把中性提及硬归成指控或维护。
边界规则：条件、假设、否定或转述身份（如“如果我是狼”“我不是狼”“别人说我是预言家”）不是role_claim；“我是好人/好人牌/身份偏好”也不等于villager，只有明确说平民/村民/民牌才是villager。一次发言只记录说话者真正自报的身份，不把其提到的其他角色记成自报。check_result必须由说话者明确归因于自己已经完成的“查/验/我的金水或查杀”，复述他人的查验不是自己的check_result。vote_intention必须是说话者本人当前明确投或不投，分析票型、预测别人投票或复述历史投票都不是。仅中性描述某玩家的行为、复述他人对其的评价或分析局势而未表明本人立场，既不是accusation也不是defense。target只填与当前动作直接相连的明确号码，不能猜测。
result规则：role_claim只能填werewolf/seer/witch/hunter/villager；check_result只能填good/werewolf；vote_intention只能填vote/not_vote；其他填null。
例：“我是预言家，3号查杀，今天投3号”=>[["role_claim",null,"seer"],["check_result",3,"werewolf"],["vote_intention",3,"vote"]]；“4号像狼，但5号逻辑还可以，我不投5号”=>[["accusation",4,null],["defense",5,null],["vote_intention",5,"not_vote"]]；“7号这个位置我过了，2号昨天的票有问题”=>[["defense",7,null],["accusation",2,null]]；“昨天8号投了2号，先听后置位怎么说”=>[["general_speech",null,null]]。
输入：{json.dumps(inputs, ensure_ascii=False, separators=(',', ':'))}
只输出紧凑JSON：{{"items":[{{"id":0,"a":[["general_speech",null,null]]}}]}}；每个id恰好一次。"""
    text = call_deepseek(
        [{"role": "user", "content": prompt}], api_key, model=MODEL,
        max_tokens=max(1024, 256 * len(speeches)), temperature=0.0,
        json_mode=True, usage_callback=usage_callback)
    try:
        cleaned = (text or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
        raw = json.loads(cleaned)
        items = raw.get("items", [])
    except (json.JSONDecodeError, AttributeError):
        items = []
    by_id = {}
    for item in items if isinstance(items, list) else []:
        try:
            item_id = int(item["id"])
        except (KeyError, TypeError, ValueError):
            continue
        actions = item.get("a", item.get("actions"))
        if item_id not in by_id and isinstance(actions, list):
            rows = [_coerce_action(row) for row in actions]
            valid = [row for row in rows if _is_valid_obs(row)]
            if valid:
                by_id[item_id] = valid
    return [normalize_speech_observations(
                _make_observations(speech, by_id[i], game_type))
            if i in by_id else None
            for i, speech in enumerate(speeches)]


def _build_cross_game_prompt(speech, game_type):
    spec = get_game_spec(game_type)
    return f"""Extract structured public speech acts from this {spec.display_name} utterance. Only record explicit text; do not judge truth or infer private facts.
Allowed actions: {', '.join(spec.speech_actions)}.
Canonical roles: {', '.join(spec.roles)}. Game-specific interpretation: {spec.speech_action_guidance} A role_claim must place its canonical role in result. target is an integer player id or null. Use Claim, Inference or Emotional, never Fact. Split multiple acts. Return a JSON array only.
Speaker P{speech.get('speaker')}: {json.dumps(speech.get('text', ''), ensure_ascii=False)}"""


# ═══════════════════════════════════════════════════════════════
# Prompt 模板（已合并于本模块）
# ═══════════════════════════════════════════════════════════════

SYSTEM_INSTRUCTION = """你是一个狼人杀游戏的观测结构化提取器（OSM）。
你的任务是将玩家的一段公开发言解析为结构化 JSON 数组。

严格遵循以下规则：
1. 只根据发言文本内容进行分类，不判断发言内容的真伪
2. "我是预言家"→ action="role_claim"——无论真假，声明即记录
3. 永远输出一个 JSON 数组 [{...}]，即使只有一个动作也用数组包裹
4. target 字段：有明确目标的填玩家编号（整数），无目标的填 null
5. 如果发言包含多个动作，必须拆分为数组中多个元素
   - 例如"我是预言家，昨晚查了5号是狼"→ 必须输出 [role_claim, check_result] 两条
6. result 字段：角色声明填写标准英文角色；查验填写 good/werewolf；投票意向填写 vote/not_vote；其他填 null
7. 不得重复输出相同的 action、target、result；general_speech 不能与具体动作同时输出
8. confidence 字段：0.0-1.0，明确动作给 0.9+，模糊给 0.7-0.85
9. role_claim 只记录说话者明确肯定的自我身份；条件、假设、否定或转述身份都不是角色声明
10. target 必须是与该动作直接相连的明确玩家号码，不能根据上下文猜测
11. content 只保留支持动作的最短原文片段
12. 只输出 JSON 数组，不要任何其他文字、解释、markdown 围栏"""

ACTION_DEFINITIONS = """
合法的动作类型（action 字段）：
- role_claim: 玩家明确声明自己的角色身份（如"我是预言家""底牌女巫""猎人带枪"）
- 非 role_claim："如果我是狼""我不是狼""别人说我是预言家"等条件、否定或转述表达
- check_result: 预言家或自称预言家者报告查验结果（如"昨晚查了5号，狼人""查3号金水"）
- accusation: 明确指控某玩家是狼人（如"3号铁狼""5号爆狼发言""今天出7号"）
- defense: 为自己或明确目标辩护。为自己辩护时 target=null；为他人辩护时 target=该玩家编号
- vote_intention: 表达投票或明确不投某人的意向；result 分别为 vote 或 not_vote
- general_speech: 整句没有以上具体动作时才使用，不与具体动作同时输出

合法的认知标签（tag 字段）：
- Fact: 系统可验证的客观事实（本任务中几乎不会出现，发言都是 Claim/Inference/Emotional）
- Claim: 玩家对自身或他人的主观断言（角色声明、指控、辩护）
- Emotional: 情感表达、情绪化语言（"服了""无语了""哈哈哈"）
- Inference: 逻辑推理、分析判断（"如果X是真预言家，那么Y就是狼"）
"""

FEW_SHOT_EXAMPLES = [
    # 示例1: 同时声明角色+报查验 → 必须拆分为数组
    {"input": "我是本局的预言家，昨晚查验了5号玩家，5号是我的金水。全场好人请认准5号这个铁好人。",
     "output": [{"action": "role_claim", "content": "玩家声称自己是预言家", "target": None, "result": "seer", "tag": "Claim", "confidence": 0.95},
                {"action": "check_result", "content": "查验5号结果为金水（好人）", "target": 5, "result": "good", "tag": "Claim", "confidence": 0.95}]},
    # 示例2: 纯粹报查验结果
    {"input": "昨晚我查验了3号玩家，3号是狼人，查杀。今天全票出3号。",
     "output": [{"action": "check_result", "content": "查验3号为狼人（查杀）", "target": 3, "result": "werewolf", "tag": "Claim", "confidence": 0.95},
                {"action": "vote_intention", "content": "今天投3号", "target": 3, "result": "vote", "tag": "Claim", "confidence": 0.95}]},
    # 示例3: 指控狼人
    {"input": "3号玩家，你作为一匹悍跳狼强行盘伪逻辑来污我，今天全票出你。你的发言里全是爆点！",
     "output": [{"action": "accusation", "content": "指控3号为悍跳狼人，指出其发言逻辑矛盾", "target": 3, "result": None, "tag": "Claim", "confidence": 0.90},
                {"action": "vote_intention", "content": "今天投3号", "target": 3, "result": "vote", "tag": "Claim", "confidence": 0.90}]},
    # 示例4: 自我辩护（声明平民身份）
    {"input": "我底牌是一张好人牌，平民。请好人们不要抗推我。如果我是狼我不会这么聊。",
     "output": [{"action": "role_claim", "content": "宣称自己是平民", "target": None, "result": "villager", "tag": "Claim", "confidence": 0.90},
                {"action": "defense", "content": "请求不要被抗推", "target": None, "result": None, "tag": "Claim", "confidence": 0.90}]},
    # 示例5: 投票意向
    {"input": "今天没有悬念，3号悍跳狼人已经聊爆了。请全场好人跟我一起全票出3号。我这一票铁挂3号头上。",
     "output": [{"action": "accusation", "content": "认为3号是聊爆的狼人", "target": 3, "result": None, "tag": "Claim", "confidence": 0.90},
                {"action": "vote_intention", "content": "明确表示投票给3号", "target": 3, "result": "vote", "tag": "Claim", "confidence": 0.90}]},
    # 示例6: 局势分析（一般发言）
    {"input": "分析一下当前局势：2号和5号对跳预言家，2号报的金水是1号，5号报的查杀是3号。我更倾向于站边2号。",
     "output": [{"action": "defense", "content": "倾向于相信2号", "target": 2, "result": None, "tag": "Inference", "confidence": 0.85}]},
]


def _format_examples() -> str:
    """将 few-shot 示例格式化为 prompt 字符串。"""
    lines = []
    for i, ex in enumerate(FEW_SHOT_EXAMPLES, 1):
        lines.append(f"示例{i}：")
        lines.append(f"发言：\"{ex['input']}\"")
        lines.append(f"输出：{_json_str(ex['output'])}")
        lines.append("")
    return "\n".join(lines)


def _json_str(obj: dict) -> str:
    """紧凑 JSON 字符串（无空格），中文不转义。"""
    import json
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def build_few_shot_prompt(speech: dict) -> str:
    """为单条发言构建完整 few-shot prompt。

    Args:
        speech: {"round": int, "phase": str, "speaker": int, "text": str}

    Returns:
        完整 prompt 字符串
    """
    rnd = speech.get("round", "?")
    phase = speech.get("phase", "")
    speaker = speech.get("speaker", "?")
    text = speech.get("text", "")

    return f"""{SYSTEM_INSTRUCTION}

{ACTION_DEFINITIONS}

以下是 {len(FEW_SHOT_EXAMPLES)} 个示例：

{_format_examples()}
请解析以下发言（第{rnd}轮 {phase} P{speaker}）：

"{text}"

输出一个 JSON 数组。如发言包含多个动作则拆分为多个元素。
只输出 JSON，不要其他任何内容。"""
