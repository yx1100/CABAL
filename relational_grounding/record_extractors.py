"""
OSM 提取器 — 从 OSM 输入格式的阶段中直接提取结构化事件。

处理阶段：
  DAY_ANNOUNCE: 死亡公告
  VOTING / PK_VOTING: 投票记录
  DAY_RESULT: 淘汰/遗言/猎人开枪

输入数据已预先过滤私密内容，所有字段均为公开信息，无需 visibility 检查。
"""

from typing import List
from .observation_models import Observation, PHASES_WITH_SPEECHES

# 死因中文映射
CAUSE_CN = {
    "werewolf_kill": "狼人杀害",
    "witch_poison": "女巫毒杀",
    "elimination": "放逐",
    "hunter_shoot": "猎人开枪",
    "public_death": "公开死亡",
}


def extract_structured_events(phase: dict) -> List[Observation]:
    """从单个阶段中提取所有结构化 Observation。

    根据 phase["phase"] 类型分发到对应的提取函数。
    跳过 NIGHT（全私密）和发言阶段（走 LLM 路径）。
    """
    public_events = phase.get("public_events")
    if public_events is not None:
        out = []
        for index, event in enumerate(public_events):
            out.append(Observation(
                agent=event.get("agent", "SYSTEM"),
                action=event.get("action", "system_event"),
                content=event.get("content", ""),
                target=event.get("target"), result=event.get("result"),
                tag=event.get("tag", "Fact"), round=phase.get("round", 0),
                turn_in_round=index,
                confidence=float(event.get("confidence", 1.0)),
                source_phase=phase.get("phase", ""),
            ))
        return out

    phase_type = phase.get("phase", "")

    if phase_type == "DAY_ANNOUNCE":
        return _extract_announce_events(phase)
    elif phase_type in ("VOTING", "PK_VOTING", "MAFIA_DAY_VOTING"):
        return _extract_vote_observations(phase)
    elif phase_type == "DAY_RESULT":
        return _extract_result_events(phase)
    elif phase_type == "GAME_OVER":
        return []  # GAME_OVER 本身不产生新观测，图在 pipeline 中单独处理
    else:
        return []


def extract_last_words_speeches(phase: dict) -> List[dict]:
    """从公开结果/公告阶段提取遗言作为发言（供 LLM 解析）。

    返回 dict 列表，每条含：round, phase, speaker, text, turn。
    兼容两个数据源分别使用的 DAY_RESULT 与 DAY_ANNOUNCE。
    """
    if phase.get("phase") not in ("DAY_RESULT", "DAY_ANNOUNCE"):
        return []
    out = []
    for ev in phase.get("events", []):
        if ev.get("type") != "last_words":
            continue
        text = ev.get("speech", "")
        if not text:
            continue
        out.append({
            "round": phase.get("round", 0),
            "phase": phase.get("phase", ""),
            "speaker": ev["player_id"],
            "text": text,
            "turn": 999,  # 遗言排在轮末
        })
    return out


def extract_speeches(phase: dict) -> List[dict]:
    """从发言阶段中提取所有公开发言（供 LLM 解析使用）。

    返回 dict 列表，每条含：round, phase, speaker, text, turn, free_round。
    过滤条件：visibility=="public" 且 speech 非空。
    """
    if phase.get("phase") not in PHASES_WITH_SPEECHES:
        return []

    out = []
    for sp in phase.get("speeches", []):
        text = sp.get("speech")
        if not text:
            continue
        out.append({
            "round": phase.get("round", 0),
            "phase": phase.get("phase", ""),
            "speaker": sp["player_id"],
            "text": text,
            "turn": sp.get("turn", 0),
            "free_round": sp.get("free_round"),  # None for most phases
        })
    return out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_announce_events(phase: dict) -> List[Observation]:
    """DAY_ANNOUNCE.events[] + message → Observation（死亡公告 + 平安夜）。"""
    out = []
    rnd = phase.get("round", 0)

    death_events = [ev for ev in phase.get("events", []) if ev.get("type") == "death"]

    # 有结构化死亡事件时，message 只作为首个事实的原始来源，不再另建
    # 一条语义重复 Observation；平安夜则保留为独立公开事实。
    msg = phase.get("message", "")
    if msg and not death_events:
        out.append(Observation(
            agent="SYSTEM",
            action="system_event",
            content=msg,
            target=None,
            result="peaceful_night",
            tag="Fact",
            round=rnd,
            turn_in_round=0,
            confidence=1.0,
            source_phase="DAY_ANNOUNCE",
        ))

    for death_idx, ev in enumerate(death_events):
        etype = ev.get("type", "")
        if etype == "death":
            pid = ev.get("player_id")
            cause = ev.get("cause", "")
            cause_cn = CAUSE_CN.get(cause, cause)
            out.append(Observation(
                agent="SYSTEM",
                action="system_event",
                content=f"P{pid} 于第{rnd}轮死亡（{cause_cn}）",
                target=pid,
                result=cause,
                tag="Fact",
                round=rnd,
                turn_in_round=0,
                confidence=1.0,
                source_phase="DAY_ANNOUNCE",
                raw_text=msg if death_idx == 0 and msg else None,
            ))
    for i, ev in enumerate(phase.get("events", [])):
        etype, pid = ev.get("type"), ev.get("player_id")
        if etype == "hunter_shoot":
            target = ev.get("target")
            actor = f"P{pid}" if pid is not None else "SYSTEM"
            content = (f"猎人 P{pid} 开枪带走 P{target}"
                       if pid is not None else f"有猎人开枪带走 P{target}")
            out.append(Observation(
                agent=actor, action="system_event", content=content,
                target=target, result="hunter_shoot", tag="Fact", round=rnd,
                turn_in_round=i, confidence=1.0,
                source_phase="DAY_ANNOUNCE"))
        elif etype == "werewolf_suicide":
            out.append(Observation(
                agent="SYSTEM", action="system_event",
                content=f"P{pid} 自爆并公开确认为狼人", target=pid,
                result="werewolf_suicide", tag="Fact", round=rnd,
                turn_in_round=i, confidence=1.0,
                source_phase="DAY_ANNOUNCE"))
    return out


def _extract_vote_observations(phase: dict) -> List[Observation]:
    """VOTING / PK_VOTING.votes[] → Observation。"""
    out = []
    rnd = phase.get("round", 0)
    phase_type = phase.get("phase", "")
    turn_base = 0
    for v in phase.get("votes", []):
        voter = v.get("voter_id")
        target = v.get("target")
        if voter is None or target is None:
            continue
        out.append(Observation(
            agent=f"P{voter}",
            action="vote",
            content=f"P{voter} 投票放逐 P{target}",
            target=target,
            result=None,
            tag="Fact",
            round=rnd,
            turn_in_round=turn_base,
            confidence=1.0,
            source_phase=phase_type,
        ))
        turn_base += 1

    # 附加投票结果
    result = phase.get("result", {})
    if result:
        eliminated = result.get("eliminated")
        if eliminated is not None:
            out.append(Observation(
                agent="SYSTEM",
                action="system_event",
                content=f"P{eliminated} 被投票放逐",
                target=eliminated,
                result="elimination",
                tag="Fact",
                round=rnd,
                turn_in_round=turn_base,
                confidence=1.0,
                source_phase=phase_type,
            ))
    return out


def _extract_result_events(phase: dict) -> List[Observation]:
    """DAY_RESULT.events[] → Observation（放逐/遗言/猎人开枪）。"""
    out = []
    rnd = phase.get("round", 0)
    for i, ev in enumerate(phase.get("events", [])):
        etype = ev.get("type", "")
        pid = ev.get("player_id")

        if etype == "elimination":
            out.append(Observation(
                agent="SYSTEM",
                action="system_event",
                content=f"P{pid} 被放逐出局",
                target=pid,
                result="elimination",
                tag="Fact",
                round=rnd,
                turn_in_round=i,
                confidence=1.0,
                source_phase="DAY_RESULT",
            ))

        elif etype == "werewolf_suicide":
            out.append(Observation(
                agent="SYSTEM", action="system_event",
                content=f"P{pid} 自爆并公开确认为狼人", target=pid,
                result="werewolf_suicide", tag="Fact", round=rnd,
                turn_in_round=i, confidence=1.0,
                source_phase="DAY_RESULT",
            ))

        elif etype == "hunter_shoot":
            target = ev.get("target")
            actor = f"P{pid}" if pid is not None else "SYSTEM"
            content = (f"猎人 P{pid} 开枪带走 P{target}"
                       if pid is not None else f"有猎人开枪带走 P{target}")
            out.append(Observation(
                agent=actor,
                action="system_event",
                content=content,
                target=target,
                result="hunter_shoot",
                tag="Fact",
                round=rnd,
                turn_in_round=i,
                confidence=1.0,
                source_phase="DAY_RESULT",
            ))

    return out
