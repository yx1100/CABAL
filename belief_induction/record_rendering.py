"""Compact public O_t/G_t summaries for terminal DHI inference."""

from public_record.game_data import public_death_cause
from relational_grounding.observation_evidence import speech_evidence


def bounded_lines(lines, budget):
    """Keep newest complete records without cutting a record in the middle."""
    lines = [str(line) for line in lines if str(line)]
    kept, size = [], 0
    for line in reversed(lines):
        extra = len(line) + (1 if kept else 0)
        if kept and size + extra > budget:
            break
        if not kept and len(line) > budget:
            kept.append(line)
            size = len(line)
            break
        kept.append(line)
        size += extra
    kept.reverse()
    return "\n".join(kept), len(lines) - len(kept)


def public_timeline(observations):
    """Render public O_t evidence once, in strict ledger order."""
    observations = sorted(
        (row for row in (observations or ()) if row.visibility == "public"),
        key=lambda row: row.sequence_index)
    speeches = {row["evidence_id"]: row
                for row in speech_evidence(observations)}
    seen_speeches, lines = set(), []
    for observation in observations:
        if observation.is_speech_evidence:
            if observation.speech_id in seen_speeches:
                continue
            seen_speeches.add(observation.speech_id)
            speech = speeches[observation.speech_id]
            acts = []
            for act in speech["acts"]:
                if act["action"] == "general_speech":
                    continue
                target = (f"→P{act['target']}"
                          if act.get("target") is not None else "")
                detail = act.get("result")
                if not detail and act["action"] in ("role_claim", "check_result"):
                    detail = act.get("content")
                acts.append(f"{act['action']}{target}"
                            + (f"({detail})" if detail else ""))
            header = (f"[{speech['sequence_index']}-"
                      f"{speech['end_sequence_index']} R{speech['round']} "
                      f"{speech['phase']}] P{speech['speaker']}发言：{speech['text']}")
            lines.append(header + (f"\n  OSM：{'; '.join(acts)}" if acts else ""))
        else:
            lines.append(
                f"[{observation.sequence_index} R{observation.round} "
                f"{observation.source_phase}] "
                f"{observation.content or observation.raw_text or observation.action}")
    return "\n".join(lines)


def raw_public_timeline(public_view):
    """Render raw speeches and mechanical events without OSM semantics."""
    lines = []
    for phase in sorted(public_view.get("phases", ()),
                        key=lambda value: value.get("seq", 0)):
        prefix = (f"[{phase.get('seq', 0)} R{phase.get('round', 0)} "
                  f"{phase.get('phase', '')}]")
        if phase.get("message"):
            lines.append(f"{prefix} 公告：{phase['message']}")
        for speech in phase.get("speeches", ()):
            lines.append(
                f"{prefix} P{speech['player_id']}发言：{speech['speech']}")
        for vote in phase.get("votes", ()):
            lines.append(
                f"{prefix} P{vote['voter_id']}投票P{vote['target']}")
        if phase.get("result"):
            lines.append(f"{prefix} 公开结果：{phase['result']}")
        for event in phase.get("events", ()):
            if event.get("type") == "last_words":
                lines.append(
                    f"{prefix} P{event['player_id']}遗言：{event['speech']}")
                continue
            public_fields = [f"type={event.get('type')}"]
            for key in ("player_id", "target", "cause"):
                if event.get(key) is not None:
                    value = (public_death_cause(event[key]) if key == "cause"
                             else event[key])
                    public_fields.append(f"{key}={value}")
            lines.append(f"{prefix} 公开事件：" + ", ".join(public_fields))
        for event in phase.get("public_events", ()):
            public_fields = [f"action={event.get('action')}"]
            for key in ("agent", "target", "result"):
                if event.get(key) is not None:
                    public_fields.append(f"{key}={event[key]}")
            if event.get("content") and not phase.get("message"):
                public_fields.append(f"content={event['content']}")
            lines.append(f"{prefix} 公开事件：" + ", ".join(public_fields))
    return "\n".join(lines)


def graph_summary_lines(graph):
    if graph is None:
        return ["（尚无图状态）"]
    lines = [
        f"图截至R{graph.current_round}，观测={graph.observation_count}，"
        f"关系边={len(graph.edges)}"
    ]
    for pid, state in sorted(graph.players.items()):
        parts = ["存活" if state.is_alive else
                 f"出局(R{state.death_round},原因={state.death_cause or '未知'})"]
        if state.claimed_role:
            parts.append(f"当前声明={state.claimed_role}")
        parts.extend([
            f"发言/推理/情绪={state.speech_count}/{state.inference_count}/{state.emotional_count}",
            f"角色声明次数={state.role_claim_count}",
            f"指控出/入={state.accusations_made}/{state.accusations_received}",
            f"投票意向出/入={state.vote_intentions_made}/{state.vote_intentions_received}",
            f"实投出/入={state.votes_cast}/{state.votes_received}",
            f"辩护出/入={state.defenses_made}/{state.defenses_received}",
            f"公开查验出/入={state.checks_declared}/{state.checks_received}",
        ])
        lines.append(f"P{pid}: " + "，".join(parts))
    return lines


def graph_summary(graph, budget=3000):
    return bounded_lines(graph_summary_lines(graph), budget)
