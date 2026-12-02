"""Read-only views over the O_t evidence ledger for downstream modules."""

from collections import OrderedDict
from typing import Iterable, List, Dict

from .observation_models import Observation
from .relation_graph import DEATH_RESULTS


def speech_evidence(O_t: Iterable[Observation]) -> List[Dict]:
    """Return one evidence row per original public speech, in ledger order.

    A speech may produce several semantic acts.  The raw utterance is retained
    once while the structured acts are attached as metadata.  No ground-truth
    role is included.
    """
    groups = OrderedDict()
    for obs in O_t or []:
        if not obs.is_speech_evidence or obs.speaker_id is None:
            continue
        key = obs.speech_id
        row = groups.setdefault(key, {
            "evidence_id": key,
            "speaker": obs.speaker_id,
            "round": obs.round,
            "phase": obs.source_phase,
            "turn": obs.turn_in_round,
            "sequence_index": obs.sequence_index,
            "end_sequence_index": obs.sequence_index,
            "text": obs.raw_text or obs.content,
            "observation_ids": [],
            "acts": [],
        })
        if obs.raw_text and not row.get("raw_text_seen"):
            row["text"] = obs.raw_text
            row["raw_text_seen"] = True
        row["observation_ids"].append(obs.observation_id)
        row["end_sequence_index"] = max(row["end_sequence_index"], obs.sequence_index)
        row["acts"].append({
            "action": obs.action,
            "content": obs.content,
            "target": obs.target,
            "result": obs.result,
            "tag": obs.tag,
            "confidence": obs.confidence,
        })
    rows = list(groups.values())
    for row in rows:
        row.pop("raw_text_seen", None)
    return rows


def death_events(O_t: Iterable[Observation]) -> List[Observation]:
    """Return canonical public death observations without duplicate targets."""
    result, seen = [], set()
    for obs in O_t or []:
        if (obs.action == "system_event" and obs.result in DEATH_RESULTS
                and obs.target is not None and obs.target not in seen):
            seen.add(obs.target)
            result.append(obs)
    return result


def evidence_up_to_round(O_t: Iterable[Observation], round_num: int) -> List[Observation]:
    return [obs for obs in (O_t or []) if obs.round <= round_num]
