"""Deterministic normalization for OSM speech observations.

The LLM is an extractor, not the authority for schema consistency.  This
module fills categorical payloads that are explicit in the extracted content,
removes duplicate acts from one utterance and keeps ``general_speech`` only
when no more specific public act survived validation.
"""

from dataclasses import replace
import re
from typing import Iterable, Optional, Sequence

from .observation_models import Observation


ROLE_WORDS = (
    (("预言家", "预言", "预牌"), "seer"),
    (("女巫", "巫牌"), "witch"),
    (("猎人", "枪牌", "带枪"), "hunter"),
    (("平民", "村民", "民牌", "白牌"), "villager"),
    (("狼人", "狼牌"), "werewolf"),
)
GOOD_CHECK_WORDS = ("金水", "银水", "好人")
WOLF_CHECK_WORDS = ("查杀", "验狼", "狼人", "铁狼")
NEGATIVE_VOTE_WORDS = ("不投", "不会投", "不想投", "不出", "不下", "不挂")


def _non_asserted_role_claim(content: str, role: Optional[str]) -> bool:
    """Reject a role mentioned only in a condition, negation or quotation."""
    role_words = dict((canonical, words) for words, canonical in ROLE_WORDS)
    words = role_words.get(role)
    if not words:
        return False
    if role == "werewolf":
        words = tuple(words) + ("狼",)
    token = "(?:" + "|".join(map(re.escape, words)) + ")"
    patterns = (
        rf"(?:如果|假如|要是|当|但凡).{{0,12}}(?:我|自己).{{0,5}}(?:是|拿|底牌).{{0,4}}{token}",
        rf"(?:我|自己).{{0,5}}(?:不是|不为|没拿|没有拿|不拿).{{0,4}}{token}",
        rf"(?:别人|他们|他|你).{{0,4}}(?:说|认为|觉得).{{0,8}}(?:我|自己).{{0,5}}(?:是|拿).{{0,4}}{token}",
    )
    return any(re.search(pattern, content) for pattern in patterns)


def infer_speech_result(action: str, content: str,
                        current: Optional[str] = None) -> Optional[str]:
    """Return the canonical categorical payload explicitly present in text."""
    if current is not None:
        return str(current)
    content = str(content or "")
    if action == "role_claim":
        for words, role in ROLE_WORDS:
            if any(word in content for word in words):
                return role
    elif action == "check_result":
        if any(word in content for word in GOOD_CHECK_WORDS):
            return "good"
        if any(word in content for word in WOLF_CHECK_WORDS):
            return "werewolf"
    elif action == "vote_intention":
        return ("not_vote" if any(word in content
                                  for word in NEGATIVE_VOTE_WORDS)
                else "vote")
    return None


def normalize_speech_observations(
        observations: Sequence[Observation],
        valid_player_ids: Optional[Iterable[int]] = None) -> list[Observation]:
    """Normalize one utterance without adding information absent from it.

    Invalid/incomplete relation acts are discarded instead of creating edges
    with unknown endpoints or polarity.  A lossless ``general_speech`` record
    remains as the fallback, so the original utterance is never lost.
    """
    observations = list(observations or ())
    if not observations:
        return []
    valid_players = (None if valid_player_ids is None
                     else {int(player) for player in valid_player_ids})
    speaker = observations[0].speaker_id
    raw_text = next((row.raw_text for row in observations if row.raw_text),
                    observations[0].content)
    semantic, general, seen = [], [], set()

    for original in observations:
        row = replace(original)
        if (row.target is not None and valid_players is not None
                and row.target not in valid_players):
            row.target = None
        row.result = infer_speech_result(row.action, row.content, row.result)

        if row.action == "role_claim":
            row.target = None
            if (row.result is None
                    or _non_asserted_role_claim(row.content, row.result)):
                continue
        elif row.action == "check_result":
            if row.target is None or row.result not in {"good", "werewolf"}:
                continue
        elif row.action in {"accusation", "defense"}:
            if row.action == "defense" and row.target is None:
                row.target = speaker
            if row.target is None:
                continue
        elif row.action == "vote_intention":
            if row.target is None or row.result not in {"vote", "not_vote"}:
                continue

        key = (row.action, row.target, row.result)
        if key in seen:
            continue
        seen.add(key)
        (general if row.action == "general_speech" else semantic).append(row)

    kept = semantic or general[:1]
    if not kept:
        source = observations[0]
        kept = [replace(
            source, action="general_speech", content=str(raw_text or "")[:200],
            target=None, result=None, tag="Claim", confidence=min(
                float(source.confidence), 0.5))]
    for index, row in enumerate(kept):
        row.act_index = index
        row.raw_text = raw_text if index == 0 else None
    return kept


def normalize_ledger(observations: Sequence[Observation], *, game_id: str,
                     valid_player_ids: Optional[Iterable[int]] = None
                     ) -> list[Observation]:
    """Normalize a complete ledger and assign new contiguous stable IDs."""
    output, index = [], 0
    observations = list(observations or ())
    while index < len(observations):
        current = observations[index]
        if current.speech_id is None:
            output.append(replace(current))
            index += 1
            continue
        end = index + 1
        while (end < len(observations)
               and observations[end].speech_id == current.speech_id):
            end += 1
        output.extend(normalize_speech_observations(
            observations[index:end], valid_player_ids))
        index = end

    for sequence_index, row in enumerate(output):
        row.sequence_index = sequence_index
        row.observation_id = f"{game_id}:O{sequence_index:06d}"
    return output
