#!/usr/bin/env python3
"""Evaluate OSM semantic extraction against the reference annotation sample."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relational_grounding.observation_evidence import speech_evidence
from relational_grounding.validate_grounding import load_osm_pair

# Whether a scored prompt is independent of this gold set depends on whether
# the gold set existed when the prompt was written.  v1 predates it, so its
# audit is held-out.  v3 was revised *because* this audit found defense recall
# at 0.30, then re-scored on the same 40 speeches -- that is calibration
# evidence, and reporting it as a blind held-out audit would overstate it.
PROMPT_INDEPENDENCE = {
    "werewolf-compact-calibrated-v1": (
        "held_out_audit",
        "independent: the prompt predates this gold set"),
    "werewolf-compact-calibrated-v3": (
        "development_prompt_calibration_audit",
        "not_independent_final_audit: the prompt was revised against these "
        "same 40 speeches and then re-scored on them"),
}


def _independence(prompt_versions):
    """Audit scope for the prompts actually scored, refusing to guess."""
    scopes, statuses = set(), set()
    for version in prompt_versions:
        scope, status = PROMPT_INDEPENDENCE.get(
            version, ("unknown_prompt", "unknown: prompt not classified"))
        scopes.add(scope)
        statuses.add(status)
    return {"audit_scope": sorted(scopes)[0] if len(scopes) == 1
                           else "mixed_prompt_versions",
            "independence_status": sorted(statuses)[0] if len(statuses) == 1
                                   else "mixed: see parser_prompt_versions"}


def _rows(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _without_redundant_general(actions):
    actions = list(actions)
    if any(row["action"] != "general_speech" for row in actions):
        return [row for row in actions if row["action"] != "general_speech"]
    return actions


def _semantic_result(row):
    """Return the documented semantic payload when O_t stores it in content.

    Historical OSM v2 files leave ``result`` empty for speech actions.  The
    projection itself already derives role/check semantics from ``content``;
    evaluation applies the same deterministic convention instead of treating
    an empty serialization field as a missed action.
    """
    if row.get("result") is not None:
        return row["result"]
    action = row.get("action")
    content = str(row.get("content") or "")
    if action == "role_claim":
        for words, role in (
            (("预言家", "预言", "预牌"), "seer"),
            (("女巫", "巫牌"), "witch"),
            (("猎人", "枪牌", "带枪"), "hunter"),
            (("平民", "村民", "民牌", "白牌"), "villager"),
            (("狼人", "狼牌"), "werewolf"),
        ):
            if any(word in content for word in words):
                return role
    elif action == "check_result":
        if any(word in content for word in ("金水", "银水", "好人")):
            return "good"
        if any(word in content for word in ("查杀", "验狼", "狼人", "铁狼")):
            return "werewolf"
    elif action == "vote_intention":
        negative = ("不投", "不会投", "不想投", "不出", "不下", "不挂")
        return "not_vote" if any(word in content for word in negative) else "vote"
    return None


def _canonical_action(row, speaker):
    result = dict(row)
    if (result.get("action") == "defense" and result.get("target") is None):
        result["target"] = speaker
    result["result"] = _semantic_result(result)
    return result


def _public_action(row):
    """Keep only categorical fields needed to audit the published scores."""
    return {key: row.get(key) for key in (
        "action", "target", "result", "tag",
    )}


def _action_key(row):
    action = row["action"]
    if action == "role_claim":
        return action, row.get("result")
    if action in {"check_result", "vote_intention"}:
        return action, row.get("target"), row.get("result")
    if action in {"accusation", "defense"}:
        return action, row.get("target")
    return (action,)


def _score(gold, predicted, key):
    gold_counts, predicted_counts = Counter(map(key, gold)), Counter(
        map(key, predicted))
    true_positive = sum((gold_counts & predicted_counts).values())
    n_gold, n_predicted = sum(gold_counts.values()), sum(predicted_counts.values())
    precision = true_positive / n_predicted if n_predicted else float(n_gold == 0)
    recall = true_positive / n_gold if n_gold else float(n_predicted == 0)
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1,
            "true_positive": true_positive, "gold": n_gold,
            "predicted": n_predicted}


AGREEMENT_ACTIONS = ("role_claim", "check_result", "accusation", "defense",
                     "vote_intention", "general_speech")


def _cohen_kappa(pairs):
    """Cohen's kappa over binary (first, second) decisions."""
    total = len(pairs)
    if not total:
        return None
    observed = sum(first == second for first, second in pairs) / total
    expected = sum(
        (sum(first == value for first, _ in pairs) / total)
        * (sum(second == value for _, second in pairs) / total)
        for value in (True, False))
    if expected >= 1:
        # No variance to correct for: chance agreement is already total, so
        # kappa is 0/0.  Report it as undefined and let observed_agreement
        # carry the finding rather than emitting a flattering 1.0.
        return None
    return (observed - expected) / (1 - expected)


def _inter_annotator_agreement(gold_rows):
    """Agreement between the two annotators on the doubly-labelled subset.

    The unit is one (speech, action type) presence decision: an extraction
    task has no fixed item set, so kappa is only defined once the labels are
    projected onto a closed vocabulary that both annotators had to decide on.
    """
    overlap = [row for row in gold_rows if row.get("second_annotator_actions")]
    if not overlap:
        return {"n_reviewers": 1 if any(
            row.get("annotation_status") == "human_verified"
            for row in gold_rows) else 0,
            "n_double_annotated_speeches": 0,
            "cohen_kappa": None,
            "unit": None}
    pairs, exact = [], 0
    for row in overlap:
        first = {item["action"] for item in row["gold_actions"]}
        second = {item["action"] for item in row["second_annotator_actions"]}
        exact += first == second
        pairs.extend((action in first, action in second)
                     for action in AGREEMENT_ACTIONS)
    return {
        "n_reviewers": 2,
        "n_double_annotated_speeches": len(overlap),
        "cohen_kappa": _cohen_kappa(pairs),
        "observed_agreement": sum(a == b for a, b in pairs) / len(pairs),
        "speech_action_set_exact_agreement": exact / len(overlap),
        "unit": "binary presence of each action type per speech",
        "action_vocabulary": list(AGREEMENT_ACTIONS),
    }


def evaluate(gold_rows, osm_dir):
    status_counts = Counter(row.get("annotation_status") for row in gold_rows)
    by_game = defaultdict(list)
    for row in gold_rows:
        if row.get("annotation_status") not in {"complete", "human_verified"}:
            raise ValueError(f"unfinished annotation: {row['annotation_id']}")
        by_game[row["game_id"]].append(row)

    all_gold, all_predicted, per_speech = [], [], []
    # Which extractor produced the outputs being scored.  Without this the
    # file is an audit of an unnamed prompt, and a later recalibration makes
    # it silently wrong rather than visibly stale.
    prompt_versions = Counter()
    for game_id, rows in sorted(by_game.items()):
        folder = Path(osm_dir) / game_id
        observations, graph = load_osm_pair(
            folder / f"{game_id}_O_t.jsonl",
            folder / f"{game_id}_G_t.json", require_full=True)
        prompt_versions[getattr(graph, "parser_prompt_version", "") or
                        "unrecorded"] += 1
        predicted_by_id = {row["evidence_id"]: row["acts"]
                           for row in speech_evidence(observations)}
        for row in rows:
            if row["evidence_id"] not in predicted_by_id:
                raise ValueError(f"OSM speech missing: {row['evidence_id']}")
            speaker = row["speaker"]
            gold = [_canonical_action(item, speaker) for item in
                    _without_redundant_general(row["gold_actions"])]
            predicted = [_canonical_action(item, speaker) for item in
                         _without_redundant_general(
                             predicted_by_id[row["evidence_id"]])]
            all_gold.extend(gold)
            all_predicted.extend(predicted)
            per_speech.append({
                "annotation_id": row["annotation_id"],
                "action_exact_match": Counter(
                    item["action"] for item in gold) == Counter(
                        item["action"] for item in predicted),
                "gold_actions": [_public_action(item) for item in gold],
                "predicted_actions": [
                    _public_action(item) for item in predicted],
            })

    target_actions = {"accusation", "defense", "vote_intention",
                      "check_result"}
    result_actions = {"role_claim", "check_result", "vote_intention"}
    metrics = {
        "action": _score(all_gold, all_predicted,
                         lambda row: row["action"]),
        "action_target": _score(
            [row for row in all_gold if row["action"] in target_actions],
            [row for row in all_predicted if row["action"] in target_actions],
            lambda row: (row["action"], row.get("target"))),
        "semantic_payload": _score(
            [row for row in all_gold if row["action"] in result_actions],
            [row for row in all_predicted if row["action"] in result_actions],
            lambda row: (row["action"], row.get("result"))),
        "action_tag": _score(all_gold, all_predicted,
                             lambda row: (row["action"], row.get("tag"))),
        "speech_exact_match": (sum(row["action_exact_match"]
                                    for row in per_speech) / len(per_speech)),
    }
    action_types = sorted({row["action"] for row in all_gold + all_predicted})
    metrics["per_action"] = {
        action: _score(
            [row for row in all_gold if row["action"] == action],
            [row for row in all_predicted if row["action"] == action],
            _action_key)
        for action in action_types
    }
    return {"schema_version": 4, "model_name": "CABAL",
            "parser_prompt_versions": dict(prompt_versions),
            **_independence(prompt_versions),
            "n_speeches": len(per_speech), "n_games": len(by_game),
            "reference_annotation": {
                "status_counts": dict(status_counts),
                "human_corrections": sum(
                    bool(row.get("human_correction")) for row in gold_rows),
                **_inter_annotator_agreement(gold_rows),
            },
            "normalization": {
                "self_defense_null_target": "speaker",
                "speech_result_fallback": "deterministic_content_parse",
                "gold_labels_not_modified": True,
            },
            "metrics": metrics, "per_speech": per_speech}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gold", default=ROOT / "data/relation_annotations/osm_gold_40.jsonl")
    parser.add_argument("--osm-dir", default=ROOT / "data/relational_grounding")
    parser.add_argument("--output",
                        default=ROOT / "results/current/osm_quality.json")
    args = parser.parse_args()
    result = evaluate(_rows(args.gold), args.osm_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(output)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
