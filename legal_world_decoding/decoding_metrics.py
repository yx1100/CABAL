"""Unified, fair evaluation metrics for CABAL and its baselines."""

from collections import Counter
import math
import random
from typing import Dict

ROLES = ("werewolf", "seer", "witch", "hunter", "villager")
ROLE_TO_ID = {role: i for i, role in enumerate(ROLES)}
DEEPSEEK_V4_FLASH_CNY_PRICING = {
    "currency": "CNY", "model": "deepseek-v4-flash",
    "cache_hit_per_million": 0.02,
    "cache_miss_per_million": 1.0,
    "output_per_million": 2.0,
}


def _mean(values):
    return sum(values) / len(values) if values else float("nan")


def _std(values):
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1))


def _safe_div(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def compute_ria(predictions: Dict[int, str], ground_truth: Dict[int, str]) -> float:
    return _safe_div(sum(predictions.get(pid) == role
                         for pid, role in ground_truth.items()), len(ground_truth))


def _confusion_counts(predictions, ground_truth, roles=ROLES):
    counts = {role: {"tp": 0, "fp": 0, "fn": 0, "support": 0}
              for role in roles}
    for pid, true_role in ground_truth.items():
        predicted = predictions.get(pid)
        if true_role in counts:
            counts[true_role]["support"] += 1
            if predicted == true_role:
                counts[true_role]["tp"] += 1
            else:
                counts[true_role]["fn"] += 1
        if predicted in counts and predicted != true_role:
            counts[predicted]["fp"] += 1
    return counts


def _metrics_from_counts(counts):
    result = {}
    for role, c in counts.items():
        precision = _safe_div(c["tp"], c["tp"] + c["fp"])
        recall = _safe_div(c["tp"], c["tp"] + c["fn"])
        result[role] = {
            **c,
            "precision": precision,
            "recall": recall,
            "f1": _safe_div(2 * precision * recall, precision + recall),
        }
    return result


def compute_per_role_metrics(predictions, ground_truth, roles=ROLES):
    return _metrics_from_counts(_confusion_counts(predictions, ground_truth, roles))


def validate_assignment(predictions, player_ids, role_counts, roles=ROLES,
                        role_count_options=None):
    expected = set(player_ids)
    actual = set(predictions)
    roles = tuple(roles)
    unknown = sorted({role for role in predictions.values() if role not in roles})
    predicted_counts = Counter(predictions.values())
    options = tuple(dict(option) for option in (
        role_count_options or (role_counts,)))
    expected_counts = {role: int(role_counts.get(role, 0)) for role in roles}
    valid = (actual == expected and not unknown and
             any(all(predicted_counts.get(role, 0) == option.get(role, 0)
                     for role in roles) for option in options))
    diagnostics = {
        "missing_players": sorted(expected - actual),
        "extra_players": sorted(actual - expected),
        "unknown_roles": unknown,
        "predicted_role_counts": dict(predicted_counts),
        "expected_role_counts": expected_counts,
    }
    if len(options) > 1:
        diagnostics["expected_role_count_options"] = options
    return valid, diagnostics


def evaluate_terminal(predictions, ground_truth, role_counts, roles=ROLES,
                      adversary_role=None, role_count_options=None):
    roles = tuple(roles)
    role_metrics = compute_per_role_metrics(predictions, ground_truth, roles)
    adversary_roles = ((adversary_role,) if isinstance(adversary_role, str)
                       else tuple(adversary_role or (
                           "werewolf" if "werewolf" in roles else roles[0],)))
    if set(adversary_roles) - set(roles):
        raise ValueError("adversary roles must belong to the role schema")
    adversary_counts = {"tp": 0, "fp": 0, "fn": 0, "support": 0}
    adversary_set = set(adversary_roles)
    for player, true_role in ground_truth.items():
        true_positive = true_role in adversary_set
        predicted_positive = predictions.get(player) in adversary_set
        adversary_counts["support"] += int(true_positive)
        adversary_counts["tp"] += int(true_positive and predicted_positive)
        adversary_counts["fp"] += int(not true_positive and predicted_positive)
        adversary_counts["fn"] += int(true_positive and not predicted_positive)
    adversary = _metrics_from_counts({"adversary": adversary_counts})["adversary"]
    legacy = roles == ROLES and adversary_roles == ("werewolf",)
    valid, assignment_diagnostics = validate_assignment(
        predictions, ground_truth.keys(), role_counts, roles,
        role_count_options)
    macro_f1 = _mean([role_metrics[role]["f1"] for role in roles])
    exact = (set(predictions) == set(ground_truth) and
             all(predictions.get(pid) == role for pid, role in ground_truth.items()))
    terminal_metrics = {
            "ria": compute_ria(predictions, ground_truth),
            "macro_f1": macro_f1,
            "game_exact_match": float(exact),
            "wolf_precision": adversary["precision"],
            "wolf_recall": adversary["recall"],
            "wolf_f1": adversary["f1"],
            "valid_assignment": float(valid),
    }
    if not legacy:
        terminal_metrics.update({
            "adversary_precision": adversary["precision"],
            "adversary_recall": adversary["recall"],
            "adversary_f1": adversary["f1"],
        })
    result = {
        "terminal_metrics": terminal_metrics,
        "role_metrics": role_metrics,
        "diagnostics": {"assignment": assignment_diagnostics},
    }
    if not legacy:
        result.update({
            "adversary_role": (adversary_roles[0]
                                if len(adversary_roles) == 1
                                else adversary_roles),
            "adversary_counts": adversary_counts,
        })
    return result


def aggregate_terminal_evaluations(evaluations):
    if not evaluations:
        return {}
    roles = tuple(evaluations[0]["role_metrics"])
    legacy = roles == ROLES and "adversary_counts" not in evaluations[0]
    adversary_role = evaluations[0].get(
        "adversary_role", "werewolf" if "werewolf" in roles else roles[0])
    counts = {role: {"tp": 0, "fp": 0, "fn": 0, "support": 0}
              for role in roles}
    for evaluation in evaluations:
        for role, values in evaluation["role_metrics"].items():
            for key in counts[role]:
                counts[role][key] += values[key]
    role_metrics = _metrics_from_counts(counts)
    total_correct = sum(v["tp"] for v in counts.values())
    total_players = sum(v["support"] for v in counts.values())
    if legacy:
        adversary_counts = counts["werewolf"]
        adversary = role_metrics["werewolf"]
    else:
        adversary_counts = {key: sum(
            evaluation.get("adversary_counts", {}).get(key, 0)
            for evaluation in evaluations)
            for key in ("tp", "fp", "fn", "support")}
        adversary = _metrics_from_counts(
            {"adversary": adversary_counts})["adversary"]
    exact = [e["terminal_metrics"]["game_exact_match"] for e in evaluations]
    valid = [e["terminal_metrics"]["valid_assignment"] for e in evaluations]
    per_game_ria = [e["terminal_metrics"]["ria"] for e in evaluations]
    terminal_metrics = {
            "ria": _safe_div(total_correct, total_players),
            "ria_game_mean": _mean(per_game_ria),
            "ria_game_std": _std(per_game_ria),
            "macro_f1": _mean([role_metrics[r]["f1"] for r in roles]),
            "game_exact_match": _mean(exact),
            "wolf_precision": adversary["precision"],
            "wolf_recall": adversary["recall"],
            "wolf_f1": adversary["f1"],
            "valid_assignment_rate": _mean(valid),
    }
    if not legacy:
        terminal_metrics.update({
            "adversary_precision": adversary["precision"],
            "adversary_recall": adversary["recall"],
            "adversary_f1": adversary["f1"],
        })
    result = {
        "n_games": len(evaluations),
        "terminal_metrics": terminal_metrics,
        "role_metrics": role_metrics,
    }
    if not legacy:
        result.update({"adversary_role": adversary_role,
                       "adversary_counts": adversary_counts})
    return result


def aggregate_probability_evaluations(evaluations):
    valid = [e for e in evaluations if e and e.get("available")]
    if not valid:
        return {"available": False, "n_games": 0}
    keys = ["nll", "brier", "wolf_auroc", "marginal_accuracy"]
    if all("adversary_auroc" in evaluation for evaluation in valid):
        keys.append("adversary_auroc")
    return {"available": True, "n_games": len(valid), **{
        key: _mean([e[key] for e in valid if not math.isnan(e[key])])
        for key in keys}}


def compute_efficiency(elapsed_seconds, api_calls=0, usage=None, pricing=None):
    usage = dict(usage or {})
    hit = int(usage.get("prompt_cache_hit_tokens", 0) or 0)
    miss = int(usage.get("prompt_cache_miss_tokens", 0) or 0)
    prompt = int(usage.get("prompt_tokens", hit + miss) or 0)
    completion = int(usage.get("completion_tokens", 0) or 0)
    pricing = pricing or {}
    required = ("cache_hit_per_million", "cache_miss_per_million",
                "output_per_million")
    cost = None
    if all(key in pricing for key in required):
        # Some providers omit cache split; conservatively charge unsplit prompt
        # tokens at the cache-miss rate.
        unsplit = max(0, prompt - hit - miss)
        cost = ((hit * pricing[required[0]] +
                 (miss + unsplit) * pricing[required[1]] +
                 completion * pricing[required[2]]) / 1_000_000)
    return {"elapsed_seconds": elapsed_seconds, "api_calls": int(api_calls),
            "prompt_tokens": prompt, "completion_tokens": completion,
            "cache_hit_tokens": hit, "cache_miss_tokens": miss,
            "estimated_cost_cny": cost, "pricing": pricing or None}


def _as_probability_rows(probabilities, player_ids, roles=ROLES):
    if hasattr(probabilities, "detach"):
        probabilities = probabilities.detach().cpu().tolist()
    if isinstance(probabilities, dict):
        return [[probabilities.get(pid, {}).get(role) for role in roles]
                for pid in player_ids]
    return [list(row) for row in probabilities]


def logarithmic_probability_pool(backbone, corrected, correction_weight):
    """Geometrically blend two normalized role-probability matrices.

    ``correction_weight=0`` is the untouched backbone and ``1`` is the full
    corrected model.  Intermediate values implement a bounded residual in log
    probability space, which is appropriate when the correction is evidence
    rather than a second independent classifier.
    """
    if (isinstance(correction_weight, bool)
            or not isinstance(correction_weight, (int, float))
            or not math.isfinite(correction_weight)
            or not 0 <= correction_weight <= 1):
        raise ValueError("correction_weight must be in [0, 1]")
    left = [list(row) for row in backbone]
    right = [list(row) for row in corrected]
    if (not left or len(left) != len(right)
            or any(len(a) == 0 or len(a) != len(b)
                   for a, b in zip(left, right))):
        raise ValueError("probability matrices must have the same shape")
    if any(not isinstance(value, (int, float))
           or not math.isfinite(value) or value < 0
           for rows in (left, right) for row in rows for value in row):
        raise ValueError("probabilities must be finite and non-negative")
    if any(abs(sum(row) - 1.0) > 1e-5
           for rows in (left, right) for row in rows):
        raise ValueError("each probability row must sum to one")
    weight = float(correction_weight)
    if weight == 0.0:
        return left
    if weight == 1.0:
        return right
    output = []
    for base_row, corrected_row in zip(left, right):
        logits = [
            (1 - weight) * math.log(max(1e-15, base))
            + weight * math.log(max(1e-15, correction))
            for base, correction in zip(base_row, corrected_row)
        ]
        maximum = max(logits)
        values = [math.exp(value - maximum) for value in logits]
        total = sum(values)
        output.append([value / total for value in values])
    return output


def decode_constrained(probabilities, player_ids, role_counts, fixed_roles=None,
                       roles=ROLES, role_count_options=None):
    """Return the maximum-score complete assignment under public role quotas."""
    roles = tuple(roles)
    rows = _as_probability_rows(probabilities, player_ids, roles)
    options = tuple(dict(option) for option in (
        role_count_options or (role_counts,)))
    if (len(rows) != len(player_ids)
            or any(sum(option.values()) != len(player_ids)
                   for option in options)):
        raise ValueError("player count and role quotas must match")
    unknown = set().union(*(set(option) for option in options)) - set(roles)
    if unknown or any(not isinstance(n, int) or n < 0
                      for option in options for n in option.values()):
        raise ValueError(f"invalid role quotas: {options}")
    if any(len(row) != len(roles) for row in rows):
        raise ValueError("each probability row must cover all roles")
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
           for row in rows for value in row):
        raise ValueError("probabilities must be finite and non-negative")
    fixed_roles = dict(fixed_roles or ())
    if set(fixed_roles) - set(player_ids):
        raise ValueError("fixed role references an unknown player")
    if set(fixed_roles.values()) - set(roles):
        raise ValueError("fixed role contains an unknown role")
    fixed_counts = Counter(fixed_roles.values())
    if not any(all(fixed_counts[role] <= option.get(role, 0)
                   for role in fixed_counts) for option in options):
        raise ValueError("fixed roles exceed public role quotas")

    quotas = tuple(tuple(option.get(role, 0) for role in roles)
                   for option in options)
    states = {quota: (0.0, ()) for quota in quotas}
    eps = 1e-15
    for player_id, row in zip(player_ids, rows):
        next_states = {}
        for remaining, (score, assignment) in states.items():
            for role_id, count in enumerate(remaining):
                if count == 0:
                    continue
                if (player_id in fixed_roles
                        and roles[role_id] != fixed_roles[player_id]):
                    continue
                updated = list(remaining)
                updated[role_id] -= 1
                updated = tuple(updated)
                candidate = (score + math.log(max(eps, float(row[role_id]))),
                             assignment + (role_id,))
                if updated not in next_states or candidate[0] > next_states[updated][0]:
                    next_states[updated] = candidate
        states = next_states
    final = states.get((0,) * len(roles))
    if final is None:
        raise ValueError("no legal assignment satisfies the role quotas")
    return {pid: roles[role_id]
            for pid, role_id in zip(player_ids, final[1])}


def evaluate_probabilities(probabilities, ground_truth, player_ids,
                           tolerance=1e-5, roles=ROLES,
                           adversary_role=None):
    if probabilities is None:
        return {"available": False, "diagnostics": ["probabilities_not_provided"]}
    roles = tuple(roles)
    role_to_id = {role: index for index, role in enumerate(roles)}
    adversary_roles = ((adversary_role,) if isinstance(adversary_role, str)
                       else tuple(adversary_role or (
                           "werewolf" if "werewolf" in roles else roles[0],)))
    if set(adversary_roles) - set(roles):
        raise ValueError("adversary roles must belong to the role schema")
    rows = _as_probability_rows(probabilities, player_ids, roles)
    errors = []
    if len(rows) != len(player_ids):
        errors.append("player_count_mismatch")
    for i, row in enumerate(rows):
        if len(row) != len(roles):
            errors.append(f"player_{player_ids[i]}:role_count_mismatch")
            continue
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in row):
            errors.append(f"player_{player_ids[i]}:non_finite_or_missing")
        elif any(x < -tolerance or x > 1 + tolerance for x in row):
            errors.append(f"player_{player_ids[i]}:out_of_range")
        elif abs(sum(row) - 1.0) > tolerance:
            errors.append(f"player_{player_ids[i]}:not_normalized")
    if errors:
        return {"available": False, "diagnostics": errors}

    rows = [[min(1.0, max(0.0, x)) for x in row] for row in rows]
    rows = [[x / sum(row) for x in row] for row in rows]

    true_probs, brier_terms, y_true, wolf_scores = [], [], [], []
    for pid, row in zip(player_ids, rows):
        true_id = role_to_id[ground_truth[pid]]
        true_probs.append(row[true_id])
        brier_terms.append(sum((p - float(j == true_id)) ** 2
                               for j, p in enumerate(row)))
        y_true.append(int(ground_truth[pid] in adversary_roles))
        wolf_scores.append(sum(row[role_to_id[role]]
                               for role in adversary_roles))
    eps = 1e-15
    result = {
        "available": True,
        "nll": -_mean([math.log(max(eps, p)) for p in true_probs]),
        "brier": _mean(brier_terms),
        "wolf_auroc": _simple_auc(y_true, wolf_scores),
        "marginal_accuracy": _mean(true_probs),
        "diagnostics": [],
    }
    if not (roles == ROLES and adversary_roles == ("werewolf",)):
        result.update({
            "adversary_role": (adversary_roles[0]
                                if len(adversary_roles) == 1
                                else adversary_roles),
            "adversary_auroc": _simple_auc(y_true, wolf_scores),
        })
    return result


def _simple_auc(y_true, scores):
    positives = [score for score, label in zip(scores, y_true) if label]
    negatives = [score for score, label in zip(scores, y_true) if not label]
    if not positives or not negatives:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def paired_bootstrap_ci(values_a, values_b, n_resamples=10_000, seed=42):
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("paired samples must be non-empty and have equal length")
    diffs = [a - b for a, b in zip(values_a, values_b)]
    rng = random.Random(seed)
    samples = sorted(_mean([diffs[rng.randrange(len(diffs))] for _ in diffs])
                     for _ in range(n_resamples))
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[min(n_resamples - 1, int(0.975 * n_resamples))]
    return {"mean_difference": _mean(diffs), "ci_95": [lo, hi],
            "n_pairs": len(diffs), "n_resamples": n_resamples, "seed": seed}


def paired_permutation_test(values_a, values_b, n_resamples=10_000, seed=42):
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("paired samples must be non-empty and have equal length")
    diffs = [a - b for a, b in zip(values_a, values_b)]
    observed = abs(_mean(diffs))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        permuted = _mean([d if rng.random() < 0.5 else -d for d in diffs])
        extreme += abs(permuted) >= observed
    p = (extreme + 1) / (n_resamples + 1)
    return {"mean_difference": _mean(diffs), "p_value": p,
            "significant": p < 0.05, "n_pairs": len(diffs),
            "n_resamples": n_resamples, "seed": seed}


def holm_correction(p_values, alpha=0.05):
    ordered = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, (index, p_value) in enumerate(ordered):
        running = max(running, min(1.0, (len(p_values) - rank) * p_value))
        adjusted[index] = running
    return [{"p_value": p, "adjusted_p_value": adj, "significant": adj < alpha}
            for p, adj in zip(p_values, adjusted)]
