"""Leakage-aware adapters for the public Avalon-NLU and Mafia-UCB releases."""

from collections import Counter
import csv
import hashlib
import json
import os
import re


PLAYER_RE = re.compile(r"player-(\d+)", re.I)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _numeric_values(table):
    return [value for _, value in sorted(table.items(), key=lambda row: int(row[0]))]


def _player_id(text):
    match = PLAYER_RE.search(text or "")
    return int(match.group(1)) if match else None


def _public_event(action, content, *, agent="SYSTEM", target=None,
                  result=None, tag="Fact"):
    return {"agent": agent, "action": action, "content": content,
            "target": target, "result": result, "tag": tag,
            "confidence": 1.0}


def convert_avalon_file(path):
    """Convert one Avalon JSON file without using beliefs/annotations as input."""
    with open(path, encoding="utf-8") as stream:
        raw = json.load(stream)
    users = _numeric_values(raw["users"])
    players = []
    for user in users:
        role = re.sub(r"-\d+$", "", user["role"].lower())
        players.append({"id": int(user["index"]), "role": role})
    if sorted(player["id"] for player in players) != list(range(1, 7)):
        raise ValueError(f"{path}: Avalon player ids must be 1..6")
    expected = Counter({"merlin": 1, "percival": 1, "morgana": 1,
                        "assassin": 1, "servant": 2})
    if Counter(player["role"] for player in players) != expected:
        raise ValueError(f"{path}: unexpected Avalon role configuration")

    phases, current_team, proposal_leader = [], (), None
    counts = Counter()
    for seq, message in enumerate(_numeric_values(raw["messages"])):
        text = str(message.get("msg", "")).strip()
        quest = int(message.get("quest") or 0)
        turn = int(message.get("turn") or 0)
        if message.get("player") != "system":
            speaker = _player_id(message.get("player"))
            if speaker is None:
                raise ValueError(f"{path}: unknown Avalon speaker")
            phases.append({"seq": seq, "round": quest,
                           "phase": "AVALON_DISCUSSION",
                           "speeches": [{"player_id": speaker,
                                         "speech": text, "turn": turn}]})
            counts["public_speeches"] += 1
            continue

        events = []
        proposal = re.match(r"player-(\d+) proposed a party:\s*(.*)", text, re.I)
        vote = re.match(r"party vote outcome:\s*(.*)", text, re.I)
        if proposal:
            proposal_leader = int(proposal.group(1))
            current_team = tuple(int(value) for value in
                                 re.findall(r"player-(\d+)", proposal.group(2), re.I))
            for member in current_team:
                events.append(_public_event(
                    "team_proposal", text, agent=f"P{proposal_leader}",
                    target=member, tag="Fact"))
            counts["team_proposals"] += 1
        elif vote:
            for voter, choice in re.findall(
                    r"player-(\d+):\s*(yes|no)", vote.group(1), re.I):
                action = "team_approve" if choice.lower() == "yes" else "team_reject"
                events.append(_public_event(
                    action, text, agent=f"P{int(voter)}",
                    target=proposal_leader, result=choice.lower()))
                counts[action] += 1
        elif re.fullmatch(r"quest (succeeded|failed)!", text, re.I):
            outcome = "success" if "succeeded" in text.lower() else "failure"
            for index, source in enumerate(current_team):
                for target in current_team[index + 1:]:
                    events.append(_public_event(
                        f"quest_{outcome}_team", text, agent=f"P{source}", target=target,
                        result=outcome))
            events.append(_public_event("system_event", text,
                                        result=f"quest_{outcome}"))
            counts[f"quest_{outcome}"] += 1
        else:
            lowered = text.lower()
            result = None
            if "evil wins" in lowered or "evil has failed three quests" in lowered:
                result = "evil_win"
            elif "good wins" in lowered or "good won" in lowered:
                result = "good_win"
            events.append(_public_event("system_event", text, result=result))
            counts["other_system_messages"] += 1
        phases.append({"seq": seq, "round": quest, "phase": "AVALON_EVENT",
                       "message": text, "public_events": events})
        counts["public_system_messages"] += 1

    stem = os.path.splitext(os.path.basename(path))[0]
    game = {
        "game_id": f"game_avalon_{stem}", "game_type": "avalon_nlu",
        "config": {"players": sorted(players, key=lambda row: row["id"])},
        "phases": phases,
        "source": {"dataset": "Avalon-NLU", "record_id": stem,
                   "raw_sha256": _sha256(path)},
        "preprocessing": {
            "public_input_fields": ["messages"],
            "private_label_field": "users.role",
            "excluded_inference_fields": ["beliefs", "persuasion"],
        },
    }
    counts["excluded_beliefs"] = len(raw.get("beliefs", {}))
    counts["excluded_persuasion_annotations"] = len(raw.get("persuasion", {}))
    return game, dict(counts)


def _read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _truthy_failure(value):
    return str(value or "").strip().lower() in {"1", "true", "t", "yes"}


def _replace_names(text, name_to_pid):
    output = str(text or "")
    for name in sorted(name_to_pid, key=len, reverse=True):
        output = output.replace(name, f"P{name_to_pid[name]}")
    return output


def convert_mafia_directory(path):
    """Convert one Mafia game, excluding every night text and night vote."""
    nodes = _read_csv(os.path.join(path, "node.csv"))
    rows = _read_csv(os.path.join(path, "info.csv"))
    networks = _read_csv(os.path.join(path, "network.csv"))
    nodes = [row for row in nodes if row.get("type") in {"mafioso", "bystander"}]
    nodes.sort(key=lambda row: int(row["id"]))
    node_to_pid = {row["id"]: index + 1 for index, row in enumerate(nodes)}
    name_to_pid = {row["property1"]: node_to_pid[row["id"]] for row in nodes}
    role_by_pid = {node_to_pid[row["id"]]: row["type"] for row in nodes}
    players = [{"id": pid, "role": role_by_pid[pid]} for pid in sorted(role_by_pid)]
    if Counter(role_by_pid.values())["mafioso"] not in (1, 2):
        raise ValueError(f"{path}: unexpected Mafia role configuration")

    rows.sort(key=lambda row: (row.get("creation_time", ""),
                               int(row.get("id") or 0)))
    phases, phase, day_round, seq = [], None, 0, 0
    counts = Counter()
    for row in rows:
        # Dallinger's transmission-level ``failed`` flag is not a missing or
        # malformed-record marker in this release: many retained utterances
        # have failed=t.  Preserve the collected content and audit the flag.
        if _truthy_failure(row.get("failed")):
            counts["rows_flagged_failed_but_retained"] += 1
        kind, raw_text = row.get("type"), str(row.get("contents") or "").strip()
        if kind == "info":
            match = re.search(r"Phase Change to (Daytime|Nighttime)(?:\s*:\s*Victim\s*-\s*(.*))?",
                              raw_text, re.I)
            if not match:
                counts["excluded_unrecognized_info"] += 1
                continue
            next_phase = match.group(1).lower()
            victim_name = (match.group(2) or "").strip()
            victim = name_to_pid.get(victim_name)
            if victim_name and victim is None:
                raise ValueError(f"{path}: unknown public victim {victim_name!r}")
            if next_phase == "daytime":
                day_round += 1
            events = []
            public_text = _replace_names(raw_text, name_to_pid)
            if victim is not None and next_phase == "daytime":
                events.append(_public_event("system_event", public_text,
                                            target=victim, result="mafia_kill"))
                counts["public_night_kills"] += 1
            elif victim is not None and next_phase == "nighttime":
                events.append(_public_event("system_event", public_text,
                                            target=victim, result="elimination"))
                role = role_by_pid[victim]
                events.append(_public_event("role_reveal", public_text,
                                            target=victim,
                                            result=f"confirmed_role:{role}"))
                counts["public_day_eliminations"] += 1
                counts["public_role_reveals"] += 1
            else:
                events.append(_public_event("system_event", public_text,
                                            result=f"phase_{next_phase}"))
            phases.append({"seq": seq, "round": day_round,
                           "phase": "MAFIA_PUBLIC_EVENT",
                           "message": public_text, "public_events": events})
            seq += 1
            phase = next_phase
            counts["public_phase_events"] += 1
            continue

        if kind not in {"text", "vote"}:
            counts["excluded_other_rows"] += 1
            continue
        if phase != "daytime":
            counts[f"excluded_private_night_{kind}"] += 1
            continue
        origin = node_to_pid.get(row.get("origin_id"))
        if origin is None:
            raise ValueError(f"{path}: unknown Mafia origin_id")
        public_text = _replace_names(raw_text, name_to_pid)
        if kind == "text":
            prefix = f"P{origin}:"
            content = public_text[len(prefix):].lstrip() if public_text.startswith(prefix) else public_text
            phases.append({"seq": seq, "round": day_round,
                           "phase": "MAFIA_DAY_DISCUSSION",
                           "speeches": [{"player_id": origin,
                                         "speech": content, "turn": seq}]})
            counts["public_speeches"] += 1
        else:
            target_name = raw_text.split(":", 1)[-1].strip()
            target = name_to_pid.get(target_name)
            if target is None:
                counts["excluded_unresolved_day_votes"] += 1
                continue
            phases.append({"seq": seq, "round": day_round,
                           "phase": "MAFIA_DAY_VOTING",
                           "votes": [{"voter_id": origin, "target": target}]})
            counts["public_votes"] += 1
        seq += 1

    winner = str((networks[0].get("property2") if networks else "") or "").strip().lower()
    if winner in {"mafia", "bystanders"}:
        phases.append({"seq": seq, "round": day_round, "phase": "GAME_OVER",
                       "message": f"Winner: {winner}",
                       "public_events": [_public_event(
                           "system_event", f"Winner: {winner}",
                           result=f"{winner}_win")]})
        counts["public_game_results"] += 1
    else:
        counts["missing_game_results"] += 1

    record_id = os.path.basename(path).removesuffix("-data")
    input_hashes = {name: _sha256(os.path.join(path, name))
                    for name in ("node.csv", "info.csv", "network.csv")}
    game = {
        "game_id": f"game_mafia_{record_id}", "game_type": "mafia_ucb",
        "config": {"players": players}, "phases": phases,
        "source": {"dataset": "Mafia-UCB", "record_id": record_id,
                   "raw_sha256": input_hashes},
        "preprocessing": {
            "public_input_fields": ["daytime text", "daytime vote", "info"],
            "private_label_field": "node.type",
            "excluded_inference_fields": ["nighttime text", "nighttime vote",
                                           "participant_id"],
            "label_use_exception": (
                "node.type is exposed only in role_reveal after a public daytime "
                "elimination, as specified by the dataset rules"),
            "public_quota_policy": (
                "allow either 1 or 2 mafioso; never expose the exact count "
                "derived from node.type before inference"),
        },
    }
    return game, dict(counts)


def deterministic_folds(game_ids, n_folds=5):
    """Balanced game-level folds stable across platforms and input ordering."""
    ordered = sorted(set(game_ids), key=lambda value: hashlib.sha256(
        value.encode("utf-8")).hexdigest())
    return {game_id: index % n_folds for index, game_id in enumerate(ordered)}
