"""Convert FanLang-9 human games into CABAL's public-timeline format."""

from collections import Counter
import json
import os
import re


ROLE_MAP = {
    "Werewolf": "werewolf",
    "Seer": "seer",
    "Witch": "witch",
    "Hunter": "hunter",
    "Villager": "villager",
}
EXPECTED_ROLE_COUNTS = {
    "werewolf": 3, "seer": 1, "witch": 1,
    "hunter": 1, "villager": 3,
}
RESULT_TARGETS_72 = {
    ("202308", "Werewolves Win"): 21,
    ("202308", "The good side wins"): 16,
    ("202309", "Werewolves Win"): 9,
    ("202309", "The good side wins"): 8,
    ("202310", "Werewolves Win"): 9,
    ("202310", "The good side wins"): 7,
    ("202311", "Werewolves Win"): 1,
    ("202311", "The good side wins"): 1,
}

_AUDIO_KEY = re.compile(
    r"^Day (\d+) Daytime - \[(\d+)\] "
    r"(is speaking|gives the last words)(?: \(round (\d+)\))?$")
_DAY_KEY = re.compile(r"^Day (\d+) (Night|Daytime)$")


def load_source(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def source_profile(path):
    data = load_source(path)
    filename = os.path.basename(path)
    roles = _roles(data)
    player_ids = tuple(data["game_state"].get("player_id") or ())
    return {
        "path": path,
        "filename": filename,
        "month": filename[:6],
        "room_id": filename.removesuffix(".json").split("_", 1)[1],
        "result": data["game_state"].get("Game Result"),
        "speech_count": len(data.get("audio", {})),
        "text_chars": sum(len(row.get("text", ""))
                          for row in data.get("audio", {}).values()),
        "player_ids": player_ids,
        "valid": (
            Counter(roles.values()) == Counter(EXPECTED_ROLE_COUNTS)
            and len(data.get("audio", {})) >= 1
            and all(isinstance(row.get("text"), str)
                    and len(row["text"].strip()) >= 10
                    and float(row.get("rms", 0)) > 0
                    for row in data.get("audio", {}).values())
        ),
    }


def select_profiles(paths, targets=RESULT_TARGETS_72):
    """Deterministically select short, stratified, room-diverse games."""
    candidates = [source_profile(path) for path in paths]
    candidates = [row for row in candidates if row["valid"]]
    selected, used_rooms, used_players = [], set(), set()
    # Rarest strata first avoids allowing the large August stratum to consume
    # rooms needed by October/November.
    ordered_targets = sorted(
        targets.items(),
        key=lambda item: sum((row["month"], row["result"]) == item[0]
                             for row in candidates))
    for stratum, required in ordered_targets:
        for _ in range(required):
            eligible = [row for row in candidates
                        if (row["month"], row["result"]) == stratum
                        and row["room_id"] not in used_rooms
                        and row not in selected]
            if not eligible:
                raise ValueError(f"cannot satisfy dataset2 stratum {stratum}")
            # Known player IDs are kept disjoint whenever possible; unknown
            # IDs neither prove nor disprove overlap and are recorded later.
            chosen = min(eligible, key=lambda row: (
                bool(set(row["player_ids"]) & used_players),
                len(set(row["player_ids"]) & used_players),
                row["speech_count"], row["text_chars"], row["filename"]))
            selected.append(chosen)
            used_rooms.add(chosen["room_id"])
            used_players.update(chosen["player_ids"])
    return sorted(selected, key=lambda row: row["filename"])


def convert_game(source, game_id):
    """Return one standard game while keeping private labels out of phases."""
    roles = _roles(source)
    speeches = _speech_rows(source)
    state = source["game_state"]
    days = {row["day"] for row in speeches}
    for key in state:
        match = _DAY_KEY.match(key)
        if match:
            days.add(int(match.group(1)))

    phases, sequence = [], 0

    def add(phase, round_number, **fields):
        nonlocal sequence
        phases.append({"seq": sequence, "phase": phase,
                       "round": round_number, **fields})
        sequence += 1

    for day in sorted(days):
        night = state.get(f"Day {day} Night", {})
        deaths = _valid_players(night.get("Death Message"), roles)
        if deaths:
            add("DAY_ANNOUNCE", day,
                message="、".join(f"P{pid}死亡" for pid in deaths),
                events=[{"type": "death", "player_id": pid,
                         "cause": "public_death"} for pid in deaths])

        main = [row for row in speeches
                if row["day"] == day and not row["last_words"]
                and row["subround"] == 1]
        if main:
            add("DAY_DISCUSSION", day, speeches=[_standard_speech(row, turn)
                                                 for turn, row in enumerate(main)])

        daytime = state.get(f"Day {day} Daytime", {})
        first_votes = _votes(daytime.get("Voting Pattern"), roles)
        second_votes = _votes(daytime.get("Voting Pattern (Round 2)"), roles)
        eliminated = _valid_player(daytime.get("Voting Result"), roles)
        if first_votes:
            add("VOTING", day, votes=first_votes,
                result={"eliminated": eliminated} if not second_votes
                and eliminated is not None else {})

        runoff = [row for row in speeches
                  if row["day"] == day and not row["last_words"]
                  and row["subround"] > 1]
        if runoff:
            add("PK_DISCUSSION", day,
                speeches=[_standard_speech(row, turn)
                          for turn, row in enumerate(runoff)])
        if second_votes:
            add("PK_VOTING", day, votes=second_votes,
                result={"eliminated": eliminated}
                if eliminated is not None else {})

        events = []
        suicide = _valid_player(daytime.get("suicide"), roles)
        if eliminated is not None:
            events.append({"type": "elimination", "player_id": eliminated})
        if suicide is not None:
            events.append({"type": "werewolf_suicide", "player_id": suicide})
        shot_target = _valid_player(daytime.get("Activate ability"), roles)
        if shot_target is not None:
            # The source records the shot target, but not the shooter.  Do not
            # reconstruct the public actor from the private role labels.
            events.append({"type": "hunter_shoot", "target": shot_target})
        for row in (row for row in speeches
                    if row["day"] == day and row["last_words"]):
            events.append({"type": "last_words", "player_id": row["player_id"],
                           "speech": row["text"]})
        if events:
            add("DAY_RESULT", day, events=events)

    final = state.get("final", {})
    return {
        "game_id": game_id,
        "config": {"players": [{"id": pid, "role": roles[pid]}
                                for pid in sorted(roles)]},
        "phases": phases,
        "result": {
            "surviving_players": [pid for pid in sorted(roles)
                                  if final.get(str(pid)) == "in_game"],
            "roles_revealed": {str(pid): roles[pid] for pid in sorted(roles)},
        },
        "source": {"dataset": "dataset2", "origin": source.get("origin")},
    }


def validate_converted(source, game):
    roles = _roles(source)
    if {row["id"]: row["role"] for row in game["config"]["players"]} != roles:
        raise ValueError("converted role labels differ from source")
    if [phase["seq"] for phase in game["phases"]] != list(range(len(game["phases"]))):
        raise ValueError("phase sequence is not contiguous")
    converted = []
    for phase in game["phases"]:
        if set(phase) & {"roles", "Seer", "Werewolf", "Witch"}:
            raise ValueError("private field leaked into public phases")
        for speech in phase.get("speeches", []):
            converted.append((phase["round"], speech["player_id"],
                              False, speech["speech"]))
        for event in phase.get("events", []):
            if (event.get("type") == "hunter_shoot"
                    and event.get("player_id") is not None):
                raise ValueError("dataset2 hunter actor must not be label-derived")
            if event.get("type") == "last_words":
                converted.append((phase["round"], event["player_id"],
                                  True, event["speech"]))
        for vote in phase.get("votes", []):
            if vote["voter_id"] not in roles or vote["target"] not in roles:
                raise ValueError("vote references a non-player")
    expected = [(row["day"], row["player_id"], row["last_words"], row["text"])
                for row in _speech_rows(source)]
    if Counter(converted) != Counter(expected):
        raise ValueError("converted speeches are not lossless")
    return True


def _roles(source):
    try:
        roles = {int(pid): ROLE_MAP[role]
                 for pid, role in source["game_state"]["roles"].items()}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid dataset2 roles") from exc
    if set(roles) != set(range(1, 10)):
        raise ValueError("dataset2 game must contain players 1..9")
    return roles


def _speech_rows(source):
    rows = []
    for order, (key, value) in enumerate(source.get("audio", {}).items()):
        match = _AUDIO_KEY.match(key)
        if not match:
            raise ValueError(f"unrecognized dataset2 audio key: {key}")
        text = value.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"empty dataset2 speech: {key}")
        rows.append({
            "day": int(match.group(1)), "player_id": int(match.group(2)),
            "last_words": match.group(3) == "gives the last words",
            "subround": int(match.group(4) or 1), "text": text.strip(),
            "order": order,
        })
    return rows


def _standard_speech(row, turn):
    return {"player_id": row["player_id"], "speech": row["text"],
            "turn": turn, "free_round": row["subround"]}


def _valid_player(value, roles):
    return value if isinstance(value, int) and value in roles else None


def _valid_players(values, roles):
    return [value for value in (values or []) if _valid_player(value, roles)]


def _votes(values, roles):
    return [{"voter_id": int(voter), "target": target}
            for voter, target in (values or {}).items()
            if str(voter).isdigit() and int(voter) in roles
            and _valid_player(target, roles) is not None]
