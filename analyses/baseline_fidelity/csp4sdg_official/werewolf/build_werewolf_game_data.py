"""Werewolf (confirmation corpus) -> official CSP4SDG game JSON.

Mirrors Mafia/build_mafia_game_data.py: one "round" = one game-day (night
result, day chat, votes, exile/last words).  Only public phase content is
rendered; roles in "players" are labels used by the scorer, as in the
official Mafia/Avalon files (the werewolf schema itself is fixed 3/1/1/1/3).

Usage: python build_werewolf_game_data.py <out_dir> [game_id ...]
"""

import json
import sys
from pathlib import Path

LEGACY = Path(__file__).resolve().parents[4] / "data/confirmation_records"
MANIFEST = Path(__file__).resolve().parents[4] / "experiments/confirmation_1100.json"


def rounds_of(game):
    rounds = {}
    exiled = set()

    def add(rnd, speaker, text):
        rounds.setdefault(rnd, []).append({"speaker": speaker, "text": text})

    for ph in sorted(game["phases"], key=lambda p: p.get("seq", 0)):
        rnd, name = ph.get("round", 0), ph["phase"]
        if name == "DAY_ANNOUNCE":
            deaths = [e["player_id"] for e in ph.get("events", []) if e.get("type") == "death"]
            for pid in deaths:
                add(rnd, "system", f"Night death: P{pid}")
            if not deaths and ph.get("message"):
                add(rnd, "system", ph["message"])
        elif name in ("DAY_DISCUSSION", "PK_DISCUSSION"):
            if name == "PK_DISCUSSION":
                add(rnd, "system", "PK (tie-break) speeches")
            for s in sorted(ph.get("speeches", []), key=lambda s: s.get("turn", 0)):
                if s.get("speech"):
                    add(rnd, f"P{s['player_id']}", s["speech"].replace("\n", " "))
        elif name in ("VOTING", "PK_VOTING"):
            for v in ph.get("votes", []):
                if v.get("target") is not None:
                    add(rnd, "system", f"Vote: P{v['voter_id']} -> P{v['target']}")
            out = (ph.get("result") or {}).get("eliminated")
            if out is not None:
                exiled.add((rnd, out))
                add(rnd, "system", f"Exiled: P{out}")
        elif name == "DAY_RESULT":
            for e in ph.get("events", []):
                t = e.get("type")
                if t == "elimination" and (rnd, e["player_id"]) not in exiled:
                    exiled.add((rnd, e["player_id"]))
                    add(rnd, "system", f"Exiled: P{e['player_id']}")
                elif t == "last_words" and e.get("speech"):
                    add(rnd, f"P{e['player_id']}", "(last words) " + e["speech"].replace("\n", " "))
                elif t == "werewolf_suicide":
                    add(rnd, "system", f"P{e['player_id']} self-exploded (自爆): publicly confirmed werewolf")
                elif t == "hunter_shoot":
                    shooter = (f"shooter: P{e['player_id']}" if e.get("player_id") is not None
                               else "shooter not recorded")
                    add(rnd, "system", f"Hunter shot: P{e['target']} ({shooter})")
    return [{"round": r, "transcript": rounds[r]} for r in sorted(rounds)]


def verified_evidence(game):
    """Hard facts from verifiable public mechanics, per round (audit reference)."""
    out = []
    for ph in game["phases"]:
        for e in ph.get("events", []):
            if e.get("type") == "werewolf_suicide":
                out.append({"round": ph["round"], "type": "role_is",
                            "args": {"player": f"P{e['player_id']}", "role": "werewolf"}})
            elif e.get("type") == "hunter_shoot" and e.get("player_id") is not None:
                out.append({"round": ph["round"], "type": "role_is",
                            "args": {"player": f"P{e['player_id']}", "role": "hunter"}})
    return out


def convert(gid, out_dir: Path):
    game = json.loads((LEGACY / f"{gid}.json").read_text(encoding="utf-8"))
    players = [{"name": f"P{p['id']}", "role": p["role"]}
               for p in sorted(game["config"]["players"], key=lambda p: p["id"])]
    data = {"game_id": gid, "players": players, "rounds": rounds_of(game),
            "verified_evidence": verified_evidence(game)}
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / f"{gid}.json"
    fp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return fp


def all_ids():
    return [g["game_id"] for g in json.loads(MANIFEST.read_text())["variants"]["full"]["per_game"]]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    ids = sys.argv[2:] or all_ids()
    for gid in ids:
        convert(gid, out)
    print(len(ids), "games ->", out)
