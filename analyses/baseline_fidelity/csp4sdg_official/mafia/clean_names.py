"""Paper step (iii) "normalise player IDs ... drop ill-formed entries", which the
released Mafia code does not implement: a name that is not a player is mapped to
the unique player whose full name starts with it (e.g. "Cory" -> "Cory Smith");
otherwise the constraint is dropped.  Nothing else changes.

Usage: python clean_names.py <constraints_dir> <out_dir>
"""

import json
import sys
from pathlib import Path


def resolve(name, players):
    if name in players:
        return name
    hits = [p for p in players if p.lower().startswith(str(name).strip().lower())]
    return hits[0] if len(hits) == 1 else None


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    mapped = dropped = 0
    for fp in sorted(src.glob("*_constraints.json")):
        data = json.loads(fp.read_text(encoding="utf-8"))
        players = [p["name"] for p in data["players"]]
        for day in data["days"]:
            for key in ("evidence", "phenomenon", "assertions", "hypotheses"):
                kept = []
                for c in day.get(key, []):
                    args, ok = dict(c.get("args", {})), True
                    for k in ("player", "speaker", "target"):
                        if k in args:
                            r = resolve(args[k], players)
                            ok &= r is not None
                            mapped += r is not None and r != args[k]
                            args[k] = r
                    if ok:
                        kept.append({**c, "args": args})
                    else:
                        dropped += 1
                day[key] = kept
        (dst / fp.name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{src}: mapped {mapped}, dropped {dropped}")


if __name__ == "__main__":
    main()
