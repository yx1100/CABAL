"""Werewolf: per-day constraint extraction with the OFFICIAL Mafia extractor
(build_mafia_constraints.process_game: {PLAYERS} injection, one call per day,
regex JSON parse, 4 retries, empty constraints on failure) and the werewolf
prompt_head.txt in this folder.

Usage: python run_extract.py <n_threads> [game_id ...]   (all games in games/ALL if none)
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import llm_shim  # noqa: E402

OFFICIAL = Path(os.environ.get("CSP_OFFICIAL", HERE.parents[3] / "official_baselines/CSP4SDG")) / "Mafia"
sys.path.insert(0, str(OFFICIAL))
import build_mafia_constraints as BC  # noqa: E402


def main():
    n = int(sys.argv[1])
    games = sorted((HERE / "games" / "ALL").glob("*.json"))
    if sys.argv[2:]:
        games = [g for g in games if g.stem in set(sys.argv[2:])]
    out = HERE / "constraints" / "ALL"
    prompt = HERE / "prompt_head.txt"

    def one(fp):
        if not llm_shim.STATS["aborted"]:
            BC.process_game(fp, out, prompt)

    with ThreadPoolExecutor(n) as pool:
        list(pool.map(one, games))
    print("STATS", json.dumps(llm_shim.STATS))
    if llm_shim.STATS["aborted"]:
        sys.exit("ABORTED")


if __name__ == "__main__":
    main()
