"""Run the OFFICIAL run_game() of Mafia/mafia_batch_csp_exp.py or
Avalon_NLU/avalon_batch_csp_exp.py over every constraints file (all days, all
views, five settings), in parallel.  The batch __main__ only loops over
{Truth,Lie}/ sub-folders; we have no Truth/Lie labels, so every game is run
with cond="ALL".

count_unknown (Mafia only, extra analysis): the official schema takes the
TRUE mafioso count from the labels.  This option replaces world enumeration by
the union of 1- and 2-mafioso worlds (the public quota CABAL uses), uniform
over worlds, without touching the official files (module attribute patch).

Usage: python solve_official.py <mafia|avalon> <constraints_dir> <out.jsonl> [count_unknown] [nproc]
"""

import itertools
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

GAME = sys.argv[1]
OFFICIAL = Path(os.environ.get("CSP_OFFICIAL", Path(__file__).resolve().parents[3] / "official_baselines/CSP4SDG"))
sys.path.insert(0, str(OFFICIAL / ("Mafia" if GAME == "mafia" else "Avalon_NLU")))
import sdg_framework  # noqa: E402

if GAME == "mafia":
    import mafia_batch_csp_exp as M  # noqa: E402
else:
    import avalon_batch_csp_exp as M  # noqa: E402


def union_enumerate(players, schema):
    for k in (1, 2):
        for wolves in itertools.combinations(players, k):
            yield {p: ("mafioso" if p in wolves else "bystander") for p in players}


def run(fp):
    return M.run_game(fp, "ALL")


if __name__ == "__main__":
    cons_dir, out_fp = Path(sys.argv[2]), sys.argv[3]
    if len(sys.argv) > 4 and sys.argv[4] == "count_unknown":
        assert GAME == "mafia"
        sdg_framework.enumerate_assignments = union_enumerate
    nproc = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    files = sorted(cons_dir.glob("*_constraints.json"))
    with Pool(nproc) as pool, open(out_fp, "w", encoding="utf-8") as out:
        for rec in pool.imap(run, files):
            out.write(json.dumps(rec) + "\n")
    print(len(files), "games ->", out_fp)
