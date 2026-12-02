"""Avalon-NLU: official per-quest LLM constraint extraction (batch_avalon_llm logic).

The official avalon_llm.process_game writes its output next to the raw file,
so raw games are first copied into this workspace (into a local workspace copy).
"""

import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import llm_shim  # noqa: E402

OFFICIAL = Path(os.environ.get("CSP_OFFICIAL", HERE.parents[3] / "official_baselines/CSP4SDG")) / "Avalon_NLU"
sys.path.insert(0, str(OFFICIAL))
import avalon_llm  # noqa: E402

RAW = HERE.parents[3] / "data/raw/external/avalon_nlu/dataset"


def main():
    raw_dir = HERE / "raw" / "ALL"
    out_dir = HERE / "constraints" / "ALL"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for fp in sorted(RAW.glob("*.json")):
        shutil.copy(fp, raw_dir / fp.name)
        files.append(raw_dir / fp.name)
    failures = {}

    def one(fp):
        try:
            produced = avalon_llm.process_game(fp.as_posix(), use_ig=True)
            produced.rename(out_dir / produced.name)
        except Exception as exc:  # official code has no retry/repair: record and continue
            failures[fp.stem] = f"{type(exc).__name__}: {str(exc)[:200]}"

    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        list(pool.map(one, files))
    print("FAILURES", json.dumps(failures, indent=1))
    print("STATS", json.dumps(llm_shim.STATS))


if __name__ == "__main__":
    main()
