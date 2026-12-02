"""Mafia-UCB: official preprocessing + official LLM constraint extraction.

Variants
  as_released : official build_mafia_game_data pipeline (only fix: the network
                "source" node is not a player, see README).  Its transcripts
                include the mafia-only night chat and night kill votes.
  public      : same, but night-phase chat/vote rows are dropped so the input
                matches the public record CABAL and all paper baselines see.

Usage: python run_extract.py <variant> [game_id ...]
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import llm_shim  # noqa: E402  (patches openai before the official import)

OFFICIAL = Path(os.environ.get("CSP_OFFICIAL", HERE.parents[3] / "official_baselines/CSP4SDG")) / "Mafia"
sys.path.insert(0, str(OFFICIAL))
import build_mafia_constraints as BC  # noqa: E402
import build_mafia_game_data as BG  # noqa: E402

RAW = HERE.parents[3] / "data/raw/external/mafia_ucb/dataset/mafia_dataset"


def drop_night_rows(rows):
    out, night = [], False
    for row in rows:
        _, speaker, text = row
        if speaker == "system" and text.startswith("Phase Change to Nighttime"):
            night = True
        elif speaker == "system" and text.startswith("Phase Change to Daytime"):
            night = False
        elif night and (speaker != "system" or text.startswith("Vote:")):
            continue
        out.append(row)
    return out


def build_game(raw_dir: Path, out_dir: Path, public: bool):
    """Official BG.process_game, plus the two filters documented above."""
    node_df = BG.read_csv(raw_dir / "node.csv")
    node_df = node_df[node_df["type"].isin(["mafioso", "bystander"])]  # bug fix: source node became player "nan"
    info_df = BG.read_csv(raw_dir / "info.csv")
    players = BG.build_players(node_df)
    rows = BG.load_rows(info_df)
    if public:
        rows = drop_night_rows(rows)
    BG.add_deaths(rows, node_df)
    rounds = [{"round": idx, "transcript": BG.rows_to_transcript(chunk)}
              for idx, chunk in BG.segment(rows)]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fp = out_dir / f"{raw_dir.name.removesuffix('-data')}.json"
    out_fp.write_text(json.dumps({"players": players, "rounds": rounds}, indent=2,
                                 ensure_ascii=False), encoding="utf-8")
    return out_fp


def main():
    variant = sys.argv[1]
    assert variant in ("as_released", "public")
    wanted = set(sys.argv[2:])
    dirs = sorted(d for d in RAW.iterdir() if d.name.endswith("-data"))
    if wanted:
        dirs = [d for d in dirs if d.name.removesuffix("-data") in wanted]
    proc = HERE / f"processed_{variant}" / "ALL"
    cons = HERE / f"constraints_{variant}" / "ALL"
    files = [build_game(d, proc, variant == "public") for d in dirs]
    prompt = OFFICIAL / "prompt_head.txt"

    def one(fp):
        if llm_shim.STATS["aborted"]:
            return
        BC.process_game(fp, cons, prompt)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, files))
    print("STATS", json.dumps(llm_shim.STATS))
    if llm_shim.STATS["aborted"]:
        sys.exit("ABORTED: LLM errors; constraint files may contain empty days")


if __name__ == "__main__":
    main()
