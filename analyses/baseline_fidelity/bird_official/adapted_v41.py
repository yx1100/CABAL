"""Re-run our adapted BIRD (baselines/bird.py, unchanged) under v4.1.

Online mode fills cache/adapted; `--offline` replays cached responses.
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_werewolf import CABAL, game_ids  # noqa: E402

sys.path.insert(0, CABAL)
from public_record import game_data as G  # noqa: E402
from support.api_client import configure_runtime, runtime_diagnostics  # noqa: E402
import baselines.bird as B  # noqa: E402


def run(gid):
    game = G.load_game(os.path.join(CABAL, "data/confirmation_records", gid + ".json"))
    r = B.infer_bird(G.public_game_view(game), G.extract_public_evidence(game), "local")
    return {"game_id": gid, "prediction": {str(k): v for k, v in r["predictions"].items()},
            "beliefs": {str(k): v for k, v in r["beliefs"].items()}, "diagnostics": r["diagnostics"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=300)
    ap.add_argument("--end", type=int, default=10 ** 9)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "out/adapted_v41_rows.json"))
    a = ap.parse_args()
    configure_runtime(cache_dir=os.path.join(HERE, "cache/adapted"), offline=a.offline,
                      provider="deepseek", api_url=os.environ.get("CABAL_API_URL", "https://api.deepseek.com/chat/completions"),
                      model=os.environ.get("CABAL_MODEL", "deepseek-v4-flash"))
    ids = game_ids(a.subset)[:a.end]
    t0 = time.time()
    run(ids[0])  # builds the process-level scenario model once, before threading
    with ThreadPoolExecutor(1 if a.offline else 6) as pool:
        rows = list(pool.map(run, ids))
    json.dump(rows, open(a.out, "w"))
    d = runtime_diagnostics()
    print(f"games={len(rows)} api_calls={d['api_calls']} cache_hits={d['cache_hits']} t={time.time() - t0:.0f}s")
