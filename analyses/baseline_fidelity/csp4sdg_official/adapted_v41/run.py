"""(c) Version parity: the paper's adapted CSP4SDG (baselines/csp4sdg.py,
one extraction call per game), unchanged, under deepseek-v4.1-flash.

  extract : python run.py extract <n_threads>      fills ./cache via configured API endpoint
  solve   : python run.py solve <out.json> <nproc> offline replay + scoring inputs
Env CABAL_ROOT = repository root (auto-detected by default).
"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
LEGACY = os.environ.get("CABAL_ROOT", os.path.normpath(os.path.join(HERE, "../../../..")))
sys.path.insert(0, LEGACY)
from public_record import game_data as common  # noqa: E402
from support.api_client import configure_runtime, runtime_diagnostics  # noqa: E402
import importlib.util  # noqa: E402

GIDS = sorted(f[:-5] for f in os.listdir(os.path.join(HERE, "..", "werewolf", "games", "ALL")))
ROLES = ("werewolf", "seer", "witch", "hunter", "villager")


def load_csp():
    # import baselines/csp4sdg.py without baselines/__init__ (which pulls torch via bird.py)
    import types
    pkg = types.ModuleType("baselines"); pkg.__path__ = [os.path.join(LEGACY, "baselines")]
    sys.modules["baselines"] = pkg
    spec = importlib.util.spec_from_file_location("baselines.csp4sdg", os.path.join(LEGACY, "baselines", "csp4sdg.py"))
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    return mod


def inputs(gid):
    game = common.load_game(os.path.join(LEGACY, "data/confirmation_input", f"{gid}.json"))
    return game, common.extract_public_evidence(game), common.public_game_view(game)


def runtime(offline):
    configure_runtime(provider="deepseek", api_url=os.environ.get("CABAL_API_URL", "https://api.deepseek.com/chat/completions"),
                      model=os.environ.get("CABAL_MODEL", "deepseek-v4-flash"), cache_dir=os.path.join(HERE, "cache"),
                      offline=offline)


def solve_one(gid):
    runtime(True)
    C = CSP
    game, sp, pv = inputs(gid)
    r = C.infer_csp4sdg(pv, sp, "offline")
    truth = common.true_hypothesis(game)
    return {"game_id": gid, "pred": {str(k): v for k, v in r["predictions"].items()},
            "probs": [[r["beliefs"][p][x] for x in ROLES] for p in sorted(truth)],
            "truth": {str(k): v for k, v in truth.items()}, "diag": r["diagnostics"]}


CSP = load_csp()

if __name__ == "__main__":
    if sys.argv[1] == "extract":
        runtime(False)
        def one(gid):
            game, sp, pv = inputs(gid)
            CSP.extract_constraints(pv, sp, os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY") or "offline")
        with ThreadPoolExecutor(int(sys.argv[2])) as pool:
            list(pool.map(one, GIDS[: int(sys.argv[3])] if len(sys.argv) > 3 else GIDS))
        print("RUNTIME", json.dumps({k: v for k, v in runtime_diagnostics().items() if k in ("api_calls", "cache_hits")}))
    else:
        from multiprocessing import Pool
        with Pool(int(sys.argv[3])) as pool:
            rows = pool.map(solve_one, GIDS)
        json.dump(rows, open(sys.argv[2], "w"))
        print(len(rows), "games")
