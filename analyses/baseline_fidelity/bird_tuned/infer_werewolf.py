"""BIRD (official) inference on Werewolf games.

Stage `llm` (online, fills cache): official condition->factor entailment
(3 samples, temp 0.7, 2/3 majority) and official self-reflection (temp 0.15)
for every (game, role scenario); the 9 target players of a game and the factor
lists of one role scenario are batched into one call (cost; see README).
Stage `eval`: official CPT deduction (evaluation_probability_
calculation.calculate_prob_for_sent over the trained Probnetwork), per-player
normalisation over the 5 one-vs-rest scenarios, quota decoding, metrics.
"""
import argparse, json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "official_code"))
CABAL = os.environ.get("CABAL_ROOT", os.path.normpath(os.path.join(HERE, "../../..")))
MODEL_TAG = os.environ.get("BIRD_MODEL_TAG", "deepseek-v4.1-flash")
ROLES = ("werewolf", "seer", "witch", "hunter", "villager")
N_SAMPLES = 3            # official num_direct_prompt
MAP_TEMP, REFLECT_TEMP = 0.7, 0.15


SPLIT = os.environ.get("BIRD_SPLIT", "conf")  # "dev" = development_600 (used only to choose the scenario text)
MANIFEST = {"conf": "experiments/confirmation_1100.json", "dev": "experiments/development_600.json"}[SPLIT]
INPUT_DIR = {"conf": "data/confirmation_records", "dev": "data/werewolf_records"}[SPLIT]


def game_ids(n_subset, seed=2030):
    manifest = json.load(open(os.path.join(CABAL, MANIFEST)))
    ids = sorted(g["game_id"] for g in manifest["games"])
    return random.Random(seed).sample(ids, n_subset) if n_subset < len(ids) else ids


def load_public(gid):
    sys.path.insert(0, CABAL)
    from public_record import game_data as G
    from baselines.base import build_game_context, public_confirmed_roles
    game = G.load_game(os.path.join(CABAL, INPUT_DIR, gid + ".json"))
    view = G.public_game_view(game)
    return game, view, build_game_context(view, G.extract_public_evidence(game)), public_confirmed_roles(view)


ARTIFACTS = os.environ.get("BIRD_ARTIFACTS", HERE)  # bird_official dir = original scenario text


def scenario_models():
    out = os.path.join(ARTIFACTS, "out")
    factors = json.load(open(os.path.join(out, f"werewolf_roles_{MODEL_TAG}_0_w_factors.json")))
    train = {}
    for name in sorted(os.listdir(out)):
        if name.endswith("_w_factors_train.json"):
            for row in json.load(open(os.path.join(out, name))):
                train[row["scenario"] + row["statement"]] = row
    roles = json.load(open(os.path.join(ARTIFACTS, "data/werewolf_roles.json")))
    models = {}
    for item, fac in zip(roles, factors):
        assert fac["statement"] == item["statement"]
        models[item["role"]] = {"scenario": item["scenario"], "statement": item["statement"],
                                "structured_factors": fac["structured_factors"],
                                "para_prob": train.get(item["scenario"] + item["statement"], {}).get("para_prob")}
    return models


def official_prefix(method, *args):
    """Capture the official system prompt + few-shot turns of an inference method verbatim."""
    import run.scenario_inference as SI
    captured = {}
    def fake(messages, **kw):
        captured["m"] = [dict(m) for m in messages]
        return '{"answer": "None"}' if method == "map" else 'List: {"k": []}'
    orig, SI.ask_gpt = SI.ask_gpt, fake
    try:
        pipe = SI.Pipeline(argparse.Namespace(dataset_name="werewolf_roles", model_name=MODEL_TAG))
        if method == "map":
            pipe.run_combined_addition_sentence_judgement({"f": ["a", "b"]}, "s", "Scenario.")
        else:
            pipe.reflect_mapping(json.dumps({"k": ["a"]}), "Scenario.")
    finally:
        SI.ask_gpt = orig
    return captured["m"][:-1]


def lower_scenario(s):
    s = s.lower() if s and not s[0].islower() else s
    return s[:-1] if s.endswith(".") else s


def parse_json(text):
    text = text or ""
    if "List:" in text:
        text = text.split("List:")[-1]
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        value = json.loads(text[a:b + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def map_role(gid, role, model, record, players, prefixes):
    from utils.utils import chat
    factors = model["structured_factors"]
    votes = {p: [] for p in players}
    raw = []
    for s in range(N_SAMPLES):
        rng = random.Random(f"{gid}:{role}:{s}")
        lists = {k: rng.sample(v, len(v)) for k, v in factors.items()}  # official shuffles values per call
        prompt = ("Here is a scenario: " + lower_scenario(model["scenario"]) +
                  "\nPublic game record:\n" + record +
                  "\nTarget players: " + ", ".join(f"P{p}" for p in players) +
                  ". For target player Pk the sentence is: \"The target player is Pk; the public game record above is everything known about Pk.\""
                  "\nLists:\n" + "\n".join(json.dumps({k: v}) for k, v in lists.items()) +
                  "\nApply the rules separately to every (target player, list) pair: answer one value copied exactly from that list, or \"None\". "
                  "Return one JSON object only, with a brief explanation per player, in the form "
                  "{\"P1\": {\"explanation\": \"...\", \"answers\": {\"<list name>\": \"<value or None>\", ...}}, ...}.")
        messages = prefixes["map"] + [{"role": "user", "content": prompt}]
        parsed = None
        for attempt in range(5):  # official: up to 5 attempts until parseable
            text = chat(messages, MAP_TEMP, 4096, tag=f"{gid}:{role}:map{s}:a{attempt}")
            parsed = parse_json(text)
            if parsed is not None:
                break
        raw.append(text)
        parsed = parsed or {}
        for p in players:
            row = parsed.get(f"P{p}") or {}
            answers = row.get("answers", row) if isinstance(row, dict) else {}
            for k, values in factors.items():
                ans = answers.get(k) if isinstance(answers, dict) else None
                if isinstance(ans, str) and ans in values:
                    votes[p].append(ans)
    mapped = {p: sorted(v for v in set(votes[p]) if votes[p].count(v) / N_SAMPLES >= 2 / 3) for p in players}
    # official self-reflection (temp 0.15) on every non-empty mapping
    todo = {f"The target player is P{p}": mapped[p] for p in players if mapped[p]}
    reflected = {p: [] for p in players}
    if todo:
        prompt = ("Scenario: " + model["scenario"] + "\nPublic game record:\n" + record +
                  "\nList: " + json.dumps(todo) +
                  "\nApply the rules separately to every key of the list. Output the explanation and then one JSON "
                  "whose keys are exactly the keys above.")
        messages = prefixes["reflect"] + [{"role": "user", "content": prompt}]
        result = None
        for attempt in range(6):  # official: 1 attempt, then up to 5 with a double-quote reminder
            text = chat(messages, REFLECT_TEMP, 4096, tag=f"{gid}:{role}:reflect:a{attempt}")
            result = parse_json(text)
            if result is not None:
                break
        raw.append(text)
        for p in players:
            kept = (result or {}).get(f"The target player is P{p}", [])
            # deviation: drop values not copied verbatim (official would turn the whole condition Unknown)
            reflected[p] = [v for v in kept if v in mapped[p]] if isinstance(kept, list) else []
    return {"votes": votes, "majority": mapped, "reflected": reflected, "raw": raw}


def stage_llm(args):
    prefixes = {"map": official_prefix("map"), "reflect": official_prefix("reflect")}
    models = scenario_models()
    os.makedirs(args.map_dir, exist_ok=True)
    ids = game_ids(args.subset)[args.start:args.end]
    tasks = []
    for gid in ids:
        path = os.path.join(args.map_dir, gid + ".json")
        if os.path.exists(path):
            continue
        _, view, record, _ = load_public(gid)
        tasks.append((gid, view["player_ids"], record, path))
    t0 = time.time()
    def run_game(task):
        gid, players, record, path = task
        out = {role: map_role(gid, role, models[role], record, players, prefixes) for role in ROLES}
        json.dump(out, open(path, "w"), ensure_ascii=False)
        return gid
    from utils.utils import STATS
    with ThreadPoolExecutor(args.workers) as pool:
        for i, fut in enumerate(as_completed([pool.submit(run_game, t) for t in tasks])):
            fut.result()
            print(f"{i + 1}/{len(tasks)} games t={time.time() - t0:.0f}s {STATS}", flush=True)


def stage_eval(args):
    sys.path.insert(0, CABAL)
    import torch
    from evaluation.evaluation_probability_calculation import Probnetwork, get_all_prob, calculate_prob_for_sent
    from legal_world_decoding.decoding_metrics import decode_constrained, evaluate_terminal, evaluate_probabilities
    models = scenario_models()
    tables = {}
    for role, m in models.items():  # official deduction table: CPT output for every complete assignment
        flat, _, test_x, _ = get_all_prob(m["structured_factors"])
        net = Probnetwork(input_prob=m["para_prob"]); net.eval()
        with torch.no_grad():
            out = net(torch.FloatTensor(test_x)).view(-1).tolist()
        tables[role] = [[flat[i] for i, x in enumerate(row) if x == 1] + [p] for row, p in zip(test_x, out)]
    counts = {"werewolf": 3, "seer": 1, "witch": 1, "hunter": 1, "villager": 3}
    rows = []
    for gid in game_ids(args.subset)[args.start:args.end]:
        game, view, _, fixed = load_public(gid)
        players = view["player_ids"]
        truth = {p["id"]: p["role"] for p in game["config"]["players"]}
        mapping = json.load(open(os.path.join(args.map_dir, gid + ".json")))
        raw = {p: {} for p in players}
        unknown = 0
        for role in ROLES:
            for p in players:
                implied = mapping[role]["reflected"][str(p)]
                if implied:
                    _, (p1, _) = calculate_prob_for_sent(implied, tables[role])
                else:
                    p1 = 0.5; unknown += 1          # official: no implied value -> Unknown [0.5, 0.5]
                raw[p][role] = p1
        result = {"game_id": gid, "unknown_cells": unknown, "raw": {str(p): raw[p] for p in players}}
        for norm in ("plain", "prior"):
            probs = []
            for p in players:
                if p in fixed:
                    probs.append([float(r == fixed[p]) for r in ROLES]); continue
                w = [max(1e-12, raw[p][r]) * (counts[r] if norm == "prior" else 1) for r in ROLES]
                probs.append([x / sum(w) for x in w])
            pred = decode_constrained(probs, players, counts, fixed_roles=fixed)
            term = evaluate_terminal(pred, truth, counts)["terminal_metrics"]
            prob = evaluate_probabilities(probs, truth, players)
            result[norm] = {"prediction": {str(k): v for k, v in pred.items()}, "probs": probs,
                            "terminal_metrics": term, "nll": prob["nll"], "brier": prob["brier"],
                            "role_metrics": evaluate_terminal(pred, truth, counts)["role_metrics"]}
        rows.append(result)
    json.dump(rows, open(args.eval_out, "w"))
    print("evaluated", len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["llm", "eval"])
    ap.add_argument("--subset", type=int, default=300)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10 ** 9)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--map_dir", default=os.path.join(HERE, "out/mappings"))
    ap.add_argument("--eval_out", default=os.path.join(HERE, "out/eval_rows.json"))
    a = ap.parse_args()
    stage_llm(a) if a.stage == "llm" else stage_eval(a)
