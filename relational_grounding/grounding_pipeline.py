"""
OSM Pipeline — 编排整个 OSM 处理流程。

处理单局游戏（process_game）或批量游戏（process_games）。

流程：
  1. load_game → 2. init_graph → 3. 按 phase seq 遍历
    - 结构化阶段 → extractors → quads + update graph
    - 发言阶段 → regex 优先 + LLM 并行解析 → quads + update graph
    - GAME_OVER → finalize graph
  4. 写入一份完整 O_t.jsonl 和 G_t.json
"""

import os
import json
import sys
import hashlib
from typing import List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from .observation_models import Observation, GameGraph
from .record_extractors import (extract_structured_events, extract_speeches,
                                extract_last_words_speeches)
from .semantic_extractor import parse_speech, parse_speeches_batch
from .normalize_observations import normalize_speech_observations
from .relation_graph import init_graph, update_graph
from .semantic_extractor import (MODEL as PARSER_MODEL,
                         PARSER_PROMPT_VERSION)
from support.api_client import MAX_API_CONCURRENCY, runtime_diagnostics
from public_record.game_specs import get_game_spec

# 复用 common.py 的 load_game
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from public_record import game_data as common
_load_game = common.load_game


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def process_game(game_path: str, api_key: str = None,
                 output_dir: str = None, dry_run: bool = False,
                 speech_executor: ThreadPoolExecutor = None,
                 usage_callback=None,
                 require_llm_complete: bool = True,
                 ) -> Tuple[List[Observation], GameGraph]:
    """处理单局游戏，返回 (O_t, G_t)。

    Args:
        game_path: game_data.json 的路径
        api_key: DeepSeek API key（dry_run=True 时无需）
        output_dir: 如提供，将 O_t 和 G_t 写入此目录
        dry_run: True 时仅做结构化提取，不调 LLM

    Returns:
        (O_t, G_t) 元组
    """
    game = _load_game(game_path)
    game_spec = get_game_spec(game)

    gid = game.get("game_id", os.path.basename(os.path.dirname(game_path)))
    graph = init_graph(game)
    valid_player_ids = set(graph.players)
    O_t: List[Observation] = []

    phases = sorted(game.get("phases", []), key=lambda p: p.get("seq", 0))

    # 统计总发言数（用于进度条）
    total_speeches = 0
    if not dry_run:
        for ph in phases:
            total_speeches += len(extract_speeches(ph))
            total_speeches += len(extract_last_words_speeches(ph))

    if not dry_run:
        from support.progress import ProgressBar
        pb = ProgressBar(total_speeches, desc=f"[OSM] {gid}", width=20)
    else:
        pb = None

    # 第一遍：按相位 seq 收集 struct_obs 与发言（暂不追加，待第三遍时序组装）
    phase_records = []   # [(struct_obs, [speech_global_idx, ...]), ...] 按相位顺序
    all_speeches = []    # [(sp, phase_type, rnd), ...] 供并行解析
    seen_structured_facts = set()
    for ph in phases:
        phase_type = ph.get("phase", "")
        rnd = ph.get("round", 0)
        phase_seq = ph.get("seq", -1)

        # 结构化事件（本相位）
        struct_obs = extract_structured_events(ph)
        deduped = []
        for obs in struct_obs:
            fact_key = None
            if obs.action == "system_event" and obs.target is not None and obs.result:
                fact_key = (obs.round, obs.action, obs.target, obs.result)
            if fact_key is not None and fact_key in seen_structured_facts:
                continue
            if fact_key is not None:
                seen_structured_facts.add(fact_key)
            obs.phase_sequence = phase_seq
            obs.provenance = "structured"
            obs.raw_text = obs.raw_text or obs.content
            deduped.append(obs)
        struct_obs = deduped

        # 收集发言（暂不解析），记录其在 all_speeches 中的全局索引
        sp_indices = []
        if not dry_run:
            for sp in extract_speeches(ph):
                sp["speech_id"] = f"{gid}:S{len(all_speeches):06d}"
                sp_indices.append(len(all_speeches))
                all_speeches.append((sp, phase_type, rnd))
            # 遗言也走 LLM 解析
            for sp in extract_last_words_speeches(ph):
                sp["speech_id"] = f"{gid}:S{len(all_speeches):06d}"
                sp_indices.append(len(all_speeches))
                all_speeches.append((sp, phase_type, rnd))

        phase_records.append((struct_obs, sp_indices, phase_seq))

    # 第二遍：所有发言并行 LLM 解析（结果按全局发言索引对齐）
    parsed = [None] * len(all_speeches)
    if all_speeches and not dry_run:
        def _parse_batch(batch):
            speeches = [item[0] for item in batch]
            results = parse_speeches_batch(
                speeches, api_key, usage_callback, game_spec.game_type)
            output = []
            for item, obs_list in zip(batch, results):
                speech_sp, sp_type, sp_rnd, idx = item
                # A malformed/missing batch item alone falls back to the
                # established single-speech parser.
                obs_list = obs_list or parse_speech(
                    speech_sp, api_key, usage_callback, game_spec.game_type)
                for parsed_obs in obs_list:
                    if (parsed_obs.target is not None
                            and parsed_obs.target not in valid_player_ids):
                        parsed_obs.target = None
                obs_list = normalize_speech_observations(
                    obs_list, valid_player_ids)
                if not obs_list:
                    obs_list = [Observation(
                        agent=f"P{speech_sp['speaker']}", action="general_speech",
                        content=speech_sp["text"][:200], target=None, result=None,
                        tag="Claim", round=sp_rnd,
                        turn_in_round=speech_sp.get("turn", 0), confidence=0.3,
                        source_phase=sp_type, speech_id=speech_sp.get("speech_id"),
                        raw_text=speech_sp.get("text", ""), provenance="fallback")]
                output.append((idx, obs_list))
            return output

        owns_executor = speech_executor is None
        sp_executor = speech_executor or ThreadPoolExecutor(
            max_workers=min(MAX_API_CONCURRENCY, len(all_speeches)))
        try:
            batch_size = 2 if runtime_diagnostics()["provider"] == "ollama" else 5
            indexed = [(sp, pt, rn, i)
                       for i, (sp, pt, rn) in enumerate(all_speeches)]
            futures = {}
            for start in range(0, len(indexed), batch_size):
                batch = indexed[start:start + batch_size]
                futures[sp_executor.submit(_parse_batch, batch)] = batch
            for future in as_completed(futures):
                try:
                    results = future.result()
                except Exception:
                    results = []
                    for sp, pt, rn, idx in futures[future]:
                        results.append((idx, [Observation(
                            agent=f"P{sp['speaker']}", action="general_speech",
                            content=sp["text"][:200], target=None, result=None,
                            tag="Claim", round=rn, turn_in_round=sp.get("turn", 0),
                            confidence=0.3, source_phase=pt,
                            speech_id=sp.get("speech_id"), raw_text=sp.get("text", ""),
                            provenance="fallback")]))
                for idx, obs_list in results:
                    parsed[idx] = obs_list
                    if pb:
                        pb.update(1)
        finally:
            if owns_executor:
                sp_executor.shutdown(wait=True)

    # 第三遍：按相位 seq 顺序时序组装 O_t，组装时更新图（index 与真实时序一致）
    if (not dry_run and require_llm_complete
            and any(obs.provenance == "fallback"
                    for acts in parsed for obs in (acts or []))):
        raise RuntimeError(
            "OSM LLM parsing incomplete; refusing to save a full output")
    for struct_obs, sp_indices, phase_seq in phase_records:
        for obs in struct_obs:
            O_t.append(obs)
            obs.assign_identity(gid, len(O_t) - 1)
            update_graph(graph, obs, len(O_t) - 1)
        for idx in sp_indices:
            for obs in (parsed[idx] or []):
                obs.phase_sequence = phase_seq
                O_t.append(obs)
                obs.assign_identity(gid, len(O_t) - 1)
                update_graph(graph, obs, len(O_t) - 1)

    # ── 完整输出 ──
    if pb:
        pb.close()
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        _save_outputs(gid, O_t, graph, output_dir,
                      generation_mode="dry_run" if dry_run else "full")

    return O_t, graph


def process_games(data_root: str, api_key: str = None,
                  output_dir: str = None, limit: int = None,
                  dry_run: bool = False, verbose: bool = False,
                  include_game_ids: Optional[set] = None,
                  skip_game_ids: Optional[set] = None,
                  speech_executor: ThreadPoolExecutor = None,
                  usage_callback=None, game_workers: int = 1) -> List[dict]:
    """批量处理 data_root 下所有游戏文件。

    支持三种结构：
      - data_root/game_xxx/game_data.json（子目录）
      - data_root/date/game_xxx/game_data.json（日期子目录）
      - data_root/game_xxx.json（平铺 JSON）
    """
    from .semantic_extractor import set_verbose
    set_verbose(verbose)

    # 扫描游戏目录（支持两级：data_root/game_xxx/ 或 data_root/date/game_xxx/）
    game_dirs = []
    for entry in sorted(os.listdir(data_root)):
        entry_path = os.path.join(data_root, entry)
        if not os.path.isdir(entry_path):
            continue
        game_file = os.path.join(entry_path, "game_data.json")
        if os.path.exists(game_file):
            game_dirs.append((entry, game_file))
        else:
            # 尝试两级目录结构
            for sub in sorted(os.listdir(entry_path)):
                sub_path = os.path.join(entry_path, sub)
                if not os.path.isdir(sub_path):
                    continue
                sub_file = os.path.join(sub_path, "game_data.json")
                if os.path.exists(sub_file):
                    game_dirs.append((sub, sub_file))

    # Pass 3: 平铺 JSON 文件；与目录布局可混用，按 game_id 去重。
    known_ids = {gid for gid, _ in game_dirs}
    for entry in sorted(os.listdir(data_root)):
        if entry.endswith(".json") and entry.startswith("game_"):
            fp = os.path.join(data_root, entry)
            gid = entry.removesuffix(".json")
            if os.path.isfile(fp) and gid not in known_ids:
                game_dirs.append((gid, fp))
                known_ids.add(gid)

    if include_game_ids is not None:
        unknown = set(include_game_ids) - {gid for gid, _ in game_dirs}
        if unknown:
            raise ValueError(
                f"requested OSM games are missing from data root: "
                f"{sorted(unknown)[:10]}")
        game_dirs = [(gid, path) for gid, path in game_dirs
                     if gid in include_game_ids]
    if skip_game_ids:
        game_dirs = [(gid, path) for gid, path in game_dirs
                     if gid not in skip_game_ids]
    if limit:
        game_dirs = game_dirs[:limit]

    if verbose:
        mode = "DRY RUN (no LLM)" if dry_run else "FULL (LLM parsing)"
        print(f"OSM processing {len(game_dirs)} games — {mode}")

    def run_one(item):
        gdir, gpath = item
        game_out = os.path.join(output_dir, gdir) if output_dir else None
        try:
            O_t, G_t = process_game(gpath, api_key=api_key,
                                    output_dir=game_out, dry_run=dry_run,
                                    speech_executor=speech_executor,
                                    usage_callback=usage_callback)
            speech_ids = {o.speech_id for o in O_t if o.speech_id is not None}
            n_speech = len(speech_ids)
            n_struct = sum(1 for o in O_t if o.speech_id is None)
            summary = {
                "game_id": G_t.game_id or gdir,
                "n_observations": len(O_t),
                "n_speech_obs": n_speech,
                "n_struct_obs": n_struct,
                "n_edges": len(G_t.edges),
                "n_players": len(G_t.players),
                "actions": _action_counts(O_t),
                "tags": _tag_counts(O_t),
            }
            return summary
        except Exception as e:
            return {"game_id": gdir, "error": str(e)}

    workers = min(max(1, int(game_workers)), max(1, len(game_dirs)))
    if workers == 1:
        summaries = [run_one(item) for item in game_dirs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            summaries = list(executor.map(run_one, game_dirs))

    if verbose:
        for summary in summaries:
            if "error" in summary:
                print(f"  {summary['game_id']}: FAILED: {summary['error']}")
            else:
                print(f"  {summary['game_id']}: OK "
                      f"({summary['n_observations']} obs, {summary['n_edges']} edges)")
        print(f"\nDone. {len(summaries)} games processed.")

    return summaries


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------

def _save_outputs(game_id: str, O_t: List[Observation], graph: GameGraph,
                  output_dir: str, generation_mode: str = "full") -> None:
    """保存唯一的完整 O_t 与其确定性投影 G_t。"""
    os.makedirs(output_dir, exist_ok=True)
    graph.generation_mode = generation_mode
    runtime_model = runtime_diagnostics().get("model")
    graph.parser_model = ((runtime_model or PARSER_MODEL)
                          if generation_mode == "full" else "")
    graph.parser_prompt_version = (PARSER_PROMPT_VERSION
                                   if generation_mode == "full" else "")
    graph.complete = True

    ot_path = os.path.join(output_dir, f"{game_id}_O_t.jsonl")
    _atomic_write_jsonl(ot_path, O_t)
    graph.evidence_digest = _file_sha256(ot_path)

    gt_path = os.path.join(output_dir, f"{game_id}_G_t.json")
    _atomic_write_json(gt_path, graph.to_dict())


def replay_graph(O_t_slice: List[Observation], game: dict) -> GameGraph:
    """用 O_t 切片重放建图，返回对应时刻的 G_t。"""
    graph = init_graph(game)
    for i, obs in enumerate(O_t_slice):
        update_graph(graph, obs, i)
    return graph


def snapshot_at(O_t: List[Observation], game: dict, *,
                sequence_index: int = None,
                speech_id: str = None) -> Tuple[List[Observation], GameGraph]:
    """Return an indivisible public-evidence prefix and its replayed graph.

    Exactly one checkpoint selector is required.  A sequence checkpoint may
    not split the semantic acts produced from one original speech.
    """
    if (sequence_index is None) == (speech_id is None):
        raise ValueError("必须且只能指定 sequence_index 或 speech_id")
    if speech_id is not None:
        matches = [o.sequence_index for o in O_t if o.speech_id == speech_id]
        if not matches:
            raise ValueError(f"未知 speech_id: {speech_id}")
        sequence_index = max(matches)
    if sequence_index < 0 or sequence_index >= len(O_t):
        raise ValueError(f"sequence_index 越界: {sequence_index}")
    current = O_t[sequence_index].speech_id
    if (current is not None and sequence_index + 1 < len(O_t)
            and O_t[sequence_index + 1].speech_id == current):
        raise ValueError("切点不能拆分同一原始发言的多个语义动作")
    prefix = O_t[:sequence_index + 1]
    return prefix, replay_graph(prefix, game)


def _atomic_write_jsonl(path: str, observations: List[Observation]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for obs in observations:
            f.write(json.dumps(obs.to_dict(), ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: str, payload: dict) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _action_counts(O_t: List[Observation]) -> dict:
    """统计各 action 类型的数量。"""
    from collections import Counter
    return dict(Counter(o.action for o in O_t))


def _tag_counts(O_t: List[Observation]) -> dict:
    """统计各 tag 类型的数量。"""
    from collections import Counter
    return dict(Counter(o.tag for o in O_t))
