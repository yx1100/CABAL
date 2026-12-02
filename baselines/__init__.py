"""
baselines/ — 适配三种社交推理数据集的 6 个 Baseline 对比方法

方法：
  - LLM-Global: 直接读取完整公开记录并预测
  - CoT:     少样本思维链 (Wei et al., NeurIPS 2022)
  - ReAct:   推理-行动多轮交互 (Yao et al., ICLR 2023)
  - CSP4SDG-adapted: 约束满足 + LLM 增强推理
  - LaBToM-adapted:  贝叶斯心智理论结构适配
  - BIRD-adapted:    贝叶斯推断结构适配

统一接口：
  infer_<method>(game, speeches, api_key) -> {pid: role_en}
  run_baseline(method, game, speeches, api_key, return_beliefs=False) -> dict
"""

from .cot import infer_cot, infer_cot_sc
from .direct import infer_direct_llm_global
from .csp4sdg import infer_csp4sdg
from .labtom import infer_labtom
from .react import infer_react
from .bird import infer_bird

BASELINE_MAP = {
    "llm-global": infer_direct_llm_global,
    "cot": infer_cot,
    # Budget-matched self-consistency partner of the pooled audit.
    "cot-sc": infer_cot_sc,
    "csp4sdg-adapted": infer_csp4sdg,
    "labtom-adapted": infer_labtom,
    "react": infer_react,
    "bird-adapted": infer_bird,
}


def run_baseline(method: str, game: dict, speeches: list,
                 api_key: str, return_beliefs: bool = False) -> dict:
    """统一 baseline 入口。

    Args:
        method: one of BASELINE_MAP
        game: public game view without true player roles
        speeches: 公开发言列表 [{round, phase, speaker, text}, ...]
        api_key: DeepSeek API key
        return_beliefs: 若 True，返回 {"predictions": {pid: role}, "beliefs": {pid: {role: prob}}}

    Returns:
        {"predictions": {pid: role_en}}  # return_beliefs=False
        {"predictions": {pid: role_en}, "beliefs": {pid: {role: prob}}}  # return_beliefs=True
    """
    infer_fn = BASELINE_MAP.get(method.lower())
    if infer_fn is None:
        raise ValueError(
            f"Unknown baseline: {method}. "
            f"Choose from: {list(BASELINE_MAP.keys())}"
        )
    result = infer_fn(game, speeches, api_key)

    if not isinstance(result, dict) or "predictions" not in result:
        raise TypeError(f"{method} returned an invalid baseline result")
    if not return_beliefs:
        return {"predictions": result["predictions"]}
    return {**result, "beliefs": result.get("beliefs", {})}
