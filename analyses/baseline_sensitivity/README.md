# Adapted baseline 敏感性分析(AAAI-27 rebuttal,2026-10-26)

目的:回应审稿人 71Xa 关于 CSP4SDG / LaBToM / BIRD 可能"调得不够"的质疑。

方法:
- 使用仓库中 `baselines/` 的改编 baseline 代码,在 API 缓存 `data/belief_cache/api/confirmation` 上离线重放(offline=True,0 次新 API 调用)。
- 只扫描 LLM 调用之后的自由参数(改它们不改变 LLM 请求,因此全部命中缓存):
  - CSP4SDG:assertion 权重 wA ∈ {1.5, 3, 10, 1e2, 1e4*, 1e6} × hypothesis 缩放 ∈ {1*, 5, 30}
  - LaBToM:rationality β ∈ 原文网格 {0.5, 0.71, 1, 1.41, 2, 2.83, 4} ∪ {1.5*}
  - BIRD:概率映射 {0.05/0.95*, 原文 0/1} × 优化器 {lr .05/250ep 全批量*, 原文 lr .01/20ep/batch 4, lr .01/250ep, lr .1/500ep}
  - `*` 为论文实际使用的设置
- 直接在 1,100 局确认集上选最优设置(对 baseline 最有利的乐观上界),再与 CABAL 做逐局配对 bootstrap(10,000 次,seed 42)。

结果见 `results.txt` / `sweep_summary.json`。要点:
- 默认设置复现论文数字:CSP4SDG 完全一致;LaBToM、BIRD 的 RIA 差 0.03 pp(NLL 一致),来自并列世界取舍。
- 最好的设置比论文设置的 RIA 最多高:CSP4SDG +0.09、LaBToM +0.01、BIRD +0.12 pp;exact 均不超过 3.36%。
- CABAL 领先最好设置:CSP4SDG +23.23 [21.63, 24.82]、LaBToM +27.70 [26.04, 29.43]、BIRD +33.59 [32.13, 35.08] pp。
- 未覆盖:需要新 LLM 调用的设计选择(prompt、BIRD 原文的 3 次采样+自反思、因素数量等)。

运行:`python3 drive.py <csp|labtom|bird> <配置数>` 分批生成 parts/,再 `python3 agg.py` 汇总(默认从当前仓库根目录读取 `data/` 与 `results/current/`)。
