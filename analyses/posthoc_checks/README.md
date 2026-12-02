# rebuttal_checks：rebuttal 引用的离线补算（2026-11-01）

都是事后描述性分析，不属于论文预先指定的检验。全程 0 次 API 调用：`project_legal_posterior.py` 用 `offline=True` 重放锁定的 v4 缓存，缓存未命中会直接报错，并断言 `api_calls == 0`。其余脚本只读结果文件和处理后的对局记录。

| 脚本 | 输出 | 内容 |
|---|---|---|
| `project_legal_posterior.py` | `legal_projection.txt`、`legal_projection.json` | 把 SC、BIRD 的逐座位信念投影到 H(Q,F) 上的合法后验，在确认集上选温度（对基线有利）。SC 未投影时复现论文的 0.934 / 0.466，BIRD 复现 1.403 / 0.714 |
| `room_cluster_ci.py` | `room_cluster_ci.txt` | CABAL 和精简版对各基线的差值，按房间聚类的 bootstrap 区间（378 个房间，10,000 次，seed 42） |
| `seat_lean_and_scale.py` | `seat_lean_and_scale.txt` | 公开确认身份的座位统计；精简版的配对比较（项目自带的 `paired_bootstrap_ci`，复现论文的 CABAL−SC [2.65, 5.29]）；9 人和 12 人局的枚举耗时 |
| `ai_response_checks.py` | `ai_response_checks.txt` | 回复 AI 评审用：修正器增益和领先幅度按已见、未见房间拆分；没有确认身份的 820 局上的 RIA、Exact |

## 主要结果

- **合法后验（NLL / Brier）：** SC 0.852 / 0.446（未投影 0.934 / 0.466），BIRD 1.377 / 0.707（未投影 1.403 / 0.714），CABAL 0.649 / 0.377，精简版 0.679 / 0.388。
- **房间聚类：** CABAL−SC 的 RIA 差值 +3.94，聚类区间 [2.56, 5.36]。
- **确认身份：** 280 局有确认座位，共 309 / 9,900 个，所有方法全对。不计这些座位，CABAL 70.42，SC 66.35。
- **精简版：** 比 SC 高 RIA +3.09 [1.87, 4.32]、Exact +4.27 [1.55, 7.00]。
- **12 人局：** 4-1-1-1-1-4 配置有 831,600 个合法世界。合成数据（随机分数、60 条边、2 线程 CPU）下，一次前向约 0.2 s，一次反向传播约 48 s。反向传播慢是因为现有实现会展开 世界数 × 边数 × 角色对数 的张量。

## 复现

```bash
ROOT="../.."
python room_cluster_ci.py "$ROOT/results/current"
python project_legal_posterior.py "$ROOT" "$ROOT/results/current" legal_projection.json
python seat_lean_and_scale.py "$ROOT" "$ROOT/results/current" "$ROOT/data/confirmation_records"
python ai_response_checks.py "$ROOT" "$ROOT/results/current"
```
