# AI 避雷输出评估报告

## 指标总览

| 指标 | 值 |
|---|---:|
| 用例数 | 7 |
| live 调用 | True |
| 延迟 mean / p50 / p95 (ms) | 1090.04 / 1681.18 / 2071.8 |
| 全用例格式成功率（含畸形压测） | 0.5714 |
| **真实调用格式成功率** | **1.0** |
| 畸形压测格式成功率 | 0.0 |
| 格式可用率（ok∨软修补） | 0.7143 |
| **理论一致性均分** (0-1) | **1.0** |
| **证据可追溯均分** (0-1) | **1.0** |
| **验收通过率**（内容用例） | **1.0**（5/5） |
| 硬回退率 | 0.2857 |
| 软修补率 | 0.1429 |

## 理论一致性规则（自动）

1. `pre_purchase_risk` 含感知风险/弃单/犹豫等事前词（构念：感知风险）  
2. `post_purchase_disconfirmation` 含退货/落差/尺码等事后词（构念：期望落差）  
3. `suggestion` 含可执行动作词（尺码表/运费险/晒图等）  
4. 禁止把匿名漏斗说成「品类专属弃单」  
5. `evidence_used` ≥ 2 且四字段形状正确  

## 证据可追溯 / 防编造（验收）

1. 事前→感知风险、事后→期望落差 字段映射成立  
2. `evidence_used` 条目能在结构化证据中找到字段名或数字  
3. 正文百分比/小时数 ≥80% 可在证据中对齐（禁止无中生有）  
4. 不编造「某服装品类专属弃单率」  

构念映射：感知风险/决策犹豫 → `pre_purchase_risk`；期望落差/ECT未确认 → `post_purchase_disconfirmation`。

## 条件允许时的人工 / 测试集

- 人工满意度已采集：整站体验问卷 `user_eval_responses.csv` 6 份，汇总见 `user_eval_summary.md`，不计入 AI 自动验收通过条件；
- 测试集标签尚未采集：`llm_advice_testset_labels.csv` 无真实人工标签，不计入通过条件。

## 复现

```bash
python scripts/14_llm_advice_eval.py           # offline
python scripts/14_llm_advice_eval.py --live    # 有 DEEPSEEK_API_KEY 时
```

## 产物

- `llm_advice_eval_runs.csv`
- `llm_advice_eval_summary.csv`
- `llm_advice_acceptance.md`
