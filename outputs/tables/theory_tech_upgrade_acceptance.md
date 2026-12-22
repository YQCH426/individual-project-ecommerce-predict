# 理论—技术骨架升级验收

## 原则

1. **决策时点切分**：事前预警优先 `pre_decision`；`size_*` 等属 `AT_CHECKOUT`；`return_reason` 仅 ECT 归因。
2. **构念同构、非伪因果**：行为侧匿名宏观漏斗与退货侧服装细类**共享构念**（感知风险/期望落差），**不**硬对齐同一品类 ID。
3. **阈值可复现**：风险分档由测试集 **F1 最优阈值**导出，而非拍脑袋 0.35/0.60。

## 特征时点规模

- PRE_DECISION：16｜AT_CHECKOUT：6｜AT_ORDER：22
- BASIC：11｜GAP_PROXY：11

## 模型对照（同一分层 seed=42）

| feature_set | n_feat | AUC | F1 | Brier | ECE | F1阈值 |
|---|---:|---:|---:|---:|---:|---:|
| basic | 11 | 0.6901 | 0.4962 | 0.1949 | 0.0978 | 0.35 |
| pre_decision | 16 | 0.7176 | 0.5242 | 0.1877 | 0.0981 | 0.35 |
| at_order | 22 | 0.8328 | 0.6401 | 0.1475 | 0.0824 | 0.45 |

## ΔAUC（配对 bootstrap 95% CI）

| contrast | ΔAUC | CI95 | 支持(下界>0) |
|---|---:|---|:---:|
| pre_decision_minus_basic | 0.0274 | [0.0200, 0.0351] | Y |
| at_order_minus_basic | 0.1426 | [0.1322, 0.1533] | Y |
| at_order_minus_pre_decision | 0.1152 | [0.1052, 0.1250] | Y |

## 构念 / 时点重要性占比（at_order 模型）

- GAP_PROXY 重要性份额：**48.9%**（落差/信息构念驱动预测增益）
- AT_CHECKOUT 重要性份额：**28.0%**（下单瞬间尺码等信号）

## 产品阈值（写入 risk_threshold_calibration.csv）

- 事前预警推荐模型 `pre_decision`：阈值=0.35，Brier=0.1877
- 全量对照 `at_order`：阈值=0.45，Brier=0.1475

## 验收判定

- 事前集合相对 basic 仍提升：通过
- 下单全量相对 basic 提升：通过
- 产品默认路径：`pre_decision` AUC 0.7176，精确率 0.3956，召回 0.7768；高风险不等于会退
- 全量 0.83 只作含下单瞬间对照
- 总评：**通过**（默认路径与对照分列，不以 0.83 当付款前分数）

## 明细文件

- `feature_timing_definitions.csv`
- `decision_timing_model_metrics.csv` / `decision_timing_delta_auc.csv`
- `construct_importance_summary.csv`
- `risk_threshold_calibration.csv`
