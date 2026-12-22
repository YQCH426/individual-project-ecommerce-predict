# 双阶段消费风险理论模型

> 验收链条：**理论模型 → 假设 → 数据变量 → 评估指标**  
> 配套实证：`scripts/01_return_theory_eval.py`、`scripts/02_test_hypotheses.py`  
> 事前用户级漏斗验收：`scripts/13_user_funnel_acceptance.py` → `user_level_funnel_acceptance.md`  
> 明细表目录：`outputs/tables/`

---

## 1. 机制图（文字版）

```
┌──────────────────────────────────────────────────────────────────────────┐
│                     共享构念（贯通两阶段）                                  │
│                                                                          │
│   【感知风险 Perceived Risk】          【期望落差 Expectation Gap】         │
│   对不确定性与负面后果的主观评估         期望 vs 绩效的差距                    │
│   · 事前：抬高弃单概率                  · 事前：合身/品质不确定（预期态）       │
│   · 事后：信息不足/高风险倾向→退货        · 事后：size_mismatch 等已实现落差     │
└────────────────────────────┬─────────────────────────────────────────────┘
                             │
         ┌───────────────────┴───────────────────┐
         ▼                                       ▼
┌─────────────────────────┐           ┌─────────────────────────┐
│ 阶段一：事前弃单           │           │ 阶段二：事后退货           │
│ 理论：S-O-R + 感知风险     │           │ 理论：ECT 期望确认         │
│                         │           │                         │
│ S 刺激                  │  若完成购买 │ Expectation 期望         │
│  价格/评价/模特/品类…     │ ─────────► │  惯用尺码/版型/面料/评价   │
│ O 机体                  │           │ Performance / Gap       │
│  感知风险·信息搜寻        │           │  size_mismatch·多码…    │
│ R 反应                  │           │ Confirmation→退货       │
│  宏观漏斗：买 or 弃单     │           │  returned=1             │
│  (UserBehavior 匿名ID)  │           │  (fashion_returns)      │
└─────────────────────────┘           └─────────────────────────┘

闭环一句话：
  同一「合身不确定」在事前表现为感知风险驱动的弃单，
  在事后显化为期望—绩效落差驱动的退货。
```

**数据边界（避免误读）**

| 阶段 | 数据 | 品类语义 |
|------|------|----------|
| 事前宏观反应 R | `UserBehavior.csv` | ~9439 匿名 `category_id`，**不**硬贴中文服装名 |
| 事后退货 / 特征桥接 | `fashion_returns_master.csv` | 服装/时尚细类（dress/trousers/shoes…），**不含男装/美妆/数码**。本表呈教学订单表特征，结论不外推到真实品牌或淘宝订单 |

**防泄漏**：`return_reason` 与 `returned` 同源（`returned=0`⇔`not_returned`），`return_reason` **仅归因、不进预测特征**。

---

## 2. 变量映射表

### 2.1 共享构念 → 字段

| 共享构念 | 理论角色 | 事前操作化（S-O-R） | 事后操作化（ECT） | 关键数据变量 |
|----------|----------|-------------------|------------------|--------------|
| **感知风险** | 不确定性主观评估 | O：信息搜寻与风险倾向；抬高弃单 | 高风险倾向/信息不足→更高退货 | `price_usd`, `discount_pct`, `is_premium`, `return_shipping_free`, `customer_prior_return_rate`, `reviews_read`, `size_chart_viewed`, `model_shown`, `device` |
| **期望落差** | 期望−绩效差距 | 合身不确定→风险↑→弃单或囤码 | 已实现落差→未确认→退货 | `size_usual`, `size_ordered`, `size_mismatch`, `ordered_multiple_sizes`, `fit_type`, `fabric`, `avg_review_rating`；（归因用）`return_reason` |

完整构念表见：`outputs/tables/shared_constructs.csv`、`theory_construct_mapping.csv`。

### 2.2 阶段构念 → 字段（S-O-R / ECT）

| 阶段 | 理论构念 | 数据变量 | 备注 |
|------|----------|----------|------|
| 事前 | Stimulus (S) | `category`, `fabric`, `fit_type`, `price_usd`, `discount_pct`, `is_premium`, `avg_review_rating`, `num_reviews`, `model_shown` | 外部刺激 |
| 事前 | Organism (O) / 感知风险 | `reviews_read`, `size_chart_viewed`, `customer_prior_return_rate`, `device`, `return_shipping_free` | 机体加工 |
| 事前 | Response (R) | 用户级 cart 弃单率为主；事件级 `1-buy/cart` 只作漏斗次数对照 | 匿名品类宏观漏斗 |
| 事后 | Expectation | `size_usual`, `fit_type`, `fabric`, `avg_review_rating`, `reviews_read`, `model_shown` | 期望侧 |
| 事后 | Performance / Gap | `size_ordered`, `size_mismatch`, `ordered_multiple_sizes` | 落差代理；核心=`size_mismatch` |
| 事后 | Behavior | `returned`（标签）；`return_reason`（仅归因） | 预测禁用 `return_reason`/`order_id` |

### 2.3 H2 特征分组（基础 vs 落差代理）

| 组别 | 变量 |
|------|------|
| **基础特征** | `marketplace_region`, `category`, `device`, `price_usd`, `discount_pct`, `is_premium`, `customer_prior_orders`, `customer_prior_return_rate`, `is_gift`, `days_to_delivery`, `return_shipping_free` |
| **落差/信息代理** | `fit_type`, `fabric`, `size_ordered`, `size_usual`, `size_mismatch`, `ordered_multiple_sizes`, `avg_review_rating`, `num_reviews`, `reviews_read`, `size_chart_viewed`, `model_shown` |

---

## 3. 假设清单

| ID | 假设陈述 | 锚定共享构念 |
|----|----------|--------------|
| **H1** | 期望落差类退货原因占比越高的品类，退货率越高 | 期望落差 |
| **H2** | 加入尺码/版型/面料/信息搜索等落差代理特征后，模型预测绩效显著优于仅基础特征 | 期望落差 + 感知风险（信息缓释） |
| **H3** | 事前尺码/信息搜索代理与退货率显著相关 | 感知风险（事前）→ 事后 `returned` |

**`return_reason` 的 ECT 二分**（见 `outputs/tables/return_reason_ect_taxonomy.csv`）：

| ECT 类 | 含义 | 英文取值 |
|--------|------|----------|
| **期望落差类** | 尺码、版型、色差、质量/破损 | `size_too_large`, `size_too_small`, `poor_fit`, `wrong_color`, `quality_defect`, `damaged` |
| **非落差类** | 改变主意、未退货 | `changed_mind`, `not_returned` |

---

## 4. 验收总表：理论 → 假设 → 变量 → 指标

| 理论模型节点 | 假设 | 数据变量（操作化） | 评估指标 / 判定规则 | 实证结果（摘要） |
|--------------|------|-------------------|---------------------|------------------|
| **期望落差**（品类层落差结构） | H1 | 按 `category`：`return_rate=mean(returned)`；`gap_share`=退货中 **ECT 期望落差类**原因占比（尺码/版型/色差/质量·破损；非落差=`changed_mind`） | Spearman ρ(`return_rate`,`gap_share`)，α=0.05；ρ>0 且 p<0.05 → 规则过线。incidence 相关不另作支持 | **规则过线、实质证据弱**：ρ=0.782，p=0.0075，n=10；gap_share 仅 **90.4%–93.1%**，95%CI **[0.36, 0.96]**。描述性结论：退货原因绝大多数是到手与预期不符；不宜写成已证实「占比越高退货率越高」 |
| **期望落差 + 感知风险信息缓释**（特征增量） | H2 | 基础特征 vs 基础+落差代理（见 §2.3）；标签=`returned` | RF 分层 8:2；AUC/F1；ΔAUC 配对 bootstrap 95%CI 下界>0 → 支持 | **支持**：AUC 0.690→0.833；ΔAUC CI **[0.133, 0.153]**。产品默认路径仍是 `pre_decision` AUC **0.718**，精确率 **0.396** |
| **感知风险**（事前代理→事后行为） | H3 | `reviews_read`, `size_chart_viewed`, `model_shown`, `ordered_multiple_sizes` ↔ `returned` | 点二列相关 + χ²；信息搜寻期望负向、多码期望正向；p<0.05 且方向符合 → 支持 | **支持**：3/4 代理显著且方向符合（模特图不显著） |
| **S-O-R 反应端（描述性）** | （机制描述，非 H1–H3） | UserBehavior 用户级转化；事件漏斗作对照 | 主口径：用户级 cart 弃单；对照：事件级 `1-buy/cart` | 用户级弃单 **52.1%**；事件级 **63.6%**；浏览→加购 **6.2%** |
| **ECT 落差分层（描述性）** | （支撑 H1/H2） | `size_mismatch` → `returned` | 分组退货率 | mismatch=0 → **15.4%**；mismatch=2 → **70.1%** |

### 模型选择口径（不要写成「随机森林明显更强」）

同一划分、全部 22 个特征上：逻辑回归 AUC **0.837**，随机森林 AUC **0.834**，排序打平；森林准确率更高（0.798 对 0.763），召回更低（0.615 对 0.741）。去掉尺码、版型、评价等信息后，两种模型的 AUC 都会明显下降。拉开效果的是这些特征，不是算法。

演示页仍用随机森林，是因为页面还要展示特征重要性，风险分档也按这套森林的阈值校准。换成逻辑回归，排序几乎一样，解释图要重做。默认「下单前可得」看不到下单瞬间的尺码偏差：AUC 约 0.718，精确率约 0.396，召回约 0.777。高风险不等于会退。全特征 0.83 只是对照上限。

---

## 5. 决策时点切分与构念同构（升级）

**两阶段只做构念同构，不做伪因果**：事前 S-O-R 的反应端来自 UserBehavior **匿名** `category_id` 宏观漏斗；事后 ECT 来自服装/时尚细类退货表。共享的是「感知风险 / 期望落差」，**不是**同一批用户或同一中文品类的因果链。

| 时点 | 特征集合 | 用途 |
|------|----------|------|
| **PRE_DECISION** | 品类/面料/版型/价格/评价/是否读评·尺码表·模特图/历史退货率等 | 真正的事前预警模型 |
| **AT_CHECKOUT** | `size_ordered` / `size_usual` / `size_mismatch` / 多码 / 礼物 / 送达天数 | 下单瞬间追加信号 |
| **AT_ORDER** | PRE + CHECKOUT（= 原 22 特征白名单） | 全量对照 |
| **POST_RECEIPT** | `return_reason` → ECT 二分 | **仅归因**，永不进预测 X |

评估升级：H1 报告 ρ 的 bootstrap CI；H2 保留 ΔAUC CI，并增加 pre_decision vs basic、校准（Brier/ECE）；H3 增加 BH-FDR；重要性按 **GAP_PROXY vs BASIC** 与 **PRE vs CHECKOUT** 汇总；产品风险分档用测试集 **F1 最优阈值**（可复现）。

---

## 6. 一页式对应关系（答辩可用）

1. **理论模型**：共享构念「感知风险」「期望落差」贯通「事前 S-O-R 弃单」与「事后 ECT 退货」（构念同构，非品类硬对齐）。  
2. **假设**：H1 验落差结构，H2 验落差代理增量预测，H3 验事前风险代理与退货相关。  
3. **数据变量**：行为侧宏观漏斗（匿名 ID）+ `fashion_returns_master.csv`；预测按决策时点切分；`return_reason` 仅归因。  
4. **评估指标**：H1=Spearman+ρ CI；H2=AUC/F1+ΔAUC CI+校准；H3=点二列/χ²+FDR；辅以构念重要性与 F1 阈值分档。

---

## 7. 相关产出索引

| 文件 | 内容 |
|------|------|
| `outputs/theory_model.md` | 本文件（机制图 / 映射 / 假设 / 验收链） |
| `outputs/tables/shared_constructs.csv` | 共享构念定义 |
| `outputs/tables/theory_construct_mapping.csv` | 全量构念—字段映射 |
| `outputs/tables/hypothesis_statements.csv` | 假设操作化与判定规则 |
| `outputs/tables/hypothesis_tests_summary.md` | H1–H3 检验报告 |
| `outputs/tables/h1_*.csv` / `h2_*.csv` / `h3_*.csv` | 各假设明细 |
| `outputs/tables/feature_timing_definitions.csv` | 决策时点 / 构念组定义 |
| `outputs/tables/decision_timing_*.csv` | 时点模型对照与 ΔAUC |
| `outputs/tables/construct_importance_summary.csv` | 构念/时点重要性份额 |
| `outputs/tables/risk_threshold_calibration.csv` | F1 最优阈值与分档 |
| `outputs/tables/theory_tech_upgrade_acceptance.md` | 升级验收总评 |
| `outputs/tables/dual_stage_model_summary.md` | 双阶段评估摘要 |
| `outputs/tables/stage1_*.csv` / `stage2_*.csv` | 分阶段描述性结果 |
