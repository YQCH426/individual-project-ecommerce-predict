# 可检验假设 H1–H3 检验报告

## 假设陈述

| ID | 假设 | 共享构念 |
|---|---|---|
| H1 | 期望落差类退货原因占比越高的品类，退货率越高 | 期望落差 |
| H2 | 加入尺码/版型/面料/信息搜索等落差代理特征后，模型预测绩效显著优于仅基础特征 | 期望落差 + 感知风险（信息缓释） |
| H3 | 事前尺码/信息搜索代理与退货率显著相关 | 感知风险（事前）→ 事后 returned |

## H1 结果

- 检验：spearman(return_rate, gap_share_among_returns) with n_returned>=30; bootstrap 95% CI on ρ (category resample)
- 主检验 Spearman(ρ) gap_share vs return_rate = **0.7818**，p=**0.007547**（品类数=10）
- ρ(share) bootstrap 95%CI = **[0.3585, 0.9610]**（区间很宽，效应大小不稳定）
- 各品类「到手不符」占退货原因约 **90.4%–93.1%**，彼此几乎一样；退货率约 **16.9%–33.8%**。相关主要来自这几个百分点里的排序，不是落差结构明显不同。
- 附：gap_incidence vs return_rate 的 ρ=**0.9879** **不另作支持**。落差占比都接近九成时，发生率≈退货率×常数，高相关是算术结果。
- 预注册规则（ρ>0 且 p<0.05）：数值上过线。
- 对外结论：**不写成「已证实：落差占比越高，退货率越高」。** 站得住的说法是：这些服装细类的退货，绝大多数是到手和买之前想的不一样；品类之间差的是退货率高低，不是落差原因占比。H1 只说明少数品类上排序同向，样本小、占比差异小、置信区间宽。
- 明细：`h1_category_gap_share.csv`

## H2 结果

- 检验：paired bootstrap 95% CI of ΔAUC (full - basic)
- AUC basic=**0.6901**，full=**0.8332**，ΔAUC=**0.1430**
- ΔAUC 95%CI = **[0.1327, 0.1534]**
- F1 basic=**0.4586**，full=**0.6314**
- 结论：**支持**（这是特征增量检验，不是付款前产品分数）
- 产品默认路径：`pre_decision` AUC ≈ **0.718**，精确率 ≈ **0.396**，召回 ≈ **0.777**；高风险不等于会退
- 明细：`h2_model_comparison.csv`
- 决策时点升级对照见：`decision_timing_model_metrics.csv` / `theory_tech_upgrade_acceptance.md`

## H3 结果

- 检验：point-biserial + chi-square on pre proxies vs returned; BH-FDR on point-biserial p
- 方向正确且 p<0.05 的代理数：**3**
- 方向正确且 FDR<0.05 的代理数：**3**
- 结论（未校正）：**支持**；结论（BH-FDR）：**支持**
- 明细：`h3_proxy_association.csv`

## 总表

| 假设 | 结论 |
|---|---|
| H1 | 规则过线，实质证据弱（n=10） |
| H2 | 支持 |
| H3 | 支持（FDR：支持） |
