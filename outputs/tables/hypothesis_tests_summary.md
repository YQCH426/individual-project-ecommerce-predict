# 可检验假设 H1–H3 检验报告

## 假设陈述

| ID | 假设 | 共享构念 |
|---|---|---|
| H1 | 期望落差类退货原因占比越高的品类，退货率越高 | 期望落差 |
| H2 | 加入尺码/版型/面料/信息搜索等落差代理特征后，模型预测绩效显著优于仅基础特征 | 期望落差 + 感知风险（信息缓释） |
| H3 | 事前尺码/信息搜索代理与退货率显著相关 | 感知风险（事前）→ 事后 returned |

## H1 结果

- 检验：spearman(return_rate, gap_share_among_returns) with n_returned>=30; bootstrap 95% CI on ρ (category resample)
- Spearman(ρ) gap_share vs return_rate = **0.7818**，p=**0.007547**（品类数=10）
- ρ(share) bootstrap 95%CI = **[0.3585, 0.9610]**（小样本效应量区间）
- Spearman(ρ) gap_incidence vs return_rate = **0.9879**，p=**9.307e-08**
- 结论：**支持**
- 明细：`h1_category_gap_share.csv`

## H2 结果

- 检验：paired bootstrap 95% CI of ΔAUC (full - basic)
- AUC basic=**0.6901**，full=**0.8332**，ΔAUC=**0.1430**
- ΔAUC 95%CI = **[0.1327, 0.1534]**
- F1 basic=**0.4586**，full=**0.6314**
- 结论：**支持**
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
| H1 | 支持 |
| H2 | 支持 |
| H3 | 支持（FDR：支持） |
