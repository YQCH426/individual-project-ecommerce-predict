# 附录：有官方链接的公开数据源（对照用，不替换主模型）

> **性质**：扩源只加厚「可点开的官方页 + 对照叙事」；**不**替换 `fashion_returns_master` 主建模，**不**重训并改口主 AUC。  
> **主表寻源**：见 `fashion_returns_provenance.md`（本机下载页为 Kaggle `sergionefedov/will-this-order-come-back`；2026-12-22 该页 404；SHA-256 制品化）。主表按教学订单表使用，结论不外推到真实店铺。

## 1. 本项目已用（主路径 / 扩展页）

| 角色 | 名称 | 官方链接 | 进主模型？ |
|------|------|----------|------------|
| 主建模微数据 | `fashion_returns_master.csv` | 下载当时：[Kaggle 历史页](https://www.kaggle.com/datasets/sergionefedov/will-this-order-come-back)（2026-12-22 复查 404）；当前复现：[本仓库 raw](https://raw.githubusercontent.com/YQCH426/individual-project-ecommerce-predict/main/fashion_returns_master.csv) | **是** |
| 宏观行为漏斗 | 天池 User Behavior | https://tianchi.aliyun.com/dataset/649 | 否（②） |
| 可读品类漏斗 | REES46 multi-category store | https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store | 否（⑤） |

## 2. 公开退货相关候选（仅附录对照）

下列均有 **Kaggle 数据集页**，但 schema **不等于**本项目 22 特征白名单，禁止硬映射进 `return_model`。

| 候选 | 官方链接 | 能对照什么 | 不能做什么 |
|------|----------|------------|------------|
| Retail Fashion Boutique 2025 | https://www.kaggle.com/datasets/pratyushpuri/retail-fashion-boutique-data-sales-analytics-2025 | 粗品类 × `is_returned` / `return_reason`；含品牌名（Zara/H&M 等） | 无尺码偏差等落差代理；不可替换主 AUC |
| Fashion & Apparel BI | https://www.kaggle.com/datasets/tundesundayadebayo/fashion-and-apparel-bi-relational-dataset | `returns_log` 合身原因（偏大/偏小）；SKU 含面料 | 星型多表、样本量小；不可与主表键对齐混训 |
| ReturnIQ Ecommerce Returns | https://www.kaggle.com/datasets/abhaygupta619/returniq-ecommerce-returns | 订单级退货原因分布（印度电商模拟） | 品类树与本项目 dress/jeans 不同 |
| E-commerce Product Returns 5M | https://www.kaggle.com/datasets/generaterealdata/ecommerce-product-returns-5m-items | 大规模合成退货、尺码驱动叙事 | 体量 GB 级；合成规则已知，不作本仓库主结论 |

行业量级与美妆/数码异质对照仍见：`appendix_cross_vertical_returns.md`。  
品牌场景代理边界见：`appendix_brand_external.md`。

## 3. 报告可用表述

> 主退货建模使用仓库内已校验的 `fashion_returns_master.csv`（SHA-256 见 provenance）。本表按教学订单表使用，结论不外推到真实店铺。本机下载页为 Kaggle `sergionefedov/will-this-order-come-back`；2026-12-22 该页复查为 404，当前可点击复现以本仓库 raw 为准。天池与 REES46 提供可点击的行为侧官方页。另列有官方链接的 Boutique / Apparel BI / ReturnIQ 等公开表，仅作原因分布或行业对照附录，不并入主模型特征白名单。
