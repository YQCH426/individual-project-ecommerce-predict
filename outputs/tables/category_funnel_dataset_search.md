# 按品类购买漏斗：数据寻源结果

目标：找到「浏览 → 加购 → 购买」且带**可读品类名**的行为数据，最好能与本项目服装细类（dress / jeans…）对照。

## 结论一览

| 候选 | 能否做「按品类」漏斗 | 能否对齐本项目服装细类 | 建议 |
|------|----------------------|------------------------|------|
| 天池 `UserBehavior.csv`（已有） | 仅能按匿名 `category_id` | **否**（官方无品类名映射） | 维持现状宏观漏斗 |
| REES46 / Kaggle multi-category store | **能**（有 `category_code`） | **否**（品类树不同，且无退货字段） | 可做**附录/扩展页**：按可读品类漏斗演示 |
| 本机 Downloads / 课堂目录 | 未发现带品类名的行为+漏斗新表 | — | — |

## 1. 天池 UserBehavior（当前主行为源）

- 官方：[淘宝用户购物行为数据集](https://tianchi.aliyun.com/dataset/649)
- 字段：`user_id, item_id, category_id, behavior_type, timestamp`
- 类目约 **9,439** 个，均为序列化整数；**未提供 category_id → 中文/英文品类名**
- 项目内已有按匿名 ID 的漏斗产物：`category_funnel.csv` / `category_funnel_all.csv`（数字 ID，不可读）
- **结论**：无法做出「连衣裙漏斗」；不是没算，是缺名字。

## 2. 可用替代：REES46 多品类电商行为（推荐作为扩展数据）

- Kaggle：[eCommerce behavior data from multi category store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)
- HuggingFace 镜像示例：`kevykibbz/ecommerce-behavior-data-from-multi-category-store_oct-nov_2019`
- 关键字段：
  - `event_type`：`view` / `cart` / `purchase`（可组漏斗；另有 `remove_from_cart`）
  - **`category_code`**：可读层级类目，如 `electronics.smartphone`、`appliances.*`、部分服饰相关码
  - `category_id`, `brand`, `price`, `user_id`, `user_session`
- 体量：单月约 GB 级；可用一个月子集或社区 sample 做演示
- **能做什么**：按 `category_code`（或一级前缀）做 view→cart→purchase 漏斗，页面上「换品类漏斗会变」
- **不能做什么**：
  - 与 `fashion_returns_master` 的 dress/jeans **不是同一套类目**，不可宣称「该漏斗=本项目退货品类弃单率」
  - 无 `return_reason` / `returned`，**不能**替换退货侧分析

## 3. 电子产品专用子集（可选）

- Kaggle：[eCommerce events history in electronics store](https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store)
- 同 schema，品类偏数码；适合附录「数码漏斗 vs 服装退货」对照，仍非本项目主表对齐。

## 4. 本地已排查

- `data/raw/UserBehavior.csv`：天池原表，无品类名
- `outputs/tables/category_funnel*.csv`：匿名 ID 漏斗，非中文品类
- Downloads / 课堂目录：未发现可替代的「品类名 + pv/cart/buy」干净小表

## 5. 若要落地到产品（下一步选项）

1. **最小演示（推荐）**：下载 REES46 某月或 sample → DuckDB 按 `category_code` 聚合漏斗 → 新页签/附录「可读品类漏斗（外部数据）」并大字声明与退货侧无关  
2. **仅报告**：写清天池无映射；引用 REES46 作为「理论上可按品类做漏斗」的外部证据，暂不入库  
3. **不建议**：把匿名 `category_id` Top N 硬贴成连衣裙/裤装

## 6. 报告可用表述

> 天池行为数据仅含匿名类目 ID、无官方名称映射，故主产品购买漏斗保持全库宏观。公开可复现的按品类漏斗需换用带 `category_code` 的 REES46 等多品类行为集；该类数据可支撑「换品类漏斗变化」的交互，但与本项目服装退货细类无法键对齐，宜作扩展演示而非主结论混用。
