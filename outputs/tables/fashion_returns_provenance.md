# fashion_returns_master.csv 落地说明

## 数据声明

本表呈教学订单表特征：正好 50,000 行、订单号 `ORD000000`–`ORD049999`、无缺失、无日期字段。下载当时的官方页现已失效，未能复核原始采集说明。本仓库结论只对这张表成立，不得写成某真实品牌、淘宝或天池订单，也不得外推到真实店铺。

## 官方采集源 URL

本机下载记录已锁定主表来自 Kaggle 数据集页：

https://www.kaggle.com/datasets/sergionefedov/will-this-order-come-back

| 项 | 值 |
|----|-----|
| 下载日期 | 2026-11-17 |
| 下载压缩包 | 本机 `Downloads/archive.zip`（不入库） |
| 压缩包内文件 | `fashion_returns_master.csv`、`data_dictionary.csv` |
| Kaggle dataset id / version | `11038515` / `17696922` |
| 下载直链形态 | `storage.googleapis.com/kaggle-data-sets/11038515/17696922/bundle/archive.zip` |
| 2026-12-22 公开复查 | 上述数据集页返回 404；Wayback 无存档 |

`data/OFFICIAL_SOURCE.url.txt` 记录该历史官方页。页面现已不可打开，答辩时同时给出下方 GitHub 镜像。

## 本仓库可复现镜像（Cloud / 克隆必达）

| 资源 | URL |
|------|-----|
| 主表 CSV | https://raw.githubusercontent.com/YQCH426/individual-project-ecommerce-predict/main/fashion_returns_master.csv |
| 浏览页 | https://github.com/YQCH426/individual-project-ecommerce-predict/blob/main/fashion_returns_master.csv |
| 字段字典 | https://raw.githubusercontent.com/YQCH426/individual-project-ecommerce-predict/main/data_dictionary.csv |
| 默认模型制品 | `outputs/models/rf_pre_decision_n200_rs42_418ca35aa968.joblib` |

## 与本机下载件对齐

| 项 | 下载原件 | 仓库主表 |
|----|----------|----------|
| 行数 × 列数 | 50,000 × 25 | 50,000 × 25 |
| 字段集合 | 与字典一致 | 相同 |
| 列顺序 | 字典顺序 | `scripts/02_place_fashion_returns.py` 重排后入库 |
| 单元格 | 按列名逐格一致 | 按列名逐格一致 |
| `data_dictionary.csv` SHA-256 | `9302dd4b26b48a644387c6d1a90fb44713db892a4e98ea21154b694f5da90871` | 相同 |
| 下载原件 CSV SHA-256 | `9508783d518b90e0865478c25a37c3c8c0ac0775afd3c615e51f4a52b1a81b8f` | — |
| 仓库 CSV SHA-256（LF） | — | `418ca35aa9687163825d6e3f4e2431e823f3e14e11fb9bf78c53f81cd1dd2dbd` |

将下载原件按仓库列顺序重写后，哈希与仓库主表一致。

## 可复现制品（本仓库核验）

| 项 | 值 |
|----|-----|
| 相对路径 | `fashion_returns_master.csv`（项目根） |
| 字节数 | `5,381,133`（LF；勿用 CRLF 计哈希） |
| SHA-256 | `418ca35aa9687163825d6e3f4e2431e823f3e14e11fb9bf78c53f81cd1dd2dbd` |
| shape | `50,000` × `25` |
| 字段字典 | `data_dictionary.csv` |
| 退货率（returned mean） | `0.2813` |

```bash
python -c "import hashlib,pathlib; p=pathlib.Path('fashion_returns_master.csv'); print(p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())"
```

同作者主题相近代码线索（页面现亦 404，不作下载页）：`https://www.kaggle.com/code/sergionefedov/notebook6cc409dd39`。

## 为何不重做主表

下载来源已由本机 Zone.Identifier、浏览器下载记录和文件内容对齐锁定。公开页 404 不影响本仓库已入库副本的复核。其它仍公开的退货集字段与本项目 22 特征白名单不一致，替换主表需要整条建模链路重做，且拿不到与当前制品同一份数据。

## 列校验

- 所需 22 特征全部存在；`return_reason` / `returned` 存在；`order_id` 建模时剔除。
- **无品牌列**：品牌知识库见 `data/brand_lexicon.csv`（建议勾选，非品牌退货率）。
