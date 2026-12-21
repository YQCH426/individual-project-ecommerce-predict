# fashion_returns_master.csv 落地说明

## 本项目稳定发布 URL（选定 · 自制发布）

下列链接指向**本仓库已校验制品**（可点开下载），不是原 Kaggle 作者 dataset 页：

| 资源 | URL |
|------|-----|
| 主表 CSV | https://raw.githubusercontent.com/YQCH426/individual-project-ecommerce-predict/main/fashion_returns_master.csv |
| 浏览页 | https://github.com/YQCH426/individual-project-ecommerce-predict/blob/main/fashion_returns_master.csv |
| 字段字典 | https://raw.githubusercontent.com/YQCH426/individual-project-ecommerce-predict/main/data_dictionary.csv |
| 仓库 | https://github.com/YQCH426/individual-project-ecommerce-predict |

答辩口径：公开检索未锁定唯一第三方 dataset slug；复现以本项目 GitHub 发布文件 + SHA-256 为准。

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

主题相近代码线索（**非**本表官方下载页）：[sergionefedov/notebook6cc409dd39](https://www.kaggle.com/code/sergionefedov/notebook6cc409dd39)。

## 搜索结论（第三方平台）

- HuggingFace / Kaggle 公开检索**未找到**与本项目 22 特征 + `return_reason` + `returned` 同构且可稳定解析的 dataset slug。
- 其它公开退货集 schema 不一致，不作主建模表；对照见 `appendix_public_sources.md`。

## 列校验

- 所需 22 特征全部存在；`return_reason` / `returned` 存在；`order_id` 建模时剔除。
- **无品牌列**：品牌知识库见 `data/brand_lexicon.csv`（建议勾选，非品牌退货率）。
