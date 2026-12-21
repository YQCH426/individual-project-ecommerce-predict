# fashion_returns_master.csv 落地说明

## 可复现制品（本仓库核验）

| 项 | 值 |
|----|-----|
| 相对路径 | `fashion_returns_master.csv`（项目根） |
| 字节数 | `5,431,134` |
| SHA-256 | `b7922475b08340d04c7ccdd50f1239405088ed226ab5b0da6c30fef2a6febcc4` |
| shape | `50,000` × `25` |
| 字段字典 | 同仓库 `data_dictionary.csv` |
| 退货率（returned mean） | `0.2813` |

复核命令（任意环境）：

```bash
python -c "import hashlib,pathlib; p=pathlib.Path('fashion_returns_master.csv'); print(p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())"
```

**口径**：公开检索仍**未锁定唯一官方 dataset URL**；以本仓库已校验 CSV + 字典 + 哈希作为可复现制品。主题相近代码线索（**非**本表下载页）：[sergionefedov/notebook6cc409dd39](https://www.kaggle.com/code/sergionefedov/notebook6cc409dd39)。

## 搜索结论（HuggingFace / Kaggle）

- HuggingFace：`HfApi.list_datasets` 检索 `fashion returns` / `fashion_returns_master` / `return_reason fashion`，**未找到**与本项目 22 特征 + `return_reason` + `returned` 同构的公开数据集。
- Kaggle：存在同主题 notebook（上链），但公开检索未稳定解析到可匿名下载的 dataset slug；本机亦无 `~/.kaggle/kaggle.json` 时无法 API 重下。
- 其它 Kaggle 退货集（ReturnIQ、India ecommerce returns、Apparel BI、Fashion Boutique 等）列名与代码硬编码 schema **不一致**，硬映射会引入大量虚构字段，**已排除作为主建模表**；仅可作附录对照（见 `appendix_public_sources.md`）。

## 实际采用来源

- 本地 Kaggle 风格压缩包：`archive.zip`（内含 `fashion_returns_master.csv` + `data_dictionary.csv`）
- 已复制到项目根：`fashion_returns_master.csv`
- 字段字典：`data_dictionary.csv`

## 列校验

- 所需 22 特征全部存在：`True`
- `return_reason` / `returned` 存在：`True`
- 额外列：`order_id`（建模时剔除）
- **无需列名重映射**：源文件列名已与 `return_model.FEATURE_COLUMNS` 对齐。

## category / return_reason

- category: `['accessories', 'activewear', 'dress', 'jacket', 'jeans', 'knitwear', 'lingerie', 'shoes', 't_shirt', 'trousers']`
- return_reason: `['changed_mind', 'damaged', 'not_returned', 'poor_fit', 'quality_defect', 'size_too_large', 'size_too_small', 'wrong_color']`
