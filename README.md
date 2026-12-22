# 电商退货风险预测与用户行为转化分析平台

> 退货可视化 · 退货预测 · 行为漏斗 · AI 避雷助手 —— 把消费决策从"凭感觉"变成"看数据"

## 项目简介

网购的信息不对称贯穿消费全流程：**下单前**只能靠精修图和精选好评做判断，容易冲动下单；**下单后**又常常因尺码、色差、质量等问题退货，赔上运费和时间。

本平台把服装退货数据与电商用户行为数据转化为可交互的分析界面：用词云复盘退货原因，用模型估计订单退货风险，用转化漏斗定位流失环节，再由 AI 消费避雷助手给出落地建议。指标均为**本仓库复现结果**，不是外部竞赛官方排名。

## 项目功能（五个页签）

| 页签 | 说明 |
|---|---|
| **① 避雷建议** | 品类/商品输入 → 退货要点；品牌知识库须确认；非品牌专属退货率、非下单担保 |
| **② 购买转化** | 天池行为漏斗；弃单主口径用户级约 52%，事件级约 64% 仅对照 |
| **③ 退货风险预测** | 默认 `pre_decision`≈0.72；全特征对照≈0.83 须分清 |
| **④ 研究说明** | 假设验收、**可点击数据源链接**、跨品类附录 |
| **⑤ 扩展·按品类漏斗** | REES46 可读品类 view→cart→purchase（与①退货细类不对齐） |

## 数据集介绍

**口径**：给出可点开的数据页或仓库 provenance；**本项目未参加对应官方排行榜**，不写「比赛第几名」。

### ① `fashion_returns_master.csv` —— 服装订单退货（主建模）

- **用途**：退货词云、退货预测、AI 属性切片。
- **内容**：5 万单；含品类、面料、版型、价格、尺码匹配等，以及 `returned` / `return_reason`（**无品牌列**）。
- **数据声明**：本表呈教学订单表特征（正好 50,000 行、`ORD000000`–`ORD049999`、无缺失、无日期）。官方下载页现已失效，未能复核原始采集说明。结论只对这张表成立，**不是**某真实品牌、淘宝或天池订单，也不能外推到真实店铺。
- **下载当时官方页（本机 2026-11-17）**：[Kaggle · Will This Order Come Back?](https://www.kaggle.com/datasets/sergionefedov/will-this-order-come-back)  
  2026-12-22 公开复查该页返回 404；寻源证据与 SHA-256 见 [`fashion_returns_provenance.md`](outputs/tables/fashion_returns_provenance.md)。
- **当前可点击复现 URL（本项目 GitHub）**：  
  https://raw.githubusercontent.com/YQCH426/individual-project-ecommerce-predict/main/fashion_returns_master.csv  
  （浏览页：[blob/main/…](https://github.com/YQCH426/individual-project-ecommerce-predict/blob/main/fashion_returns_master.csv)）
- **产品路径指标（默认）**：`pre_decision` RF AUC ≈ **0.718**，精确率 ≈ **0.396**，召回 ≈ **0.777**（见 `decision_timing_model_metrics.csv`）。AUC 只说明排序；高风险只提醒先核对，不等于会退。F1 阈值 0.35；提到 0.50 时精确率约 0.51、召回约 0.43。  
- **全特征对照（含下单瞬间）**：同划分 LR ≈ **0.837** / RF ≈ **0.834**（`model_comparison_metrics.csv`，22 特征）。这是上限对照，不是付款前避雷分数。  
- **Cloud**：约 5MB **已入库**；行为大 CSV 仍不入库。
- **品牌**：[`data/brand_lexicon.csv`](data/brand_lexicon.csv) 为知识库建议，须确认后才写入档次；禁止品牌专属退货率。

### ② 天池 `UserBehavior.csv` —— 淘宝用户行为（漏斗）

- **官方链接**：[天池 · User Behavior Data from Taobao](https://tianchi.aliyun.com/dataset/649)
- **主口径（用户级）**：加购过的用户里，约 **52.1%** 最终未下单；cart→buy 约 **47.9%**；中位间隔约 **42.3 小时**（`user_level_conversion_stats.csv`）。
- **对照（事件级）**：按行为次数，`1 - buy/cart` ≈ **63.6%**。只描述漏斗柱高，不和用户级 52.1% 混用。
- **存放**：本地 `data/raw/UserBehavior.csv` 或根目录；**不入库**（约 3GB）。Cloud 用已入库汇总表。

### ③ REES46 多品类行为 —— 扩展可读品类漏斗

- **官方链接**：[Kaggle · eCommerce behavior data from multi category store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)
- **用途**：⑤ 扩展页；与退货细类**不对齐**；非退货建模主源。

## 技术栈

| 技术 | 用途 |
|---|---|
| **Streamlit** | Web 应用框架 |
| **Pandas / NumPy / DuckDB** | 清洗、聚合、大表抽样 |
| **Scikit-learn / joblib** | 分类模型与磁盘缓存 |
| **Plotly / WordCloud / Matplotlib / jieba** | 可视化与词云 |
| **OpenAI SDK（DeepSeek）** | AI 避雷助手 |

## 运行依赖

- Python 3.9+（建议 3.10+）
- 依赖见 `requirements.txt`（含版本下界）

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/YQCH426/individual-project-ecommerce-predict.git
cd individual-project-ecommerce-predict
```

### 2. 虚拟环境与依赖

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. 数据文件

- **必需（Cloud/演示）**：根目录已含 `fashion_returns_master.csv`（克隆即得）。
- **可选（本地全量行为）**：放置 `UserBehavior.csv`；缺失时②页自动用离线汇总表。

### 4. 配置 LLM API Key（可选）

`.streamlit/secrets.toml`：

```toml
DEEPSEEK_API_KEY = "你的密钥"
```

未配置时 AI 模块回退模板建议。勿把密钥提交进 git。

### 5. 启动

```bash
python -m streamlit run app.py
```

公网演示页：  
https://individual-project-ecommerce-predict-uhlggfhgzqqcvttpnlsemu.streamlit.app/  
部署说明见 [`STREAMLIT_DEPLOY.md`](STREAMLIT_DEPLOY.md)。  
人工满意度用已采集的整站体验问卷 6 份，见 [`outputs/tables/user_eval_summary.md`](outputs/tables/user_eval_summary.md)。测试集标签尚未采集。

## 数据文件说明

| 文件 | 是否入库 | 原因 |
|------|----------|------|
| `fashion_returns_master.csv`（~5MB） | **是** | Cloud 词云/预测必需 |
| `data_dictionary.csv` | **是** | 与主表 provenance 配套 |
| `UserBehavior.csv`（~3GB） | 否 | 体积过大；用汇总表降级 |
| `outputs/tables/*`（allowlist） | 部分是 | 漏斗/验收/附录证据 |
| `outputs/models/rf_pre_decision_n200_*.joblib` | **是**（仅默认路径） | Cloud 免冷启动；其它 feature_set 仍可本地缓存 |

## 项目结构（核心）

```text
individual-project-ecommerce-predict/
├── app.py
├── return_model.py / returns_analysis.py / behavior_funnel.py
├── prompt_evidence.py / rees46_funnel.py
├── fashion_returns_master.csv / data_dictionary.csv
├── scripts/                    # 离线验收与建表
├── outputs/tables/             # 指标、provenance、附录
├── outputs/models/             # 默认路径 joblib 入库；其它缓存 gitignore
├── tests/                      # 关键单测
├── requirements.txt
├── STREAMLIT_DEPLOY.md
└── README.md
```

## 单独运行 / 测试

```bash
python scripts/verify_repro.py  # 哈希 + 验收表 AUC 一键核对
python return_model.py          # 训练并导出图表到 output/
python -m pytest tests/ -q      # 单测（含可复现回归）
```

Cloud / 本地随机森林统一 `RF_N_ESTIMATORS=200`。产品默认路径数字以 `outputs/tables/decision_timing_model_metrics.csv` 的 `pre_decision` 为准；`model_comparison_metrics.csv` 只作 22 特征对照。

交付范围见 [`SCOPE.md`](SCOPE.md)（本机其它课程文件未跟踪、不计入本项目）。

CI：推送到 `main` 时 GitHub Actions 跑 `verify_repro` + `pytest`。
