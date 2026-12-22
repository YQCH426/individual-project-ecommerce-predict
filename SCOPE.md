# 交付范围（本仓库）

本远程仓库跟踪的是 **电商退货风险 / 行为漏斗 / AI 避雷** 个人项目核心代码与验收制品。

## 计入交付

- `app.py`、`return_model.py`、`returns_analysis.py`、`behavior_funnel.py`、`prompt_evidence.py`、`rees46_funnel.py`
- `fashion_returns_master.csv`、`data_dictionary.csv`（主表可复核）
- `outputs/tables/` 中已 allowlist 的验收/附录表
- `scripts/` 中已入库的建表与验收脚本
- `tests/`、`.github/workflows/pytest.yml`
- `README.md`、`STREAMLIT_DEPLOY.md`、`SCOPE.md`

## 不计入交付（即使出现在本机工作区）

下列内容应放在 **`_local_archive/`**（已 gitignore）或仓库外，**不属于**本项目评分/复现范围：

- 其它课程目录（如 `weeks/`、`sse_point_forecast/`、`star50_week_forecast/`）
- 本地报告/课件（`.docx`、`.zip`、讲稿等）
- 本地密钥（`.streamlit/secrets.toml`、`.env`）
- 除默认路径制品外的运行时模型缓存 `outputs/models/*.joblib`
- 约 3GB 的 `UserBehavior.csv`（Cloud 用入库汇总表降级）

主表声明：`fashion_returns_master.csv` 是教学订单表口径，结论不外推到真实品牌或淘宝订单。

品牌知识库（交付内）：`data/brand_lexicon.csv` — 建议确认，非主表品牌退货率。

复现检查：`python scripts/verify_repro.py` 然后 `python -m pytest tests/ -q`。  
验收脚本清单：`python scripts/run_acceptance.py`。
