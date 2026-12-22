# Streamlit Community Cloud 公网部署（本仓库）

仓库已就绪：`app.py`、`requirements.txt`、`fashion_returns_master.csv`（约 5MB）已在 `main`。

> **Cloud 数据降级（已实现）**
> - `fashion_returns_master.csv`（约 5MB）**已入库** → 退货词云 / 预测完整可用；下载当时官方页与 SHA-256 见 `outputs/tables/fashion_returns_provenance.md`。
> - `UserBehavior.csv`（约 3GB）**不入库** → 行为漏斗页自动改用
>   `outputs/tables/stage1_sor_macro_funnel.csv`（本地全量聚合结果，数字一致），
>   顶部会显示「Cloud 降级」横幅；页面不崩溃、不空等扫描。
> - 退货模型：默认路径 `pre_decision` 的 joblib **已入库**（`outputs/models/rf_pre_decision_n200_…joblib`），Cloud 优先加载、避免冷启动；`RF_N_ESTIMATORS=200`。产品默认数字以 `decision_timing_model_metrics.csv` 的 `pre_decision` 为准；`model_comparison` 只作 22 特征对照。主表按教学订单表使用，结论不外推到真实店铺。

## 1. 登录并新建应用

1. 打开 https://share.streamlit.io/ → **Continue with GitHub** 授权（选可访问本仓库）。
2. **Create app / New app**，填写：

| 项 | 值 |
|---|---|
| Repository | `YQCH426/individual-project-ecommerce-predict` |
| Branch | `main` |
| Main file path | `app.py` |
| App URL（可选） | 已有应用沿用控制台分配名，不必改成示例名 |

3. 点 **Deploy**，等 1–3 分钟至 Running。

当前公网演示页：  
https://individual-project-ecommerce-predict-uhlggfhgzqqcvttpnlsemu.streamlit.app/

文档示例名 `https://yqch426-ecommerce-predict.streamlit.app` 不是这个应用，2026-12-22 复查返回 404。  
Cloud 面板里仓库名可能仍显示旧拼写 `individual-preoject-ecommerce-predict`；GitHub 已改名为 `individual-project-ecommerce-predict`，旧名会跳到当前仓库。  
推送到 `main` 后若页面仍是旧口径，到该应用 **Manage app → Reboot app**，再无痕打开上面的真实 URL。

## 2. 配置 Secrets（AI 避雷）

App → **⚙ Settings / Manage app** → **Secrets**，粘贴：

```toml
DEEPSEEK_API_KEY = "你的密钥"
```

Save 后重启应用。勿把密钥写进仓库。

## 3. 验收

- 无痕窗口打开公网 URL，侧边栏能选品类、词云/预测可用。
- 把 URL 写进报告封面与附录 A。
