# Streamlit Community Cloud 公网部署（本仓库）

仓库已就绪：`app.py`、`requirements.txt`、`fashion_returns_master.csv`（约 5MB）已在 `main`。

> **Cloud 数据降级（已实现）**
> - `fashion_returns_master.csv`（约 5MB）**已入库** → 退货词云 / 预测完整可用；寻源与 SHA-256 见 `outputs/tables/fashion_returns_provenance.md`。
> - `UserBehavior.csv`（约 3GB）**不入库** → 行为漏斗页自动改用
>   `outputs/tables/stage1_sor_macro_funnel.csv`（本地全量聚合结果，数字一致），
>   顶部会显示「Cloud 降级」横幅；页面不崩溃、不空等扫描。
> - 退货模型：Cloud / 本地统一 `RF_N_ESTIMATORS=200`（与验收表同口径）；首次加载训练后写入 `outputs/models/`（运行时缓存，不入库）；同会话靠 Streamlit `cache_resource`。报告数字以入库 `model_comparison_metrics.csv` 为准。

## 1. 登录并新建应用

1. 打开 https://share.streamlit.io/ → **Continue with GitHub** 授权（选可访问本仓库）。
2. **Create app / New app**，填写：

| 项 | 值 |
|---|---|
| Repository | `YQCH426/individual-project-ecommerce-predict` |
| Branch | `main` |
| Main file path | `app.py` |
| App URL（可选） | `yqch426-ecommerce-predict`（被占用则改后缀） |

3. 点 **Deploy**，等 1–3 分钟至 Running。

公网地址形如：`https://yqch426-ecommerce-predict.streamlit.app`

## 2. 配置 Secrets（AI 避雷）

App → **⚙ Settings / Manage app** → **Secrets**，粘贴：

```toml
DEEPSEEK_API_KEY = "你的密钥"
```

Save 后重启应用。勿把密钥写进仓库。

## 3. 验收

- 无痕窗口打开公网 URL，侧边栏能选品类、词云/预测可用。
- 把 URL 写进报告封面与附录 A。
