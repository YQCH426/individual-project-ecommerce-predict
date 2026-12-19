from pathlib import Path
import importlib
import json
import os
import sys

import streamlit as st

# 必须在任何其它 st.* 之前
st.set_page_config(page_title="电商消费避雷透视镜", page_icon="🛒", layout="wide")

import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import jieba
from openai import OpenAI

# Cloud 路径通常在 /mount/src/...；云端禁用 importlib.reload，避免启动异常
_IS_CLOUD = Path("/mount/src").exists() or bool(
    os.environ.get("STREAMLIT_SHARING_MODE")
)


def _load_local(mod_name: str):
    """本地可 reload 防缓存旧签名；Cloud 只用普通 import。"""
    if _IS_CLOUD:
        return importlib.import_module(mod_name)
    if mod_name in sys.modules:
        return importlib.reload(sys.modules[mod_name])
    return importlib.import_module(mod_name)


_behavior_funnel = _load_local("behavior_funnel")
build_behavior_funnel = _behavior_funnel.build_behavior_funnel
compute_conversion_rates = _behavior_funnel.compute_conversion_rates
user_behavior_csv_available = _behavior_funnel.user_behavior_csv_available
load_offline_macro_funnel = _behavior_funnel.load_offline_macro_funnel
make_behavior_funnel_figure = _behavior_funnel.make_behavior_funnel_figure

_return_model = _load_local("return_model")
business_conclusions = _return_model.business_conclusions
plot_confusion_matrix = _return_model.plot_confusion_matrix
plot_feature_importance = _return_model.plot_feature_importance
plot_roc_curve = _return_model.plot_roc_curve
predict_return_risk = _return_model.predict_return_risk
train_return_model = _return_model.train_return_model

_prompt_evidence = _load_local("prompt_evidence")
SYSTEM_PROMPT = _prompt_evidence.SYSTEM_PROMPT
build_fallback_advice_json = _prompt_evidence.build_fallback_advice_json
build_structured_evidence = _prompt_evidence.build_structured_evidence
evidence_to_display_rows = _prompt_evidence.evidence_to_display_rows
format_structured_prompt = _prompt_evidence.format_structured_prompt
resolve_advice_payload = _prompt_evidence.resolve_advice_payload

TABLES_DIR = Path(__file__).resolve().parent / "outputs" / "tables"

BASE_DIR = Path(__file__).resolve().parent
FASHION_RETURNS_CSV = BASE_DIR / "fashion_returns_master.csv"

# 退货侧英文品类 → 中文显示（仅覆盖 fashion_returns_master.csv 的服装/时尚类目）
CATEGORY_CN = {
    "dress": "连衣裙/裙装",
    "trousers": "裤装",
    "jeans": "牛仔裤",
    "t_shirt": "T恤",
    "shoes": "鞋靴",
    "activewear": "运动服",
    "knitwear": "针织衫",
    "jacket": "外套",
    "accessories": "配饰",
    "lingerie": "内衣",
}


def category_label(code: str) -> str:
    """英文品类码转中文展示名；未知码原样返回。"""
    return CATEGORY_CN.get(str(code), str(code))


@st.cache_data(show_spinner=False)
def load_fashion_category_options(csv_path: str = str(FASHION_RETURNS_CSV)) -> list[str]:
    """运行时读取 fashion_returns_master.csv 的 category.unique()。"""
    path = Path(csv_path)
    if not path.exists():
        return []
    categories = (
        pd.read_csv(path, usecols=["category"])["category"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    return sorted(categories)


@st.cache_resource(show_spinner=False)
def load_behavior_funnel_cached(random_state: int = 42):
    """缓存行为漏斗；Cloud 无大文件时内部自动离线降级。"""
    return build_behavior_funnel(random_state=random_state)


@st.cache_resource(show_spinner="正在训练随机森林（仅首次）...")
def load_return_model_cached(feature_set: str = "at_order"):
    """
    持久缓存随机森林。禁用 ttl=0：所有 tab 每次 rerun 都会执行本页代码，
    否则 Cloud 反复训练超时 → “Oh no. Error running app.”
    """
    n_est = 80 if _IS_CLOUD else 200
    return train_return_model(feature_set=feature_set, n_estimators=n_est)


@st.cache_data(show_spinner=False)
def load_reason_freq_cached(category_code: str):
    """按品类缓存退货原因频次（可序列化）；词云图在外部生成。"""
    ra = _load_local("returns_analysis")
    returns_df = ra.load_returns_data()
    if category_code:
        returns_df = returns_df[
            returns_df["category"].astype(str) == str(category_code)
        ].copy()
    if returns_df.empty:
        raise ValueError(f"品类 `{category_code}` 无可用退货记录")
    reason_freq = ra.get_return_reason_frequency(returns_df)
    return reason_freq, int(len(returns_df))


st.title("🛒 电商消费避雷数据分析与 AI 可视化平台")
st.markdown("基于真实行为与售后数据，打破信息不对称。")

# ---------- 数据可用性（Cloud 无大 CSV 时自动降级） ----------
HAS_FASHION_CSV = FASHION_RETURNS_CSV.exists()
HAS_USER_BEHAVIOR_CSV = user_behavior_csv_available()
HAS_OFFLINE_FUNNEL = (TABLES_DIR / "stage1_sor_macro_funnel.csv").exists()
CLOUD_DEGRADED = (not HAS_USER_BEHAVIOR_CSV) or (not HAS_FASHION_CSV)

st.info(
    "**页面展示范围**\n\n"
    "- **退货侧**（避雷分析 / 退货预测）：聚焦 `fashion_returns_master.csv` 的**服装/时尚**细类"
    "（连衣裙/裙装、裤装、鞋靴等 10 类），**不含男装、美妆、数码**。\n"
    "- **行为侧**（宏观漏斗页）：`UserBehavior.csv` 仅有匿名数字 `category_id`（约 9,439 个），"
    "展示为**匿名品类宏观漏斗**；无中文品类名、**不与**退货侧服装细类强行对齐。"
)

if CLOUD_DEGRADED:
    _deg_bits = []
    if HAS_FASHION_CSV:
        _deg_bits.append("退货/预测：**完整**（已加载 fashion CSV）")
    else:
        _deg_bits.append("退货/预测：**降级**（缺 fashion_returns_master.csv，词云与建模不可用）")
    if HAS_USER_BEHAVIOR_CSV:
        _deg_bits.append("行为漏斗：**完整**（DuckDB 扫描 UserBehavior）")
    elif HAS_OFFLINE_FUNNEL:
        _deg_bits.append(
            "行为漏斗：**Cloud 降级**（无 3GB UserBehavior，改用入库汇总表 "
            "`stage1_sor_macro_funnel.csv`，数字与全量一致）"
        )
    else:
        _deg_bits.append("行为漏斗：**不可用**（既无 UserBehavior 也无离线汇总表）")
    st.warning("**运行环境数据模式**\n\n- " + "\n- ".join(_deg_bits))

# ================= 侧边栏 =================
st.sidebar.header("筛选条件（退货/时尚侧）")
fashion_categories = load_fashion_category_options()
if fashion_categories:
    category = st.sidebar.selectbox(
        "选择服装/时尚品类",
        fashion_categories,
        format_func=category_label,
    )
    category_cn = category_label(category)
    st.sidebar.caption(f"英文原值：`{category}` → 显示：{category_cn}")
else:
    category = None
    category_cn = "（未加载到退货品类）"
    st.sidebar.warning("未找到 fashion_returns_master.csv，品类筛选暂不可用。")
st.sidebar.caption(
    "退货侧按服装/时尚细类筛选；行为侧页为匿名品类宏观漏斗，不按中文品类筛选。"
)

# ================= 顶部标签页 =================
tab_avoidance, tab_behavior, tab_model, tab_theory = st.tabs(
    [
        "🛒 电商避雷分析",
        "📊 匿名品类ID宏观漏斗",
        "🤖 退货预测建模",
        "📐 理论验收",
    ]
)

# ===========================================================================
# 标签页一：原有电商避雷分析
# 说明：以下模块一/二/三为原有代码，仅整体缩进放入标签页，业务逻辑保持不变。
# ===========================================================================
with tab_avoidance:
    st.caption(
        "**范围**：退货侧 · 服装/时尚细类归因。"
        "下方漏斗为行为侧**匿名宏观**真实汇总，**不会**随所选服装品类变化"
        "（两套数据无法按中文品类对齐）。"
    )

    # ================= 模块一：事前预警 =================
    st.header("1. 事前预警：高弃单率雷达")
    st.write(
        f"当前退货归因品类：**{category_cn}**"
        + (f"（`{category}`）" if category else "")
        + "。漏斗数字来自 UserBehavior 全库宏观，与该服装细类**无对应关系**。"
    )

    # 真实宏观漏斗：优先读离线汇总表；否则 DuckDB 全量扫描（默认 sample_ratio=1）
    _macro_csv = TABLES_DIR / "stage1_sor_macro_funnel.csv"
    if _macro_csv.exists():
        _macro = pd.read_csv(_macro_csv)
        funnel_data = dict(
            number=_macro["count"].astype(int).tolist(),
            stage=[
                f"{r.stage_cn} ({r.stage_en})"
                for r in _macro.itertuples()
            ],
        )
        _funnel_note = (
            f"数据来源：`stage1_sor_macro_funnel.csv`（DuckDB 全量聚合落盘）。"
            f"加购→购买弃单率约 "
            f"{float(_macro.loc[_macro['stage_en']=='buy', 'abandon_vs_prev'].iloc[0]):.1%}。"
        )
    else:
        _fig_b, _meta_b = load_behavior_funnel_cached(
            st.session_state.get("behavior_random_state", 42)
        )
        if _fig_b is not None and _meta_b.get("counts"):
            _order = ["pv", "cart", "fav", "buy"]
            _labels = {
                "pv": "浏览 (pv)",
                "cart": "加购 (cart)",
                "fav": "收藏 (fav)",
                "buy": "购买 (buy)",
            }
            funnel_data = dict(
                number=[int(_meta_b["counts"].get(k, 0)) for k in _order],
                stage=[_labels[k] for k in _order],
            )
            _funnel_note = (
                f"DuckDB 扫描行数 {_meta_b.get('total_rows', 0):,}，"
                f"覆盖 {_meta_b.get('sample_ratio', 0):.0%}（1=全量，非抽样估计）。"
            )
        else:
            funnel_data = None
            _funnel_note = _meta_b.get("error", "行为漏斗暂不可用")

    if funnel_data is not None:
        fig_funnel = px.funnel(
            funnel_data,
            x="number",
            y="stage",
            title="匿名品类宏观购买转化漏斗（全库，与侧边栏服装品类无关）",
        )
        st.plotly_chart(fig_funnel, use_container_width=True)
        st.caption(_funnel_note)
        st.info(
            "换侧边栏「连衣裙/裤装/…」时数字不变是**预期行为**："
            "行为数据只有匿名 `category_id`，不能拆成该服装细类的专属漏斗。"
            "品类差异请看下方退货词云 / AI 建议 / 理论验收页。"
        )
    else:
        st.warning(_funnel_note)

    # ================= 模块二：事后实锤 =================
    st.header("2. 事后实锤：退货原因高频词")
    st.write(
        f"基于 **{category_cn}** 退货订单统计（数据源仅含服装/时尚 10 细类，"
        "原始表本身不含男装/美妆/数码，故无法展示这几类）。"
    )

    try:
        if not category:
            raise FileNotFoundError("未选择品类")
        reason_freq, n_rows = load_reason_freq_cached(str(category))
        ra = _load_local("returns_analysis")
        fig_wc = ra.make_wordcloud_figure(reason_freq)
        st.pyplot(fig_wc)
        plt.close(fig_wc)
        st.caption(
            f"样本：`{category}` · {category_cn} · {n_rows:,} 行；"
            "切换侧边栏品类后词云与频次表会更新。"
        )
        with st.expander("查看退货原因频次明细"):
            freq_table = sorted(
                reason_freq.items(), key=lambda item: item[1], reverse=True
            )
            st.dataframe(
                pd.DataFrame(freq_table, columns=["退货原因", "出现次数"]),
                use_container_width=True,
            )
    except FileNotFoundError:
        st.info("提示：未找到 fashion_returns_master.csv，本次跳过词云图展示。")
    except Exception as e:
        st.warning(f"词云图生成失败：{e}")

    # ================= 模块三：AI 智能导购 =================
    st.header("3. AI 智能避雷导购")
    st.write(
        "输入为**结构化证据**；模型须区分**事前预警**与**事后归因**，"
        "并只输出固定 JSON 字段：`pre_purchase_risk`、`post_purchase_disconfirmation`、"
        "`suggestion`、`evidence_used`。"
    )

    evidence = build_structured_evidence(category)
    evidence_df = evidence_to_display_rows(evidence)
    st.subheader("结构化证据（写入 Prompt）")
    st.dataframe(evidence_df, use_container_width=True, hide_index=True)
    prompt = format_structured_prompt(evidence)
    with st.expander("查看将发送给模型的 Prompt"):
        st.code(prompt, language="markdown")

    def _render_advice_result(result: dict, title: str) -> None:
        data = result.get("data") or {}
        st.markdown(f"**{title}**")
        mode = result.get("fallback_mode", "none")
        if result.get("ok"):
            st.caption("格式校验：通过")
        elif mode == "soft_patch":
            st.warning("格式校验未完全通过，已**软修补**缺失字段（保留模型有效内容）。")
        else:
            st.error("格式校验失败，已启用**失败回退模板**（证据驱动）。")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**事前预警** `pre_purchase_risk`")
            st.info(data.get("pre_purchase_risk") or "（空）")
        with c2:
            st.markdown("**事后归因** `post_purchase_disconfirmation`")
            st.warning(data.get("post_purchase_disconfirmation") or "（空）")
        st.markdown("**建议** `suggestion`")
        for i, tip in enumerate(data.get("suggestion") or [], start=1):
            st.write(f"{i}. {tip}")
        st.markdown("**所用证据** `evidence_used`")
        st.write(", ".join(data.get("evidence_used") or []) or "—")
        with st.expander("校验详情 / JSON"):
            st.write(
                {
                    "ok": result.get("ok"),
                    "used_fallback": result.get("used_fallback"),
                    "fallback_mode": mode,
                    "problems": result.get("problems") or [],
                }
            )
            st.code(json.dumps(data, ensure_ascii=False, indent=2), language="json")
            if result.get("raw_preview") and mode != "none":
                st.caption("模型原始输出预览：")
                st.code(result.get("raw_preview") or "", language="text")

    if st.button("生成避雷建议"):
        with st.spinner("AI 正在基于结构化证据研判（JSON + 格式校验）..."):
            try:
                api_key = st.secrets.get("DEEPSEEK_API_KEY", "")
            except Exception:
                api_key = ""

            if not api_key:
                st.error(
                    "⚠️ 未检测到 API Key！请在 .streamlit/secrets.toml 中填入 DEEPSEEK_API_KEY。"
                )
                result = {
                    "ok": False,
                    "used_fallback": True,
                    "fallback_mode": "hard_template",
                    "problems": ["无 API Key，使用失败回退模板"],
                    "data": build_fallback_advice_json(evidence),
                    "raw_preview": "",
                }
                _render_advice_result(result, "🔍 回退模板输出（无 API Key）")
            else:
                raw = ""
                try:
                    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
                    try:
                        response = client.chat.completions.create(
                            model="deepseek-chat",
                            messages=[
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": prompt},
                            ],
                            temperature=0.3,
                            response_format={"type": "json_object"},
                        )
                        raw = response.choices[0].message.content or ""
                    except Exception as e_fmt:
                        err = str(e_fmt).lower()
                        if "response_format" in err or "json_object" in err:
                            response = client.chat.completions.create(
                                model="deepseek-chat",
                                messages=[
                                    {"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": prompt},
                                ],
                                temperature=0.3,
                            )
                            raw = response.choices[0].message.content or ""
                        else:
                            raise

                    result = resolve_advice_payload(raw, evidence)
                    if not result.get("ok") and "response_format" in (raw or ""):
                        pass
                    title = (
                        "🔍 AI 结构化输出"
                        if result.get("ok")
                        else "🔍 AI 输出（已校验/回退）"
                    )
                    _render_advice_result(result, title)
                except Exception as e:
                    st.error(f"调用 AI 接口失败：{e}")
                    result = resolve_advice_payload(None, evidence)
                    result["problems"] = [f"接口异常: {e}"] + list(
                        result.get("problems") or []
                    )
                    _render_advice_result(result, "🔍 接口失败 · 回退模板")

# ===========================================================================
# 标签页二：用户行为转化分析（新增）
# ===========================================================================
with tab_behavior:
    st.header("匿名品类 ID 宏观漏斗（UserBehavior）")
    st.warning(
        "**范围**：行为侧 · **匿名品类宏观漏斗**"
        "（`category_id` 为匿名数字，约九千个；无中文品类名）。"
        "**不与**退货侧服装/时尚细类强行对齐。"
        "仅做全库浏览→加购→收藏→下单宏观统计。"
    )

    if "behavior_random_state" not in st.session_state:
        st.session_state.behavior_random_state = 42

    # Cloud / 无大文件：直接离线汇总，避免空等 DuckDB 报错
    if not HAS_USER_BEHAVIOR_CSV:
        st.info(
            "**Cloud 降级模式**：未检测到约 3.4GB 的 `UserBehavior.csv`（按设计不入库）。"
            "本页使用已入库的 `stage1_sor_macro_funnel.csv`（本地全量 DuckDB 聚合结果），"
            "数字与全量扫描一致，页面可正常演示。"
        )
        try:
            behavior_meta = load_offline_macro_funnel(TABLES_DIR)
            fig_behavior = make_behavior_funnel_figure(
                behavior_meta["counts"],
                title="用户行为转化漏斗（Cloud 降级 · 离线全量汇总）",
            )
        except Exception as exc:  # noqa: BLE001
            fig_behavior, behavior_meta = None, {"error": str(exc), "counts": {}}
    else:
        st.markdown(
            """
            **扫描说明**：天池 `UserBehavior.csv` 约 **3.42GB**，**不**用 pandas 全表载入。
            本页用 **DuckDB** 流式聚合后只取回 4 行汇总。
            """
        )
        resample_column, seed_column = st.columns([1, 4])
        if resample_column.button("🔄 重新扫描", use_container_width=True):
            st.session_state.behavior_random_state += 1
            load_behavior_funnel_cached.clear()
            st.rerun()
        seed_column.caption(
            f"引擎：DuckDB ｜ 缓存键种子：{st.session_state.behavior_random_state}"
        )
        loading_placeholder = st.empty()
        with loading_placeholder.container():
            st.info("正在用 DuckDB 扫描 UserBehavior.csv，请稍候...")
        fig_behavior, behavior_meta = load_behavior_funnel_cached(
            st.session_state.behavior_random_state
        )
        loading_placeholder.empty()

    if fig_behavior is not None:
        st.plotly_chart(fig_behavior, use_container_width=True)
        engine = behavior_meta.get("engine", "duckdb")
        st.caption(
            f"引擎：{engine} ｜ "
            f"总行数：{int(behavior_meta.get('total_rows') or 0):,} ｜ "
            f"聚合行数：{int(behavior_meta.get('sampled_rows') or 0):,} ｜ "
            f"覆盖：{float(behavior_meta.get('sample_ratio') or 0):.0%}"
            + (" ｜ **已降级离线汇总**" if behavior_meta.get("degraded") else "")
        )
        st.subheader("各阶段数量与转化率")
        conversion_df = compute_conversion_rates(behavior_meta["counts"])
        st.dataframe(conversion_df, use_container_width=True)
        st.subheader("业务解读（宏观层，非中文品类拆分）")
        st.markdown(
            """
            - **浏览 → 加购流失极高**：加购转化约 6%，大量流量未形成购买意向（匿名宏观，勿贴中文品类）。
            - **加购 → 购买弃单约 63.6%**：对应事前感知风险驱动的弃单反应。
            - **与退货页关系**：退货归因在服装细类；本页只提供行为侧背景，二者勿硬贴。
            """
        )
    else:
        st.warning(f"用户行为漏斗生成失败：{behavior_meta.get('error')}")

# ===========================================================================
# 标签页三：退货预测建模（随机森林，新增）
# 说明：训练逻辑全部封装在 return_model.py，本页只负责展示与交互。
# ===========================================================================
with tab_model:
    st.header("退货预测建模：随机森林")
    st.markdown(
        """
        以 `fashion_returns_master.csv` 为数据源，预测订单**是否会被退货**（`returned`）。

        - **范围**：退货侧 · 服装/时尚细类；**不含男装、美妆、数码**；与行为侧匿名宏观漏斗分离。
        - **决策时点**：`pre_decision`=浏览阶段可得；`at_order`=再加下单瞬间尺码等；`return_reason` 永不入模。
        - **防泄漏**：剔除 `return_reason` / `order_id`；分层 8:2；F1 最优阈值校准风险分档。
        - **Cloud**：该 CSV 约 5MB 已入库；若仍缺失则本页整体降级为不可用提示（不崩溃）。
        """
    )

    model_result = None
    if not HAS_FASHION_CSV:
        st.error(
            "**退货预测降级**：未找到 `fashion_returns_master.csv`。"
            "请确认仓库根目录含该文件并已 Deploy 最新 `main`。"
        )
    else:
        feature_set_ui = st.radio(
            "特征集合（理论对齐）",
            options=["pre_decision", "at_order", "basic"],
            index=0,
            horizontal=True,
            help="事前预警推荐 pre_decision；at_order 含尺码偏差等下单瞬间字段；basic 为无落差代理基线。",
        )
        # 重要：所有 tab 每次 rerun 都会执行；必须按钮触发，否则 Cloud 一打开就训练并超时崩溃
        if st.button("▶ 加载 / 训练模型", type="primary", key="train_rf_btn"):
            st.session_state["rf_train_requested"] = feature_set_ui
        want = st.session_state.get("rf_train_requested")
        if want:
            try:
                model_result = load_return_model_cached(str(want))
            except FileNotFoundError:
                st.info("提示：未找到 fashion_returns_master.csv，退货预测模块暂不可用。")
            except Exception as exc:  # 兜底：避免训练异常导致整页崩溃
                st.warning(f"模型训练失败：{exc}")
        else:
            st.info("点击上方按钮后再训练，避免云端一进页面就超时。")

    if model_result is not None:
        metrics = model_result.metrics
        cal = model_result.calibration or {}

        # ---------- 1) 核心指标 ----------
        st.subheader("1. 测试集模型指标")
        metric_columns = st.columns(6)
        metric_columns[0].metric("准确率 Accuracy", f"{metrics['accuracy']:.2%}")
        metric_columns[1].metric("精确率 Precision", f"{metrics['precision']:.2%}")
        metric_columns[2].metric("召回率 Recall", f"{metrics['recall']:.2%}")
        metric_columns[3].metric("F1 分数", f"{metrics['f1']:.2%}")
        metric_columns[4].metric("AUC", f"{metrics['auc']:.4f}")
        metric_columns[5].metric("Brier", f"{cal.get('brier', float('nan')):.4f}")

        st.caption(
            f"特征集 `{model_result.feature_set}` ｜ "
            f"原始特征 {len(model_result.feature_columns or [])} ｜ "
            f"F1 最优阈值 {model_result.decision_threshold:.2f} ｜ "
            f"分档低/高 {model_result.risk_band_low:.2f} / {model_result.risk_band_high:.2f} ｜ "
            f"ECE {cal.get('ece', float('nan')):.4f} ｜ "
            f"训练 {model_result.train_size:,} / 测试 {model_result.test_size:,}"
        )

        if model_result.construct_importance is not None:
            with st.expander("构念 / 决策时点重要性份额"):
                st.dataframe(
                    model_result.construct_importance,
                    use_container_width=True,
                )

        # ---------- 2) 混淆矩阵与 ROC 曲线 ----------
        st.subheader("2. 混淆矩阵与 ROC 曲线")
        cm_column, roc_column = st.columns(2)

        with cm_column:
            fig_cm = plot_confusion_matrix(model_result.confusion)
            st.pyplot(fig_cm)
            plt.close(fig_cm)
            tn, fp, fn, tp = model_result.confusion.ravel()
            st.caption(
                f"正确识别退货 {tp} 笔，漏报 {fn} 笔，误报 {fp} 笔，"
                f"正确识别未退货 {tn} 笔。"
            )

        with roc_column:
            fig_roc = plot_roc_curve(
                model_result.y_test,
                model_result.y_proba,
                metrics["auc"],
            )
            st.pyplot(fig_roc)
            plt.close(fig_roc)
            st.caption("曲线越靠近左上角，模型区分“会退货 / 不会退货”的能力越强。")

        # ---------- 3) 特征重要性 ----------
        st.subheader("3. 特征重要性")
        fig_importance = plot_feature_importance(model_result.importance_df, top_n=15)
        st.pyplot(fig_importance)
        plt.close(fig_importance)

        with st.expander("查看特征重要性明细（Top 20）"):
            importance_table = model_result.importance_df.head(20)[
                ["feature_cn", "importance"]
            ].rename(columns={"feature_cn": "特征", "importance": "重要性"})
            st.dataframe(importance_table, use_container_width=True)

        # ---------- 4) 业务结论 ----------
        st.subheader("4. 业务结论")
        st.markdown(
            "\n".join(
                f"- {conclusion}"
                for conclusion in business_conclusions(model_result)
            )
        )

        # ---------- 5) 单笔订单退货风险速查（预测函数演示） ----------
        st.subheader("5. 单笔订单退货风险速查")
        st.caption(
            "下面的表单只填写关键字段，其余特征自动用训练集典型值补全，"
            "预测结果来自 `return_model.predict_return_risk()`。"
        )

        category_options = sorted(model_result.data["category"].astype(str).unique())
        fit_options = sorted(model_result.data["fit_type"].astype(str).unique())

        with st.form("return_risk_form"):
            col_left, col_middle, col_right = st.columns(3)

            with col_left:
                category_input = st.selectbox(
                    "商品品类（服装/时尚）",
                    category_options,
                    format_func=category_label,
                )
                fit_input = st.selectbox("版型", fit_options)
                price_input = st.slider(
                    "价格（美元）", 0, 500,
                    int(model_result.defaults["price_usd"]), 5,
                )

            with col_middle:
                # 尺码偏差属 AT_CHECKOUT；事前-only 模型下仍可填，但不进入该模型特征
                size_mismatch_input = st.selectbox(
                    "尺码偏差（码，下单瞬间）", [0, 1, 2, 3]
                )
                multiple_sizes_input = st.checkbox("一次购买多个尺码", value=False)
                prior_rate_input = st.slider(
                    "历史退货率", 0.0, 1.0,
                    float(model_result.defaults["customer_prior_return_rate"]), 0.01,
                )

            with col_right:
                rating_input = st.slider(
                    "商品平均评分", 1.0, 5.0,
                    float(model_result.defaults["avg_review_rating"]), 0.1,
                )
                free_return_input = st.checkbox("退货包邮", value=True)
                st.write("")
                submitted = st.form_submit_button("开始预测")

        if submitted:
            # 以训练集典型值为底稿，覆盖表单里用户填写的字段
            order = dict(model_result.defaults)
            order.update(
                {
                    "category": category_input,
                    "fit_type": fit_input,
                    "price_usd": float(price_input),
                    "size_mismatch": int(size_mismatch_input),
                    "ordered_multiple_sizes": int(multiple_sizes_input),
                    "customer_prior_return_rate": float(prior_rate_input),
                    "avg_review_rating": float(rating_input),
                    "return_shipping_free": int(free_return_input),
                }
            )

            prediction = predict_return_risk(model_result, order).iloc[0]
            probability = prediction["return_probability"]

            result_column, advice_column = st.columns([1, 3])
            result_column.metric("退货概率", f"{probability:.1%}")
            with advice_column:
                st.markdown(
                    f"**风险等级：{prediction['risk_level']}**\n\n"
                    f"{prediction['advice']}"
                )

            st.progress(float(probability))
            st.caption(
                f"风险分级由测试集 F1 最优阈值导出："
                f"<{model_result.risk_band_low:.0%} 低风险；"
                f"{model_result.risk_band_low:.0%}–{model_result.risk_band_high:.0%} 中风险；"
                f"≥{model_result.risk_band_high:.0%} 高风险"
                f"（当前特征集 `{model_result.feature_set}`）。"
            )

# ===========================================================================
# 标签页四：理论 → 假设 → 证据（验收链上屏）
# ===========================================================================
with tab_theory:
    st.header("理论验收：构念同构 · 假设 · 决策时点")
    st.caption(
        "两阶段共享「感知风险 / 期望落差」，**不**把匿名行为品类硬贴到服装细类。"
        "明细由离线脚本写入 `outputs/tables/`。"
    )

    hyp_path = TABLES_DIR / "hypothesis_tests_summary.md"
    upgrade_path = TABLES_DIR / "theory_tech_upgrade_acceptance.md"
    timing_metrics = TABLES_DIR / "decision_timing_model_metrics.csv"
    construct_csv = TABLES_DIR / "construct_importance_summary.csv"
    thr_csv = TABLES_DIR / "risk_threshold_calibration.csv"
    h3_csv = TABLES_DIR / "h3_proxy_association.csv"

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("H1–H3 摘要")
        if hyp_path.exists():
            st.markdown(hyp_path.read_text(encoding="utf-8"))
        else:
            st.info("尚未生成 hypothesis_tests_summary.md，请运行 scripts/02_test_hypotheses.py")
    with col_b:
        st.subheader("决策时点升级验收")
        if upgrade_path.exists():
            st.markdown(upgrade_path.read_text(encoding="utf-8"))
        else:
            st.info("尚未生成 theory_tech_upgrade_acceptance.md，请运行 scripts/15_theory_tech_upgrade.py")

    st.subheader("模型对照表")
    if timing_metrics.exists():
        st.dataframe(pd.read_csv(timing_metrics), use_container_width=True)
    if construct_csv.exists():
        st.subheader("构念 / 时点重要性")
        st.dataframe(pd.read_csv(construct_csv), use_container_width=True)
    if thr_csv.exists():
        st.subheader("风险阈值校准")
        st.dataframe(pd.read_csv(thr_csv), use_container_width=True)
    if h3_csv.exists():
        with st.expander("H3 代理明细（含 FDR）"):
            st.dataframe(pd.read_csv(h3_csv), use_container_width=True)

