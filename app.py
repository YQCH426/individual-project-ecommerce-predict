from pathlib import Path
import json

import streamlit as st
import pandas as pd
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import jieba
from openai import OpenAI

# 新增：天池用户行为转化漏斗（DuckDB 扫描 + Plotly 绘图）
from behavior_funnel import build_behavior_funnel, compute_conversion_rates

# 新增：随机森林退货预测（训练、评估、预测、业务结论）
from return_model import (
    business_conclusions,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curve,
    predict_return_risk,
    train_return_model,
)

# AI 导购：结构化证据 + 固定 JSON（事前预警 / 事后归因）+ 校验回退
from prompt_evidence import (
    SYSTEM_PROMPT,
    build_fallback_advice_json,
    build_structured_evidence,
    evidence_to_display_rows,
    format_structured_prompt,
    resolve_advice_payload,
)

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

st.set_page_config(page_title="电商消费避雷透视镜", page_icon="🛒", layout="wide")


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


@st.cache_resource(ttl=0, show_spinner=False)
def load_behavior_funnel_cached(random_state: int = 42):
    """
    缓存天池 UserBehavior 的 DuckDB 扫描漏斗结果。

    ttl=0：缓存立即过期；random_state 作为缓存键，配合“重新扫描”按钮强制再跑。
    """
    return build_behavior_funnel(random_state=random_state)


@st.cache_resource(ttl=0, show_spinner=False)
def load_return_model_cached():
    """
    缓存随机森林训练结果。

    按需求设置 ttl=0：缓存条目立即过期，每次页面 rerun 都会重新训练模型。
    若希望长期复用缓存，可改为 ttl=None。
    """
    return train_return_model()


st.title("🛒 电商消费避雷数据分析与 AI 可视化平台")
st.markdown("基于真实行为与售后数据，打破信息不对称。")

st.info(
    "**页面展示范围**\n\n"
    "- **退货侧**（避雷分析 / 退货预测）：聚焦 `fashion_returns_master.csv` 的**服装/时尚**细类"
    "（连衣裙/裙装、裤装、鞋靴等 10 类），**不含男装、美妆、数码**。\n"
    "- **行为侧**（宏观漏斗页）：`UserBehavior.csv` 仅有匿名数字 `category_id`（约 9,439 个），"
    "展示为**匿名品类宏观漏斗**；无中文品类名、**不与**退货侧服装细类强行对齐。"
)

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
tab_avoidance, tab_behavior, tab_model = st.tabs(
    ["🛒 电商避雷分析", "📊 匿名品类ID宏观漏斗", "🤖 退货预测建模"]
)

# ===========================================================================
# 标签页一：原有电商避雷分析
# 说明：以下模块一/二/三为原有代码，仅整体缩进放入标签页，业务逻辑保持不变。
# ===========================================================================
with tab_avoidance:
    st.caption(
        "**范围**：退货侧 · 服装/时尚细类归因。"
        "下方示意漏斗仅配合所选时尚品类展示，**不是**行为侧匿名品类宏观漏斗。"
    )

    # ================= 模块一：事前预警 =================
    st.header("1. 事前预警：高弃单率雷达")
    st.write(
        f"当前品类：**{category_cn}**"
        + (f"（`{category}`）" if category else "")
        + "。观察消费者的加购与最终购买转化情况。"
    )

    # 示意漏斗（时尚品类视角；非 UserBehavior 匿名 ID 拆分）
    funnel_data = dict(
        number=[1000, 600, 400, 200],
        stage=["浏览 (pv)", "加购 (cart)", "收藏 (fav)", "购买 (buy)"]
    )
    fig_funnel = px.funnel(
        funnel_data,
        x="number",
        y="stage",
        title=f"{category_cn} 购买转化漏斗（示意）",
    )
    st.plotly_chart(fig_funnel, use_container_width=True)

    # ================= 模块二：事后实锤 =================
    st.header("2. 事后实锤：退货原因高频词")
    st.write("基于服装/时尚退货数据统计，暴露尺码、版型、质量等问题（不含男装/美妆/数码）。")

    # 调用 returns_analysis.py 中的函数：读取 CSV -> 清洗 -> 英文原因转中文 -> 生成词云
    try:
        from returns_analysis import build_wordcloud_from_csv

        fig_wc, reason_freq, returns_df = build_wordcloud_from_csv()
        st.pyplot(fig_wc)

        with st.expander("查看退货原因频次明细"):
            freq_table = sorted(reason_freq.items(), key=lambda item: item[1], reverse=True)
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
        "已过滤过小样本；仅做全库浏览→加购→收藏→下单宏观统计。"
    )

    # 1) 扫描说明
    st.markdown(
        """
        **扫描说明**：天池电商用户行为数据集 `UserBehavior.csv` 体积约 **3.42GB**（上亿行），
        **不**用 pandas 全表载入。本页用 **DuckDB `read_csv` 流式扫描**，在引擎内按
        `behavior_type` 聚合后只取回 4 行汇总，完成**匿名品类 ID 宏观漏斗**统计与可视化。
        """
    )

    # 2) 重新扫描：清空缓存后全量再扫（全量模式下种子仅作兼容保留）
    if "behavior_random_state" not in st.session_state:
        st.session_state.behavior_random_state = 42

    resample_column, seed_column = st.columns([1, 4])
    if resample_column.button("🔄 重新扫描", use_container_width=True):
        st.session_state.behavior_random_state += 1
        load_behavior_funnel_cached.clear()
        st.rerun()
    seed_column.caption(
        f"引擎：DuckDB ｜ 缓存键种子：{st.session_state.behavior_random_state}"
        "（点击“重新扫描”将清空缓存并再扫 CSV）"
    )

    # 3) 加载提示：大文件 DuckDB 扫描可能较慢
    loading_placeholder = st.empty()
    with loading_placeholder.container():
        st.info("正在用 DuckDB 扫描 UserBehavior.csv（不载入 pandas），请稍候...")

    fig_behavior, behavior_meta = load_behavior_funnel_cached(
        st.session_state.behavior_random_state
    )
    loading_placeholder.empty()

    if fig_behavior is not None:
        # 4) 渲染 Plotly 漏斗图
        st.plotly_chart(fig_behavior, use_container_width=True)

        st.caption(
            f"引擎：{behavior_meta.get('engine', 'duckdb')} ｜ "
            f"扫描总行数：{behavior_meta['total_rows']:,} ｜ "
            f"聚合行数：{behavior_meta['sampled_rows']:,} ｜ "
            f"覆盖比例：{behavior_meta['sample_ratio']:.2%}"
        )

        # 5) 转化表格：浏览、加购、收藏、下单 的数量与转化率
        st.subheader("各阶段数量与转化率")
        conversion_df = compute_conversion_rates(behavior_meta["counts"])
        st.dataframe(conversion_df, use_container_width=True)

        # 6) 业务解读
        st.subheader("业务解读（宏观层，非中文品类拆分）")
        st.markdown(
            """
            - **浏览 → 加购流失极高**：绝大多数浏览用户停留在浏览阶段，加购转化率仅约 6%，
              说明大量流量尚未形成明确购买意向；此为匿名品类汇总结论，**不要**解读成某一中文服装类目。
            - **下单环节转化相对不错**：从收藏到下单的转化率约 70%，
              说明用户一旦产生明确意向，最终下单的意愿较强。
            - **收藏是重要中间环节**：加购 → 收藏转化约 52%，
              可通过收藏夹提醒、限时优惠等运营手段促成最终下单。
            - **与退货页的关系**：退货归因在服装/时尚细类上展开；本页宏观漏斗只提供行为侧背景，二者勿硬贴。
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

        - **范围**：退货侧 · 服装/时尚细类（`category` 英文码运行时读取）；**不含男装、美妆、数码**；与行为侧匿名宏观漏斗分离。
        - **特征**：品类、面料、版型、价格、尺码匹配度、历史退货率、评分、物流等下单前可获得的信息；
        - **防泄漏**：剔除 `return_reason`（与目标同源）与 `order_id`（无预测意义）；
        - **预处理**：类别特征 One-Hot 编码，数值特征原样保留，预处理与模型封装在同一个 Pipeline 中；
        - **划分**：按目标分层抽样，训练集 / 测试集 = 8 : 2；
        - **模型**：200 棵决策树的随机森林，`class_weight="balanced"` 提升退货订单的召回率。
        """
    )

    try:
        with st.spinner("正在训练随机森林模型（首次约需数秒）..."):
            model_result = load_return_model_cached()
    except FileNotFoundError:
        model_result = None
        st.info("提示：未找到 fashion_returns_master.csv，退货预测模块暂不可用。")
    except Exception as exc:  # 兜底：避免训练异常导致整页崩溃
        model_result = None
        st.warning(f"模型训练失败：{exc}")

    if model_result is not None:
        metrics = model_result.metrics

        # ---------- 1) 核心指标 ----------
        st.subheader("1. 测试集模型指标")
        metric_columns = st.columns(5)
        metric_columns[0].metric("准确率 Accuracy", f"{metrics['accuracy']:.2%}")
        metric_columns[1].metric("精确率 Precision", f"{metrics['precision']:.2%}")
        metric_columns[2].metric("召回率 Recall", f"{metrics['recall']:.2%}")
        metric_columns[3].metric("F1 分数", f"{metrics['f1']:.2%}")
        metric_columns[4].metric("AUC", f"{metrics['auc']:.4f}")

        st.caption(
            f"训练集 {model_result.train_size:,} 条 ｜ "
            f"测试集 {model_result.test_size:,} 条 ｜ "
            f"特征 {len(model_result.importance_df['feature_clean'].unique())} 个（编码后）"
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
                size_mismatch_input = st.selectbox("尺码偏差（码）", [0, 1, 2, 3])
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
            st.caption("风险分级规则：退货概率 < 35% 为低风险，35% ~ 60% 为中风险，≥ 60% 为高风险。")

