from pathlib import Path
import importlib
import json
import os
import sys

import streamlit as st

# 必须在任何其它 st.* 之前
st.set_page_config(page_title="电商消费避雷透视镜", page_icon="🛒", layout="wide")

import pandas as pd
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
describe_vs_overall = _prompt_evidence.describe_vs_overall
evidence_to_display_rows = _prompt_evidence.evidence_to_display_rows
format_structured_prompt = _prompt_evidence.format_structured_prompt
resolve_advice_payload = _prompt_evidence.resolve_advice_payload

_rees46 = _load_local("rees46_funnel")
rees46_funnel_csv_available = _rees46.funnel_csv_available
rees46_load_funnel_table = _rees46.load_funnel_table
rees46_load_meta = _rees46.load_meta
rees46_list_category_options = _rees46.list_category_options
rees46_get_category_row = _rees46.get_category_row
rees46_make_funnel_figure = _rees46.make_category_funnel_figure
rees46_plain_read = _rees46.plain_read
rees46_label_category = _rees46.label_category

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


st.title("🛒 电商消费避雷透视镜")

# ---------- 数据可用性（Cloud 无大 CSV 时自动降级） ----------
HAS_FASHION_CSV = FASHION_RETURNS_CSV.exists()
HAS_USER_BEHAVIOR_CSV = user_behavior_csv_available()
HAS_OFFLINE_FUNNEL = (TABLES_DIR / "stage1_sor_macro_funnel.csv").exists()
CLOUD_DEGRADED = (not HAS_USER_BEHAVIOR_CSV) or (not HAS_FASHION_CSV)
fashion_categories = load_fashion_category_options()

# 导览精简：默认一行；完整路径与边界进折叠 / 答辩模式
col_guide, col_mode = st.columns([4, 1])
with col_guide:
    st.caption("建议路径：**① 避雷** → **② 转化** → 需要时再看 **③④⑤**")
with col_mode:
    defense_mode = st.toggle(
        "答辩细节",
        value=False,
        help="关闭=只看结论与图；打开=数据边界、口径、校验等完整研究细节（内容不删，仅展开）。",
        key="defense_mode_toggle",
    )

with st.expander("怎么逛 · 数据边界（完整说明）", expanded=defense_mode):
    st.markdown(
        "- **①**：选服装品类 → 退货原因 + AI 避雷\n"
        "- **②**：天池**全站**宏观漏斗（与①品类无关）\n"
        "- **⑤**：外部可读品类漏斗演示（与①**不对齐**）\n"
        "- **退货侧**：`fashion_returns_master` 服装/时尚 10 细类；不含男装/美妆/数码\n"
        "- **行为侧**：匿名 `category_id`，不与服装细类硬对齐\n"
        "- **③ 预测**：表单自填，不依赖①的品类选择"
    )
    if CLOUD_DEGRADED:
        _deg_bits = []
        if HAS_FASHION_CSV:
            _deg_bits.append("退货/预测：**完整**")
        else:
            _deg_bits.append("退货/预测：**降级**（缺 fashion CSV）")
        if HAS_USER_BEHAVIOR_CSV:
            _deg_bits.append("行为漏斗：**完整**（DuckDB）")
        elif HAS_OFFLINE_FUNNEL:
            _deg_bits.append("行为漏斗：**Cloud 离线汇总**（与全量数字一致）")
        else:
            _deg_bits.append("行为漏斗：**不可用**")
        st.warning("运行环境：\n\n- " + "\n- ".join(_deg_bits))
if CLOUD_DEGRADED and not HAS_FASHION_CSV:
    st.warning("退货数据未加载，词云与预测暂不可用。")

# ================= 顶部标签页（人话命名；⑤ 为外部可读品类漏斗扩展） =================
tab_avoidance, tab_behavior, tab_model, tab_theory, tab_rees46 = st.tabs(
    [
        "① 避雷建议",
        "② 购买转化",
        "③ 退货风险预测",
        "④ 研究说明",
        "⑤ 扩展·按品类漏斗",
    ]
)

# ===========================================================================
# 标签页一：避雷建议（词云 + AI；漏斗只在②，避免重复）
# ===========================================================================
with tab_avoidance:
    if fashion_categories:
        category = st.selectbox(
            "服装 / 时尚细类",
            fashion_categories,
            format_func=category_label,
            key="avoidance_category",
            help="只影响本页词云与 AI；②③④不依赖这里。",
        )
        category_cn = category_label(category)
    else:
        category = None
        category_cn = "（未加载到退货品类）"
        st.warning("未找到 fashion_returns_master.csv，品类筛选暂不可用。")

    # ---------- ① 退货原因（访客第一眼：一句话 + 指标 + 图） ----------
    st.subheader(f"{category_cn} · 为什么容易退")
    evidence = build_structured_evidence(category)
    cat_ev = evidence.get("category_evidence") or {}
    overall_rr = (evidence.get("benchmarks") or {}).get("overall_return_rate")

    try:
        if not category:
            raise FileNotFoundError("未选择品类")
        reason_freq, n_rows = load_reason_freq_cached(str(category))
        ra = _load_local("returns_analysis")
        freq_sorted = sorted(
            reason_freq.items(), key=lambda item: item[1], reverse=True
        )

        if freq_sorted:
            top_reason, top_n = freq_sorted[0]
            reason_total = sum(v for _, v in freq_sorted) or 1
            top_share = top_n / reason_total
            st.success(
                f"**重点**：退货里最常见是 **「{top_reason}」**"
                f"（约 {top_share:.0%}）。优先核尺码表与买家秀。"
            )

        if cat_ev.get("return_rate") is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric(
                f"{category_cn} 退货率",
                f"{float(cat_ev['return_rate']):.1%}",
            )
            m2.metric(
                "全库平均",
                f"{float(overall_rr):.1%}" if overall_rr is not None else "—",
                help="fashion_returns_master 全部服装/时尚细类订单的平均退货率。",
            )
            if overall_rr is not None:
                delta_pp = (float(cat_ev["return_rate"]) - float(overall_rr)) * 100
                m3.metric(
                    "相对全库",
                    (
                        f"高 {delta_pp:.1f} 百分点"
                        if delta_pp >= 0
                        else f"低 {abs(delta_pp):.1f} 百分点"
                    ),
                )
            else:
                m3.metric("相对全库", "—")

        fig_wc = ra.make_wordcloud_figure(reason_freq)
        st.pyplot(fig_wc)
        plt.close(fig_wc)
        with st.expander("退货原因频次 · 相对全库解读", expanded=defense_mode):
            if cat_ev.get("return_rate") is not None:
                st.markdown(
                    "**相对全库**："
                    + (
                        cat_ev.get("vs_overall_plain")
                        or describe_vs_overall(
                            float(cat_ev["return_rate"]),
                            float(overall_rr) if overall_rr is not None else None,
                            subject=category_cn,
                        )
                    )
                )
            st.dataframe(
                pd.DataFrame(freq_sorted, columns=["退货原因", "出现次数"]),
                use_container_width=True,
            )
            st.caption(
                f"样本键：`{category}` · 服装/时尚 10 细类；"
                f"退货提及合计 {sum(v for _, v in freq_sorted):,} 次。"
            )
    except FileNotFoundError:
        st.info("未找到退货数据文件，跳过词云。")
    except Exception as e:
        st.warning(f"词云图生成失败：{e}")

    st.divider()

    # ---------- AI 避雷 ----------
    st.subheader("AI 避雷建议")

    evidence_df = evidence_to_display_rows(evidence)
    prompt = format_structured_prompt(evidence)

    with st.expander("数字对照（不用等 AI）", expanded=False):
        if cat_ev:
            st.markdown(
                f"- {cat_ev.get('vs_overall_plain') or '—'}\n"
                f"- 退货里期望落差（尺码/版型/色差等）约占 "
                f"**{float(cat_ev.get('gap_share_among_returns') or 0):.0%}**"
                "——多数是货与预期不符。\n"
                f"- Top 原因：{cat_ev.get('top_return_reasons') or '—'}"
            )
        else:
            st.caption("暂无品类汇总，请确认 fashion CSV / category_level_summary 已加载。")
        beh = evidence.get("behavior_macro_risk") or {}
        if beh.get("available"):
            abandon = beh.get("cart_abandon_rate")
            st.caption(
                "平台背景（与本页品类无关）："
                + (
                    f"加购后约 {float(abandon):.0%} 最终没买；"
                    if abandon is not None and pd.notna(abandon)
                    else ""
                )
                + "详见 ②。"
            )

    with st.expander("本条建议的证据表 / Prompt", expanded=defense_mode):
        st.dataframe(evidence_df, use_container_width=True, hide_index=True)
        st.markdown("**将发送给模型的 Prompt**")
        st.code(prompt, language="markdown")

    def _render_advice_result(result: dict, title: str) -> None:
        data = result.get("data") or {}
        st.markdown(f"**{title}**")
        mode = result.get("fallback_mode", "none")
        if defense_mode:
            if result.get("ok"):
                st.caption("格式校验：通过")
            elif mode == "soft_patch":
                st.warning("格式校验未完全通过，已软修补缺失字段。")
            else:
                st.error("格式校验失败，已启用失败回退模板（证据驱动）。")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**下单前风险**")
            st.info(data.get("pre_purchase_risk") or "（空）")
        with c2:
            st.markdown("**到手后常见落差**")
            st.warning(data.get("post_purchase_disconfirmation") or "（空）")
        st.markdown("**可执行建议**")
        for i, tip in enumerate(data.get("suggestion") or [], start=1):
            st.write(f"{i}. {tip}")
        if defense_mode:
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

    if st.button("生成避雷建议", type="primary"):
        with st.spinner("正在生成建议…"):
            try:
                api_key = st.secrets.get("DEEPSEEK_API_KEY", "")
            except Exception:
                api_key = ""

            if not api_key:
                if defense_mode:
                    st.error(
                        "未检测到 API Key：请在 Streamlit secrets 填入 DEEPSEEK_API_KEY。"
                    )
                result = {
                    "ok": False,
                    "used_fallback": True,
                    "fallback_mode": "hard_template",
                    "problems": ["无 API Key，使用失败回退模板"],
                    "data": build_fallback_advice_json(evidence),
                    "raw_preview": "",
                }
                _render_advice_result(result, "避雷建议（规则模板）")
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
                    title = "AI 避雷建议" if result.get("ok") else "AI 避雷建议（已校验/回退）"
                    _render_advice_result(result, title)
                except Exception as e:
                    st.error(f"调用 AI 接口失败：{e}")
                    result = resolve_advice_payload(None, evidence)
                    result["problems"] = [f"接口异常: {e}"] + list(
                        result.get("problems") or []
                    )
                    _render_advice_result(result, "避雷建议（接口失败 · 回退模板）")

# ===========================================================================
# 标签页二：购买转化（分析成果保留；文案访客化）
# ===========================================================================
with tab_behavior:
    st.header("平台整体：浏览 → 加购 → 收藏 → 购买")
    st.caption("全站宏观漏斗 · **不是**①里某个服装细类的专属数字")
    with st.expander("数据边界（完整说明）", expanded=defense_mode):
        st.markdown(
            "- 行为侧只有匿名数字 `category_id`（约九千个），无中文品类名。\n"
            "- **不与**退货侧连衣裙/裤装等细类硬对齐。\n"
            "- Cloud 无 3GB `UserBehavior.csv` 时，用已入库全量汇总表，数字与本地全扫一致。"
        )

    if "behavior_random_state" not in st.session_state:
        st.session_state.behavior_random_state = 42

    if not HAS_USER_BEHAVIOR_CSV:
        if defense_mode:
            st.caption("当前为 Cloud 离线汇总模式（`stage1_sor_macro_funnel.csv`）。")
        try:
            behavior_meta = load_offline_macro_funnel(TABLES_DIR)
            fig_behavior = make_behavior_funnel_figure(
                behavior_meta["counts"],
                title="用户行为转化漏斗（全量汇总）",
            )
        except Exception as exc:  # noqa: BLE001
            fig_behavior, behavior_meta = None, {"error": str(exc), "counts": {}}
    else:
        if defense_mode:
            st.markdown(
                "天池 `UserBehavior.csv` ≈ 3.42GB，用 **DuckDB** 流式聚合，只取回 4 行汇总。"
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
            st.info("正在汇总行为数据，请稍候...")
        fig_behavior, behavior_meta = load_behavior_funnel_cached(
            st.session_state.behavior_random_state
        )
        loading_placeholder.empty()

    if fig_behavior is not None:
        counts = behavior_meta.get("counts") or {}
        n_pv = int(counts.get("浏览", 0))
        n_cart = int(counts.get("加购", 0))
        n_buy = int(counts.get("下单", 0))
        pv_to_cart = (n_cart / n_pv) if n_pv else 0.0
        cart_to_buy = (n_buy / n_cart) if n_cart else 0.0
        cart_abandon = 1.0 - cart_to_buy if n_cart else 0.0

        st.success(
            f"**重点**：每 100 次浏览约 **{pv_to_cart * 100:.0f}** 次加购；"
            f"加购后约 **{cart_abandon * 100:.0f}%** 没买完"
            f"（加购→下单 {cart_to_buy:.0%}）。"
        )
        st.plotly_chart(fig_behavior, use_container_width=True)
        with st.expander("转化表 · 怎么读 · 引擎口径", expanded=defense_mode):
            conversion_df = compute_conversion_rates(behavior_meta["counts"])
            st.dataframe(conversion_df, use_container_width=True)
            st.markdown(
                f"- **浏览 → 加购 ≈ {pv_to_cart:.1%}**：大部分浏览不会进购物车。\n"
                f"- **加购 → 下单 ≈ {cart_to_buy:.1%}**（约 {cart_abandon:.0%} 弃单）："
                "对应「下单前感知风险 → 放弃购买」。\n"
                "- 退货原因回 **①**；两套数据不要硬贴成同一品类。"
            )
            engine = behavior_meta.get("engine", "duckdb")
            st.caption(
                f"引擎：{engine} ｜ "
                f"总行数：{int(behavior_meta.get('total_rows') or 0):,} ｜ "
                f"聚合行数：{int(behavior_meta.get('sampled_rows') or 0):,} ｜ "
                f"覆盖：{float(behavior_meta.get('sample_ratio') or 0):.0%}"
                + (" ｜ 已降级离线汇总" if behavior_meta.get("degraded") else "")
            )
    else:
        st.warning(f"用户行为漏斗生成失败：{behavior_meta.get('error')}")

# ===========================================================================
# 标签页三：退货风险预测（成果全保留；默认先人话 + 互动）
# ===========================================================================
with tab_model:
    st.header("退货风险预测")
    st.caption("先加载模型 → 玩风险速查 → 需要时再展开效果图与口径")
    with st.expander("建模口径（完整说明）", expanded=defense_mode):
        st.markdown(
            "- 数据：`fashion_returns_master.csv`；预测 `returned`；与行为漏斗分离。\n"
            "- 时点：`pre_decision`=浏览阶段；`at_order`=加下单瞬间尺码等；"
            "`return_reason` 永不入模。\n"
            "- 防泄漏：剔除 `return_reason` / `order_id`；分层 8:2；F1 最优阈值校准分档。"
        )

    model_result = None
    # 底层仍是 pre_decision / at_order / basic（与开题时点一致）；仅展示文案分访客/答辩
    _fs_labels_visitor = {
        "pre_decision": "下单前可得（推荐）",
        "at_order": "含下单瞬间尺码等",
        "basic": "基线（无落差代理）",
    }
    _fs_labels_defense = {
        "pre_decision": "pre_decision · 浏览/比较阶段（事前预警）",
        "at_order": "at_order · 下单瞬间全量（含尺码偏差等）",
        "basic": "basic · 无落差代理基线",
    }
    _fs_labels = _fs_labels_defense if defense_mode else _fs_labels_visitor
    if not HAS_FASHION_CSV:
        st.error(
            "未找到 `fashion_returns_master.csv`，本页暂不可用。"
            "请确认仓库根目录含该文件并已 Deploy 最新 `main`。"
        )
    else:
        feature_set_ui = st.radio(
            "特征集合（理论对齐）" if defense_mode else "用哪一类信息做预测",
            options=["pre_decision", "at_order", "basic"],
            index=0,
            horizontal=True,
            format_func=lambda x: _fs_labels.get(x, x),
            help=(
                "底层键不变：pre_decision / at_order / basic。"
                "与 return_model 决策时点白名单一致。"
            ),
        )
        if defense_mode:
            st.caption(
                "三个选项的**程序键名**仍是 `pre_decision` · `at_order` · `basic`"
                "（仅展示文案做人话翻译，模型与验收口径未改）。"
            )
        if st.button("▶ 加载模型", type="primary", key="train_rf_btn"):
            st.session_state["rf_train_requested"] = feature_set_ui
        want = st.session_state.get("rf_train_requested")
        if want:
            try:
                model_result = load_return_model_cached(str(want))
            except FileNotFoundError:
                st.info("未找到 fashion_returns_master.csv，退货预测暂不可用。")
            except Exception as exc:
                st.warning(f"模型训练失败：{exc}")
        else:
            st.caption("点一次「加载模型」即可；结果会缓存，不会每次切换页签都重训。")

    if model_result is not None:
        metrics = model_result.metrics
        cal = model_result.calibration or {}

        st.success(
            f"**模型摘要**：测试集准确率约 **{metrics['accuracy']:.0%}**，"
            f"AUC **{metrics['auc']:.3f}**，F1 **{metrics['f1']:.0%}**"
            f"（特征方案：{_fs_labels.get(model_result.feature_set, model_result.feature_set)}）。"
        )

        # ---------- 互动演示提前：访客先理解「能干什么」 ----------
        st.subheader("互动：单笔订单风险速查")
        with st.expander("表单怎么填（可选说明）", expanded=False):
            st.markdown(
                "- 演示用：未填字段用训练集典型值补全，不是真实账号。\n"
                "- 全库退货率约 28%；「历史退货率」滑到 0.5+ 通常会明显抬高风险。"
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
                f"风险分档：<{model_result.risk_band_low:.0%} 低 · "
                f"{model_result.risk_band_low:.0%}–{model_result.risk_band_high:.0%} 中 · "
                f"≥{model_result.risk_band_high:.0%} 高"
                + (
                    f"（F1 最优阈值，特征集 `{model_result.feature_set}`）"
                    if defense_mode
                    else ""
                )
            )

        st.divider()
        # 默认只留摘要指标；图与明细进折叠，答辩模式自动展开
        metric_columns = st.columns(4)
        metric_columns[0].metric("准确率", f"{metrics['accuracy']:.0%}")
        metric_columns[1].metric("AUC", f"{metrics['auc']:.3f}")
        metric_columns[2].metric("F1", f"{metrics['f1']:.0%}")
        metric_columns[3].metric("精确率", f"{metrics['precision']:.0%}")

        with st.expander("模型效果图 · 全量指标 · 特征重要性", expanded=defense_mode):
            st.caption(
                "准确率=判对比例；AUC=区分会退/不退（越近 1 越好）；"
                "特征重要性=哪些信息对预测最有用。"
            )
            more = st.columns(3)
            more[0].metric("召回率", f"{metrics['recall']:.2%}")
            more[1].metric("Brier", f"{cal.get('brier', float('nan')):.4f}")
            more[2].metric(
                "ECE",
                f"{cal.get('ece', float('nan')):.4f}",
            )
            st.caption(
                f"特征集 `{model_result.feature_set}` ｜ "
                f"原始特征 {len(model_result.feature_columns or [])} ｜ "
                f"F1 阈值 {model_result.decision_threshold:.2f} ｜ "
                f"分档 {model_result.risk_band_low:.2f}/{model_result.risk_band_high:.2f} ｜ "
                f"训练 {model_result.train_size:,} / 测试 {model_result.test_size:,}"
            )
            if model_result.construct_importance is not None:
                st.markdown("**构念 / 决策时点重要性份额**")
                st.dataframe(
                    model_result.construct_importance,
                    use_container_width=True,
                )
            cm_column, roc_column = st.columns(2)
            with cm_column:
                st.markdown("**混淆矩阵**")
                fig_cm = plot_confusion_matrix(model_result.confusion)
                st.pyplot(fig_cm)
                plt.close(fig_cm)
                tn, fp, fn, tp = model_result.confusion.ravel()
                st.caption(
                    f"正确识别退货 {tp} 笔，漏报 {fn} 笔，误报 {fp} 笔，"
                    f"正确识别未退货 {tn} 笔。"
                )
            with roc_column:
                st.markdown("**ROC 曲线**")
                fig_roc = plot_roc_curve(
                    model_result.y_test,
                    model_result.y_proba,
                    metrics["auc"],
                )
                st.pyplot(fig_roc)
                plt.close(fig_roc)
                st.caption("曲线越靠近左上角，区分能力越强。")
            st.markdown("**哪些因素最影响退货预测**")
            fig_importance = plot_feature_importance(
                model_result.importance_df, top_n=15
            )
            st.pyplot(fig_importance)
            plt.close(fig_importance)
            importance_table = model_result.importance_df.head(20)[
                ["feature_cn", "importance"]
            ].rename(columns={"feature_cn": "特征", "importance": "重要性"})
            st.dataframe(importance_table, use_container_width=True)

        st.subheader("业务结论")
        st.markdown(
            "\n".join(
                f"- {conclusion}"
                for conclusion in business_conclusions(model_result)
            )
        )

# ===========================================================================
# 标签页四：研究说明（H1–H3 与验收表全保留）
# ===========================================================================
with tab_theory:
    st.header("研究说明：假设 · 时点 · 证据")
    st.success(
        "**重点**：两阶段都在讲「感知风险 / 期望落差」；"
        "行为漏斗与服装退货是**两套数据**，不做硬贴品类。"
    )

    hyp_path = TABLES_DIR / "hypothesis_tests_summary.md"
    upgrade_path = TABLES_DIR / "theory_tech_upgrade_acceptance.md"
    timing_metrics = TABLES_DIR / "decision_timing_model_metrics.csv"
    construct_csv = TABLES_DIR / "construct_importance_summary.csv"
    thr_csv = TABLES_DIR / "risk_threshold_calibration.csv"
    h3_csv = TABLES_DIR / "h3_proxy_association.csv"

    with st.expander("假设检验 H1–H3（全文）", expanded=defense_mode):
        if hyp_path.exists():
            st.markdown(hyp_path.read_text(encoding="utf-8"))
        else:
            st.info(
                "尚未生成 hypothesis_tests_summary.md，请运行 scripts/02_test_hypotheses.py"
            )

    with st.expander("决策时点升级验收（全文）", expanded=defense_mode):
        if upgrade_path.exists():
            st.markdown(upgrade_path.read_text(encoding="utf-8"))
        else:
            st.info(
                "尚未生成 theory_tech_upgrade_acceptance.md，"
                "请运行 scripts/15_theory_tech_upgrade.py"
            )

    with st.expander("模型对照 · 构念重要性 · 阈值校准 · H3 明细", expanded=defense_mode):
        st.caption("明细来自 `outputs/tables/` 离线脚本产物。")
        if timing_metrics.exists():
            st.markdown("**决策时点模型指标**")
            st.dataframe(pd.read_csv(timing_metrics), use_container_width=True)
        else:
            st.caption("暂无 decision_timing_model_metrics.csv")
        if construct_csv.exists():
            st.markdown("**构念 / 时点重要性**")
            st.dataframe(pd.read_csv(construct_csv), use_container_width=True)
        if thr_csv.exists():
            st.markdown("**风险阈值校准**")
            st.dataframe(pd.read_csv(thr_csv), use_container_width=True)
        if h3_csv.exists():
            st.markdown("**H3 代理明细（含 FDR）**")
            st.dataframe(pd.read_csv(h3_csv), use_container_width=True)

    # ---------- 附录：跨品类对照（不进主模型） ----------
    appendix_csv = TABLES_DIR / "appendix_cross_vertical_returns.csv"
    appendix_md = TABLES_DIR / "appendix_cross_vertical_returns.md"
    st.subheader("附录：美妆 / 数码 / 男装对照")
    st.caption("行业对照 · **未**混进主模型；回答「为何服装总像尺码问题」")
    if appendix_csv.exists():
        _app_df = pd.read_csv(appendix_csv)
        show_cols = [
            c
            for c in [
                "vertical_cn",
                "return_rate_benchmark",
                "dominant_return_drivers",
                "ect_gap_plain_cn",
                "compared_to_fashion_project",
            ]
            if c in _app_df.columns
        ]
        st.dataframe(
            _app_df[show_cols].rename(
                columns={
                    "vertical_cn": "品类域",
                    "return_rate_benchmark": "退货率量级",
                    "dominant_return_drivers": "主导退货驱动",
                    "ect_gap_plain_cn": "期望落差（人话）",
                    "compared_to_fashion_project": "相对本项目",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    if appendix_md.exists():
        with st.expander("附录全文（口径 · 来源 · 报告写法）", expanded=False):
            st.markdown(appendix_md.read_text(encoding="utf-8"))

# ===========================================================================
# 标签页五：扩展 · REES46 可读品类漏斗（与①退货细类不对齐）
# ===========================================================================
with tab_rees46:
    st.header("扩展：按可读品类名看购买漏斗")
    st.caption("外部 REES46 · 演示「换品类漏斗会变」· **不能**与①退货细类键对齐")
    with st.expander("范围声明（完整）", expanded=defense_mode):
        st.markdown(
            "- 本页用外部 REES46 多品类行为样本（可读品类名，"
            "如「服装 · 连衣裙」「电子 · 智能手机」）。\n"
            "- **不是**天池 UserBehavior。\n"
            "- **不能**与①里的连衣裙/裤装退货细类键对齐。\n"
            "- 用途：演示换品类后漏斗数字如何变化。"
        )
    if not rees46_funnel_csv_available():
        st.error(
            "未找到 `outputs/tables/rees46_category_funnel.csv`。"
            "请运行 `python scripts/16_build_rees46_category_funnel.py --from-hf`。"
        )
    else:
        _r46 = rees46_load_funnel_table()
        _r46_meta = rees46_load_meta()
        _opts = rees46_list_category_options(_r46, prefer_apparel=True, min_view=50)
        # 下拉直接用中文项（避免 format_func / 旧 session 仍显示英文码）
        _label_to_code: dict[str, str] = {}
        _cn_opts: list[str] = []
        for _c in _opts:
            _lab = rees46_label_category(_c)
            if _lab in _label_to_code:
                _lab = f"{_lab}（{_c}）"
            _label_to_code[_lab] = _c
            _cn_opts.append(_lab)
        _default_cn = 0
        for prefer in (
            "apparel.dress",
            "apparel.jeans",
            "apparel",
            "electronics.smartphone",
            "electronics",
        ):
            hit = next(
                (i for i, lab in enumerate(_cn_opts) if _label_to_code[lab] == prefer),
                None,
            )
            if hit is not None:
                _default_cn = hit
                break
        _picked = st.selectbox(
            "选择可读品类（一级汇总或细类）",
            _cn_opts,
            index=_default_cn,
            key="rees46_category_cn",
            help="界面为中文；底层仍用 REES46 英文 category_code。",
        )
        code = _label_to_code[_picked]
        row = rees46_get_category_row(code, _r46)
        st.success("**重点**：" + rees46_plain_read(row))
        fig_r46 = rees46_make_funnel_figure(row)
        st.plotly_chart(fig_r46, use_container_width=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("浏览", f"{int(row['view']):,}")
        m2.metric("加购", f"{int(row['cart']):,}")
        m3.metric("购买", f"{int(row['purchase']):,}")
        v2p = row.get("view_to_purchase")
        m4.metric(
            "浏览→购买",
            f"{float(v2p):.2%}" if pd.notna(v2p) else "—",
        )
        with st.expander("本页数据口径 · 原始类目码", expanded=defense_mode):
            st.caption(f"原始类目码：`{code}`")
            st.markdown(
                f"- 来源：`{_r46_meta.get('source', 'REES46')}`\n"
                f"- 事件样本约 `{_r46_meta.get('n_events_raw', '—')}` 条"
                f"（`{_r46_meta.get('sample_note', '')}`）\n"
                f"- 有 `category_code` 的事件约 "
                f"`{_r46_meta.get('n_events_with_category_code', '—')}`；"
                f"品类数 `{_r46_meta.get('n_category_codes', '—')}`\n"
                "- 部分品类（尤其服装）在本样本中 **cart 很少、purchase 仍有**："
                "存在跳过购物车直接购买，解读加购转化时需谨慎。\n"
                "- 重建命令：`python scripts/16_build_rees46_category_funnel.py --from-hf`"
            )
            st.dataframe(
                _r46.sort_values("view", ascending=False).head(30),
                use_container_width=True,
                hide_index=True,
            )

