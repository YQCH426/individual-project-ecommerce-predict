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
parse_product_query = _prompt_evidence.parse_product_query
build_layered_readout = _prompt_evidence.build_layered_readout
category_note_conflict = _prompt_evidence.category_note_conflict
infer_category_from_text = _prompt_evidence.infer_category_from_text
premium_from_price = _prompt_evidence.premium_from_price
CATEGORY_BUYER_HINTS = _prompt_evidence.CATEGORY_BUYER_HINTS
FABRIC_CN = _prompt_evidence.FABRIC_CN
FIT_CN = _prompt_evidence.FIT_CN
LENGTH_CN = _prompt_evidence.LENGTH_CN
CONCERN_OPTIONS = _prompt_evidence.CONCERN_OPTIONS
PRICE_PREMIUM_CNY = _prompt_evidence.PRICE_PREMIUM_CNY
PRICE_MASS_CNY = _prompt_evidence.PRICE_MASS_CNY
price_bands_cny = _prompt_evidence.price_bands_cny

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


# ---------- 数据可用性（Cloud 无大 CSV 时自动降级） ----------
HAS_FASHION_CSV = FASHION_RETURNS_CSV.exists()
HAS_USER_BEHAVIOR_CSV = user_behavior_csv_available()
HAS_OFFLINE_FUNNEL = (TABLES_DIR / "stage1_sor_macro_funnel.csv").exists()
CLOUD_DEGRADED = (not HAS_USER_BEHAVIOR_CSV) or (not HAS_FASHION_CSV)
fashion_categories = load_fashion_category_options()

# 首页数字：从汇总表读真实合计（本公开表恰好 50000 行，不是页面凑整）
_hero_orders = "50,000"
_hero_rr = "28.1%"
_hero_auc = "0.69 → 0.83"
_cat_sum = TABLES_DIR / "category_level_summary.csv"
if _cat_sum.exists():
    try:
        _cs = pd.read_csv(_cat_sum)
        if {"n_orders", "n_returned"}.issubset(_cs.columns):
            _n_ord = int(_cs["n_orders"].sum())
            _n_ret = int(_cs["n_returned"].sum())
            if _n_ord > 0:
                _hero_orders = f"{_n_ord:,}"
                _hero_rr = f"{_n_ret / _n_ord * 100:.1f}%"
    except Exception:
        pass
_funnel_csv = TABLES_DIR / "stage1_sor_macro_funnel.csv"
_hero_abandon = "约 64%"
if _funnel_csv.exists():
    try:
        _fn = pd.read_csv(_funnel_csv)
        _buy = _fn.loc[_fn["stage_en"] == "buy", "abandon_vs_prev"]
        if not _buy.empty and pd.notna(_buy.iloc[0]):
            _hero_abandon = f"{float(_buy.iloc[0]):.0%}"
    except Exception:
        pass

st.markdown(
    """
<style>
.home-wrap {
  background: #F4F1F7;
  border: 1px solid #D9D0E3;
  border-radius: 10px;
  padding: 1.2rem 1.3rem 1.05rem 1.3rem;
  margin-bottom: 0.75rem;
  color: #2C2436;
}
.home-wrap .brand {
  font-size: 2.55rem !important;
  font-weight: 800 !important;
  line-height: 1.15 !important;
  margin: 0 0 0.45rem 0 !important;
  color: #3D2F4F !important;
  letter-spacing: 0.01em;
}
.home-wrap .tagline {
  font-size: 1.22rem;
  font-weight: 600;
  line-height: 1.35;
  color: #5B4A72;
  margin: 0 0 0.45rem 0;
}
.home-wrap .sub {
  font-size: 1.02rem;
  line-height: 1.55;
  color: #5A4E68;
  margin: 0;
  max-width: 48rem;
}
@media (max-width: 720px) {
  .home-wrap .brand { font-size: 2rem !important; }
  .home-wrap .tagline { font-size: 1.08rem; }
}
</style>
<div class="home-wrap">
  <div class="brand">电商消费避雷透视镜</div>
  <p class="tagline">付款前，先看清这类商品别人为什么退</p>
  <p class="sub">
    在①提出想买的商品，系统立刻给出结论：其他人为什么退货、避雷要点是什么。
    退货细账用服装订单；全站犹豫、跨品类漏斗是另外两套数，不要拼成一条因果。
  </p>
</div>
""",
    unsafe_allow_html=True,
)

m1, m2, m3 = st.columns(3)
m1.metric("服装订单（退货主数据）", _hero_orders)
m2.metric("主数据退货率", _hero_rr)
m3.metric("加上尺码/评价后 AUC", _hero_auc)
st.caption(
    f"订单数来自 `fashion_returns_master` 合计（本公开表正好 {_hero_orders} 行，不是页面凑整）；"
    f"退货率 = 退货单 / 订单。AUC 对照见③。"
)

c_guide, c_mode = st.columns([4, 1.2])
with c_guide:
    st.markdown(
        f"**怎么逛**  "
        f"① 先说想买什么，拿退货结论和避雷要点 → "
        f"② 全站加购后约 {_hero_abandon} 没买完 → "
        f"③ 估这笔单会不会退 → "
        f"④ 男装/美妆/数码对照 → "
        f"⑤ 换品类看购买过程"
    )
with c_mode:
    defense_mode = st.toggle(
        "研究细节",
        value=False,
        help="关闭=给大众看的版本；打开=数据从哪来、能不能对上、指标怎么算。",
        key="defense_mode_toggle",
    )

with st.expander("三套数据各答什么（完整说明）", expanded=False):
    st.markdown(
        "- **① 结论**：选品类 + 勾选材质/版型/档次 → 分层给退货基线、属性切片与表外清单（品牌无专属率）。\n"
        "- **② 犹豫**：天池全站行为，没有商品名，不能说成某个细类的弃购率。\n"
        "- **⑤ 换品类**：另一套公开数据；服装细类加购多为 0，不能解释①的退货。\n"
        "- **④ 附录**：男装 / 美妆 / 数码是行业对照，**没有**混进预测模型。"
    )

if defense_mode:
    with st.expander("数据范围与运行环境（答辩说明）", expanded=True):
        st.markdown(
            "- **退货侧**（词云 / AI）：`fashion_returns_master.csv` 服装/时尚 10 细类；"
            "**不含**男装、美妆、数码。品类选择**仅在①页**。\n"
            "- **行为侧**（购买转化页）：匿名 `category_id` 宏观漏斗，**不与**服装细类硬对齐。\n"
            "- **③ 预测**用表单自填特征，不依赖①的品类选择。"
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
elif CLOUD_DEGRADED and not HAS_FASHION_CSV:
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
# 标签页一：用户提出想买什么 → 系统给退货结论 + 避雷要点
# ===========================================================================
with tab_avoidance:
    st.subheader("① 你想买什么？")
    st.caption("选出品类后，下面立刻给出结论：别人为什么退、你该避什么。")
    if fashion_categories:
        category = st.selectbox(
            "我想买…",
            fashion_categories,
            format_func=category_label,
            key="avoidance_category",
            help="换品类后，结论和避雷要点会更新。",
        )
        category_cn = category_label(category)
    else:
        category = None
        category_cn = "（未加载到退货品类）"
        st.warning("未找到 fashion_returns_master.csv，品类筛选暂不可用。")

    evidence = build_structured_evidence(category)
    cat_ev = evidence.get("category_evidence") or {}
    overall_rr = (evidence.get("benchmarks") or {}).get("overall_return_rate")
    buyer_hint = CATEGORY_BUYER_HINTS.get(
        str(category or ""),
        "对照尺码表、同身材晒图与「偏大/偏小」评价。",
    )

    try:
        if not category:
            raise FileNotFoundError("未选择品类")
        reason_freq, n_rows = load_reason_freq_cached(str(category))
        ra = _load_local("returns_analysis")
        freq_sorted = sorted(
            reason_freq.items(), key=lambda item: item[1], reverse=True
        )
        top_reason, top_n = (freq_sorted[0] if freq_sorted else ("—", 0))
        reason_total = sum(v for _, v in freq_sorted) or 1
        top_share = top_n / reason_total if freq_sorted else 0.0
        gap_share = float(cat_ev.get("gap_share_among_returns") or 0)
        vs_plain = cat_ev.get("vs_overall_plain") or describe_vs_overall(
            float(cat_ev["return_rate"]) if cat_ev.get("return_rate") is not None else None,
            float(overall_rr) if overall_rr is not None else None,
            subject=category_cn,
        )

        # ---------- 结论：付款前先看清别人为什么退 ----------
        st.markdown(f"### 结论：付款前，先看清「{category_cn}」别人为什么退")
        st.success(
            f"**其他人为什么退货**：在 **{category_cn}** 的退货里，最常见是 **「{top_reason}」**"
            f"（约占 {top_share:.0%}）。"
            + (
                f"退货率约 **{float(cat_ev['return_rate']):.1%}**"
                if cat_ev.get("return_rate") is not None
                else ""
            )
            + (
                f"（全库平均约 {float(overall_rr):.1%}）。"
                if overall_rr is not None
                else "。"
            )
            + f" {vs_plain}"
        )
        st.warning(
            f"**避雷要点**：{buyer_hint} "
            f"退货里约 **{gap_share:.0%}** 是到手和买之前想的不一样"
            "（尺码偏大或偏小、版型、颜色或质量），不是单纯改主意。"
        )

        if cat_ev.get("return_rate") is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric(
                f"{category_cn} 退货率",
                f"{float(cat_ev['return_rate']):.1%}",
            )
            m2.metric(
                "全库平均（对照）",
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

        st.subheader("退货原因长什么样")
        fig_wc = ra.make_wordcloud_figure(reason_freq)
        st.pyplot(fig_wc)
        plt.close(fig_wc)
        with st.expander("退货原因频次明细", expanded=defense_mode):
            st.dataframe(
                pd.DataFrame(freq_sorted, columns=["退货原因", "出现次数"]),
                use_container_width=True,
            )
            if defense_mode:
                st.caption(
                    f"样本键：`{category}` · 服装/时尚 10 细类；无独立男装/美妆/数码类目。"
                    f"退货提及合计 {reason_total:,} 次。"
                )
    except FileNotFoundError:
        st.info("未找到退货数据文件，跳过词云。")
    except Exception as e:
        st.warning(f"词云图生成失败：{e}")

    st.divider()

    # ---------- AI：结构化属性为主 → 其他人为什么退货 + 避雷要点 ----------
    st.subheader("AI 生成避雷建议")
    st.markdown(
        "按**品类 + 属性**避雷（不是全网品牌百科）。"
        "AI 品类默认同步上方「我想买」，可单独改；备注若写出别的细类会提示冲突。\n\n"
        "系统分层给出：**①品类基线 · ②属性切片 · ③表外清单**。"
    )

    # AI 区独立品类：页顶品类变化时同步；用户手动改过后仍可被「一键切换」覆盖
    if fashion_categories:
        if "ai_advice_category" not in st.session_state:
            st.session_state.ai_advice_category = category
        if st.session_state.get("ai_cat_synced_from") != category:
            st.session_state.ai_cat_synced_from = category
            st.session_state.ai_advice_category = category
        ai_category = st.selectbox(
            "本条 AI 建议使用的品类",
            fashion_categories,
            format_func=category_label,
            key="ai_advice_category",
            help="默认同步上方「我想买」；与词云区可分开，避免改 AI 品类误动整页结论。",
        )
    else:
        ai_category = category
    ai_category_cn = category_label(ai_category) if ai_category else category_cn

    with st.expander(
        "可选备注（品牌 / 系列 / 细类词，非必填）",
        expanded=bool((st.session_state.get("ai_product_query") or "").strip()),
    ):
        st.text_input(
            "备注商品名（可解析到细类与属性）",
            key="ai_product_query",
            placeholder="例如：羊毛修身针织衫 / 亚麻长款连衣裙",
            help="可写细类词（如内衣、连衣裙）与材质/版型；品牌名仅作档次代理，不当成品类。",
        )
    _pq = (st.session_state.get("ai_product_query") or "").strip()
    _parsed = parse_product_query(_pq)
    if st.session_state.get("ai_query_synced") != _pq:
        st.session_state.ai_query_synced = _pq
        if _parsed.get("fabric"):
            st.session_state.ai_fabric = _parsed["fabric"]
        if _parsed.get("fit_type"):
            st.session_state.ai_fit = _parsed["fit_type"]
        if _parsed.get("is_premium") is not None:
            st.session_state.ai_premium = str(int(_parsed["is_premium"]))
        if _parsed.get("length_hint"):
            st.session_state.ai_length = _parsed["length_hint"]

    _inferred_cat = _parsed.get("inferred_category")
    _cat_conflict = category_note_conflict(ai_category, _inferred_cat)
    if _cat_conflict.get("conflict"):
        st.warning(_cat_conflict["message"])
        _inf = _cat_conflict.get("inferred")
        _inf_cn = category_label(str(_inf)) if _inf else ""
        if _inf and st.button(
            f"改用「{_inf_cn}」数据生成",
            key="ai_switch_inferred_category",
            type="primary",
        ):
            st.session_state.ai_advice_category = _inf
            # 避免立刻被页顶同步刷回：标记已按备注对齐
            st.session_state.ai_cat_synced_from = category
            st.rerun()
    elif _inferred_cat and _inferred_cat == ai_category:
        st.caption(
            f"备注与 AI 品类一致：{ai_category_cn}（`{ai_category}`）。"
        )

    st.markdown("**勾选可统计属性（主路径）**")
    c_fab, c_fit, c_prem, c_len = st.columns(4)
    _fab_opts = [""] + sorted(FABRIC_CN.keys())
    _fit_opts = [""] + sorted(FIT_CN.keys())
    _prem_opts = ["", "1", "0"]
    _len_opts = [""] + sorted(LENGTH_CN.keys())

    def _fab_label(code: str) -> str:
        return "请选择材质" if not code else FABRIC_CN.get(code, code)

    def _fit_label(code: str) -> str:
        return "请选择版型" if not code else FIT_CN.get(code, code)

    def _prem_label(code: str) -> str:
        return {
            "": "请选择档次",
            "1": "精选/高价档（大牌代理）",
            "0": "普通价位档",
        }.get(code, code)

    def _len_label(code: str) -> str:
        return "长短不限（无退货率）" if not code else LENGTH_CN.get(code, code)

    with c_fab:
        fabric_sel = st.selectbox(
            "材质",
            _fab_opts,
            format_func=_fab_label,
            key="ai_fabric",
        )
    with c_fit:
        fit_sel = st.selectbox(
            "版型",
            _fit_opts,
            format_func=_fit_label,
            key="ai_fit",
        )
    with c_prem:
        prem_sel = st.selectbox(
            "品牌档次",
            _prem_opts,
            format_func=_prem_label,
            key="ai_premium",
            help=(
                "无品牌字段时可用品牌代理；也可下方按「当前 AI 品类」人民币价带分档。"
            ),
        )
    with c_len:
        len_sel = st.selectbox(
            "长短",
            _len_opts,
            format_func=_len_label,
            key="ai_length",
            help="表里没有衣长字段；长短只进入避雷核对提示。",
        )

    _mass_max_cny, _prem_min_cny = price_bands_cny(ai_category)
    price_cny = st.number_input(
        "商品标价（人民币，可选 · 按品类价带分档）",
        min_value=0.0,
        max_value=20000.0,
        step=10.0,
        key="ai_price_cny",
        help=(
            f"当前品类「{ai_category_cn}」：约 <¥{_mass_max_cny:.0f} 普通，"
            f"≥¥{_prem_min_cny:.0f} 精选；中间带需手选。"
            "不同品类阈值不同（如 T 恤低于外套）。"
        ),
    )
    st.caption(
        f"「{ai_category_cn}」价带：普通 <¥{_mass_max_cny:.0f}，"
        f"精选 ≥¥{_prem_min_cny:.0f}（本品类校准）。"
    )
    _price_info = premium_from_price(
        float(price_cny) if price_cny and price_cny > 0 else None,
        currency="CNY",
        category=ai_category,
    )
    # 档次优先级：手动选择 > 品牌/备注解析 > 标价代理
    _is_prem: int | None
    if prem_sel != "":
        _is_prem = int(prem_sel)
    elif _parsed.get("is_premium") is not None:
        _is_prem = int(_parsed["is_premium"])
    elif _price_info.get("is_premium") is not None:
        _is_prem = int(_price_info["is_premium"])
        if _price_info.get("note"):
            st.caption(_price_info["note"])
    else:
        _is_prem = None
        if _price_info.get("band") == "mid" and _price_info.get("note"):
            st.caption(_price_info["note"])

    concern_keys = st.multiselect(
        "我更担心（可选，进入避雷清单）",
        options=list(CONCERN_OPTIONS.keys()),
        format_func=lambda k: CONCERN_OPTIONS.get(k, k),
        key="ai_concerns",
    )

    _notes = list(_parsed.get("notes") or [])
    if (
        prem_sel == ""
        and _parsed.get("is_premium") is None
        and _price_info.get("note")
        and _price_info.get("is_premium") is not None
    ):
        _notes.append(_price_info["note"])

    _attrs = {
        "fabric": fabric_sel or None,
        "fit_type": fit_sel or None,
        "is_premium": _is_prem,
        "length_hint": len_sel or None,
        "brand_mention": _parsed.get("brand_mention"),
        "series_mention": _parsed.get("series_mention"),
        "inferred_category": _inferred_cat,
        "scenario_tips": list(_parsed.get("scenario_tips") or []),
        "concerns": list(concern_keys or []),
        "price_cny": float(price_cny) if price_cny and price_cny > 0 else None,
        "price_usd": (
            float(_price_info["price_usd"])
            if _price_info.get("price_usd") is not None
            else None
        ),
        "raw_query": _pq,
        "notes": _notes,
    }
    # 证据锚定 AI 品类（可与页顶词云品类不同）
    advice_evidence = build_structured_evidence(
        ai_category, product_query=_pq, attrs=_attrs
    )
    attr_ev = advice_evidence.get("attribute_evidence") or {}
    layered = build_layered_readout(advice_evidence)
    cov = layered.get("coverage") or {}

    st.caption(f"本条建议数字锚定：**{ai_category_cn}**（`{ai_category}`）。")
    if _cat_conflict.get("conflict"):
        st.caption(
            "品类冲突未切换前，生成结果仍按当前 AI 品类；"
            "请先点上方按钮或手动改「本条 AI 建议使用的品类」。"
        )
    if cov.get("warn"):
        st.warning(cov["warn"])
    elif attr_ev.get("notes"):
        st.caption("已映射：" + "；".join(attr_ev["notes"][:4]))
    if not cov.get("has_mappable"):
        st.info(
            "还没选材质 / 版型 / 品牌档次时，生成结果只会是**本品类整体**。"
            "也可到「③ 退货风险预测」用表单特征看单笔风险分。"
        )

    evidence_df = evidence_to_display_rows(advice_evidence)
    ai_cat_ev = advice_evidence.get("category_evidence") or {}
    prompt = format_structured_prompt(advice_evidence)
    _conflict_line = ""
    if _cat_conflict.get("conflict"):
        _conflict_line = (
            f"【品类冲突未切换】备注推断 `{_inferred_cat}`，"
            f"但本条仍锚定 `{ai_category}`；正文必须写明当前用的是"
            f"「{ai_category_cn}」数字，不要假装已是推断细类。\n"
        )
    prompt = (
        f"【用户备注商品】{_pq or '（未填备注，仅属性选择）'}\n"
        f"品类锚定（本条 AI）：{ai_category_cn}（`{ai_category}`）。\n"
        + _conflict_line
        + "请分层回答：①本品类基线；②有则引用属性切片；"
        "③品牌/系列/长短无专属统计时只给核对清单并明确声明。\n"
        "输出买家能懂的两块：（1）其他人为什么退货；"
        "（2）避雷要点（可执行核对）。\n"
        "仍必须遵守下方 JSON 字段名；"
        "把「其他人为什么退货」写进 post_purchase_disconfirmation，"
        "把「避雷要点」写进 suggestion（3条）与 pre_purchase_risk。\n\n"
        + prompt
    )

    with st.expander("数字对照（三层：基线 / 切片 / 表外清单）", expanded=True):
        l1 = layered.get("layer1") or {}
        st.markdown(f"**{l1.get('title', '① 本品类基线')}**（{ai_category_cn}）")
        if ai_cat_ev:
            st.markdown(
                f"- {l1.get('plain') or ai_cat_ev.get('vs_overall_plain') or '—'}\n"
                f"- 退货里约 "
                f"**{float(l1.get('gap_share') or ai_cat_ev.get('gap_share_among_returns') or 0):.0%}**"
                " 是「到手和买之前想的不一样」。\n"
                f"- Top 原因：{l1.get('top_return_reasons') or '—'}"
            )
        else:
            st.caption("暂无品类汇总。")

        l2 = layered.get("layer2") or {}
        st.markdown(f"**{l2.get('title', '② 属性切片')}**")
        items2 = l2.get("items") or []
        if items2:
            for sl in items2:
                st.markdown(
                    f"- {sl.get('label')}：{sl.get('vs_category_plain') or '—'}"
                    + (
                        f"；Top {sl.get('top_return_reasons')}"
                        if sl.get("top_return_reasons")
                        else ""
                    )
                )
        else:
            st.caption(l2.get("empty_note") or "暂无切片。")

        l3 = layered.get("layer3") or {}
        st.markdown(f"**{l3.get('title', '③ 表外清单')}**")
        items3 = l3.get("items") or []
        if items3:
            for bit in items3:
                st.markdown(f"- {bit}")
        else:
            st.caption(l3.get("empty_note") or "无。")

        beh = advice_evidence.get("behavior_macro_risk") or {}
        if beh.get("available"):
            abandon = beh.get("cart_abandon_rate")
            st.caption(
                "平台背景（与本品类无关）："
                + (
                    f"加购后约 {float(abandon):.0%} 最终没买——"
                    if abandon is not None and pd.notna(abandon)
                    else ""
                )
                + "详见「② 购买转化」。"
            )

    with st.expander("查看本条建议依据的证据表", expanded=defense_mode):
        st.dataframe(evidence_df, use_container_width=True, hide_index=True)
        if defense_mode:
            st.markdown("**将发送给模型的 Prompt**")
            st.code(prompt, language="markdown")

    def _pct_safe(x) -> str:
        try:
            if x is None or (isinstance(x, float) and pd.isna(x)):
                return "—"
            return f"{100.0 * float(x):.1f}%"
        except Exception:
            return "—"

    def _render_advice_result(result: dict, title: str) -> None:
        data = result.get("data") or {}
        st.markdown(f"**{title}**")
        if _pq:
            st.caption(f"备注商品：{_pq}")
        mode = result.get("fallback_mode", "none")
        if defense_mode:
            if result.get("ok"):
                st.caption("格式校验：通过")
            elif mode == "soft_patch":
                st.warning("格式校验未完全通过，已软修补缺失字段。")
            else:
                st.error("格式校验失败，已启用失败回退模板（证据驱动）。")

        if cov.get("warn"):
            st.caption("覆盖提示：" + str(cov["warn"]))

        st.markdown("**其他人为什么退货**")
        st.warning(data.get("post_purchase_disconfirmation") or "（空）")
        if data.get("pre_purchase_risk"):
            st.info("下单前还要注意：" + str(data.get("pre_purchase_risk")))

        with st.expander("分层读数摘要（基线 / 切片 / 表外）", expanded=False):
            st.markdown(
                f"- {l1.get('title')}：{l1.get('plain') or '—'}\n"
                f"- {l2.get('title')}："
                + (
                    "；".join(
                        f"{x.get('label')} {_pct_safe(x.get('return_rate'))}"
                        for x in items2
                    )
                    if items2
                    else (l2.get("empty_note") or "无")
                )
            )
            if items3:
                for bit in items3:
                    st.markdown(f"- {bit}")

        st.markdown("**避雷要点**")
        tips = data.get("suggestion") or []
        if tips:
            for i, tip in enumerate(tips, start=1):
                st.write(f"{i}. {tip}")
        else:
            st.write("（暂无）")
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
                        "coverage": cov,
                    }
                )
                st.code(json.dumps(data, ensure_ascii=False, indent=2), language="json")
                if result.get("raw_preview") and mode != "none":
                    st.caption("模型原始输出预览：")
                    st.code(result.get("raw_preview") or "", language="text")

    if not cov.get("has_mappable") and not _pq:
        st.caption("请至少选择一项材质/版型/档次，或填写备注后再生成。")

    if st.button("生成建议：其他人为什么退货 · 避雷要点", type="primary"):
        if not cov.get("has_mappable"):
            st.warning(
                "当前缺少可统计属性：将只输出品类整体 + 表外清单。"
                "建议先补选材质/版型/档次。"
            )
        with st.spinner("正在根据属性与备注生成建议…"):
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
                    "data": build_fallback_advice_json(advice_evidence),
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

                    result = resolve_advice_payload(raw, advice_evidence)
                    title = (
                        "AI 建议"
                        if result.get("ok")
                        else "AI 建议（已校验/回退）"
                    )
                    _render_advice_result(result, title)
                except Exception as e:
                    st.error(f"调用 AI 接口失败：{e}")
                    result = resolve_advice_payload(None, advice_evidence)
                    result["problems"] = [f"接口异常: {e}"] + list(
                        result.get("problems") or []
                    )
                    _render_advice_result(result, "避雷建议（接口失败 · 回退模板）")

# ===========================================================================
# 标签页二：购买转化（分析成果保留；文案访客化）
# ===========================================================================
with tab_behavior:
    st.header("全站：看了多少，加购多少，最后买了多少")
    st.info(
        "**先看这个**：很多人把东西放进购物车后没买完。"
        "这是整个平台的数（天池行为数据的汇总），不是①里某件衣服自己的退货。"
    )
    if defense_mode:
        with st.expander("数据边界（答辩）", expanded=True):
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
            f"**这意味着什么**：每 100 次浏览大约只有 **{pv_to_cart * 100:.0f}** 次加购；"
            f"加购的人里大约 **{cart_abandon * 100:.0f}%** 最终没买完"
            f"（加购→下单约 {cart_to_buy:.0%}）。"
            "生活理解：购物车里堆着不结账很常见，不一定是「这个连衣裙」的问题——"
            "本页是全站匿名汇总。"
        )
        st.plotly_chart(fig_behavior, use_container_width=True)
        if defense_mode:
            engine = behavior_meta.get("engine", "duckdb")
            st.caption(
                f"引擎：{engine} ｜ "
                f"总行数：{int(behavior_meta.get('total_rows') or 0):,} ｜ "
                f"聚合行数：{int(behavior_meta.get('sampled_rows') or 0):,} ｜ "
                f"覆盖：{float(behavior_meta.get('sample_ratio') or 0):.0%}"
                + (" ｜ 已降级离线汇总" if behavior_meta.get("degraded") else "")
            )
        st.subheader("各阶段数量与转化率")
        conversion_df = compute_conversion_rates(behavior_meta["counts"])
        st.dataframe(conversion_df, use_container_width=True)
        st.subheader("怎么读这张图")
        st.markdown(
            f"""
            - **浏览 → 加购 ≈ {pv_to_cart:.1%}**：大部分浏览不会进购物车。
            - **加购 → 下单 ≈ {cart_to_buy:.1%}**（约 {cart_abandon:.0%} 弃单）：
              对应「下单前感知风险 → 放弃购买」。
            - 退货原因请回 **① 避雷建议**；本页只提供行为侧背景，两套数据不要硬贴成同一品类。
            """
        )
    else:
        st.warning(f"用户行为漏斗生成失败：{behavior_meta.get('error')}")

# ===========================================================================
# 标签页三：退货风险预测（成果全保留；默认先人话 + 互动）
# ===========================================================================
with tab_model:
    st.header("这笔单会不会退")
    st.info(
        "**先看这个**：用历史订单估一笔单会不会退。"
        "下面三种算法比的是排序能力（AUC）：逻辑回归和随机森林差不多；"
        "滑条演示用随机森林，是为了同时看哪些信息在起作用。"
    )
    _cmp_path = TABLES_DIR / "model_comparison_metrics.csv"
    if _cmp_path.exists():
        _cmp = pd.read_csv(_cmp_path)
        _name = {
            "interpretable_rule_baseline": "简单规则",
            "logistic_regression": "逻辑回归",
            "random_forest": "随机森林",
        }
        _cmp_show = _cmp.copy()
        _cmp_show["模型"] = _cmp_show["model"].map(_name).fillna(_cmp_show["model"])
        _keep = ["模型", "accuracy", "auc", "f1", "recall"]
        _cmp_show = _cmp_show[_keep].rename(
            columns={
                "accuracy": "准确率",
                "auc": "AUC（排序）",
                "f1": "F1",
                "recall": "召回（判成会退）",
            }
        )
        for _col in ("准确率", "AUC（排序）", "F1", "召回（判成会退）"):
            _cmp_show[_col] = _cmp_show[_col].map(lambda v: f"{float(v):.3f}")
        st.dataframe(_cmp_show, use_container_width=True, hide_index=True)
        st.caption(
            "同一划分、全部 22 个特征。"
            "逻辑回归 AUC 0.837，随机森林 0.834，排序打平；"
            "森林准确率更高（79.8% 对 76.3%），但更少把订单判成会退（召回 0.61 对 0.74）。"
            "去掉尺码、版型、评价这些信息后，两种模型都会明显变差，拉开差距的是特征，不是算法。"
            "下面按钮训练的是你选的那一套特征：默认「下单前可得」看不到下单瞬间的尺码偏差，分数会低于这张全特征表。"
        )
    if defense_mode:
        with st.expander("建模口径（答辩）", expanded=True):
            st.markdown(
                """
                - 数据：`fashion_returns_master.csv`；预测 `returned`；与行为漏斗分离。
                - 时点：`pre_decision`=浏览阶段；`at_order`=加下单瞬间尺码等；`return_reason` 永不入模。
                - 防泄漏：剔除 `return_reason` / `order_id`；分层 8:2；F1 最优阈值校准分档。
                """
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
            f"**当前这套随机森林**：准确率约 **{metrics['accuracy']:.0%}**，"
            f"AUC **{metrics['auc']:.3f}**，F1 **{metrics['f1']:.0%}**"
            f"（{_fs_labels.get(model_result.feature_set, model_result.feature_set)}）。"
            "全特征上它没有明显强过逻辑回归，对照见上方。"
        )

        # ---------- 互动演示提前：访客先理解「能干什么」 ----------
        st.subheader("互动：单笔订单风险速查")
        st.caption(
            "这是演示：拖动滑条看风险怎么变。"
            "没填的字段会用训练集典型值补全；不是你的真实账号数据。"
            "参照：本数据全库退货率大约 28%；「历史退货率」滑到 0.5+ 通常会明显抬高风险。"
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
                # 尺码偏差、一次买多码属于下单瞬间；下单前 / 基线模型不使用
                _uses_checkout = model_result.feature_set == "at_order"
                size_mismatch_input = st.selectbox(
                    "尺码偏差（码，下单瞬间）"
                    if _uses_checkout
                    else "尺码偏差（这套预测用不上）",
                    [0, 1, 2, 3],
                    disabled=not _uses_checkout,
                )
                if not _uses_checkout:
                    st.caption(
                        "当前是下单前（或基线）模型，还看不到尺码偏差。"
                        "要让它起作用，上面改选「含下单瞬间尺码等」再点加载模型。"
                    )
                multiple_sizes_input = st.checkbox(
                    "一次购买多个尺码"
                    if _uses_checkout
                    else "一次购买多个尺码（这套预测用不上）",
                    value=False,
                    disabled=not _uses_checkout,
                )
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
                    "size_mismatch": int(size_mismatch_input)
                    if model_result.feature_set == "at_order"
                    else int(model_result.defaults.get("size_mismatch", 0)),
                    "ordered_multiple_sizes": int(multiple_sizes_input)
                    if model_result.feature_set == "at_order"
                    else int(model_result.defaults.get("ordered_multiple_sizes", 0)),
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
            if model_result.feature_set != "at_order":
                st.caption("这次预测没有使用尺码偏差和「一次买多个尺码」。")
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
        st.subheader("模型效果与解释")
        st.caption(
            "准确率=判对比例；AUC=区分「会退/不退」的能力（越接近 1 越好）；"
            "特征重要性=哪些信息对预测最有用。"
        )

        metric_columns = st.columns(6)
        metric_columns[0].metric("准确率", f"{metrics['accuracy']:.2%}")
        metric_columns[1].metric("精确率", f"{metrics['precision']:.2%}")
        metric_columns[2].metric("召回率", f"{metrics['recall']:.2%}")
        metric_columns[3].metric("F1", f"{metrics['f1']:.2%}")
        metric_columns[4].metric("AUC", f"{metrics['auc']:.4f}")
        metric_columns[5].metric("Brier", f"{cal.get('brier', float('nan')):.4f}")

        if defense_mode:
            st.caption(
                f"特征集 `{model_result.feature_set}` ｜ "
                f"原始特征 {len(model_result.feature_columns or [])} ｜ "
                f"F1 阈值 {model_result.decision_threshold:.2f} ｜ "
                f"分档 {model_result.risk_band_low:.2f}/{model_result.risk_band_high:.2f} ｜ "
                f"ECE {cal.get('ece', float('nan')):.4f} ｜ "
                f"训练 {model_result.train_size:,} / 测试 {model_result.test_size:,}"
            )

        if model_result.construct_importance is not None:
            with st.expander("构念 / 决策时点重要性份额", expanded=defense_mode):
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
        fig_importance = plot_feature_importance(model_result.importance_df, top_n=15)
        st.pyplot(fig_importance)
        plt.close(fig_importance)
        with st.expander("特征重要性明细（Top 20）", expanded=defense_mode):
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
    st.header("三句话：下单前犹豫，到手对不上，两套数据不要拼成一条")
    st.info(
        "**先看这个**：下单前是犹豫要不要买（感知风险）；"
        "退货多半是到手和买之前想的不一样"
        "（期望落差：尺码偏大或偏小、版型、颜色、质量）。"
        "购物车数据和服装退货是两套数，不能说成同一个品类的因果。"
    )

    hyp_path = TABLES_DIR / "hypothesis_tests_summary.md"
    upgrade_path = TABLES_DIR / "theory_tech_upgrade_acceptance.md"
    timing_metrics = TABLES_DIR / "decision_timing_model_metrics.csv"
    construct_csv = TABLES_DIR / "construct_importance_summary.csv"
    thr_csv = TABLES_DIR / "risk_threshold_calibration.csv"
    h3_csv = TABLES_DIR / "h3_proxy_association.csv"

    st.markdown(
        "- **H1**：10 个服装品类上，落差占比和退货率同向，但占比都在九成左右，"
        "只能说规则过线，不能说已经证实「占比越高就越会退」。\n"
        "- **H2**：加上尺码、版型、评价这些信息后，预测明显变好"
        "（AUC 大约 0.69 → 0.83）。\n"
        "- **H3**：下单前看没看评论、尺码表，和后来退不退有关；多重比较校正后仍然成立。"
    )
    with st.expander("假设全文与验收明细", expanded=defense_mode):
        st.caption("给老师看口径时打开；默认不把全文铺在第一屏。")
        if hyp_path.exists():
            st.markdown(hyp_path.read_text(encoding="utf-8"))
        else:
            st.info("尚未生成 hypothesis_tests_summary.md，请运行 scripts/02_test_hypotheses.py")
        if upgrade_path.exists():
            st.markdown(upgrade_path.read_text(encoding="utf-8"))
        else:
            st.info(
                "尚未生成 theory_tech_upgrade_acceptance.md，"
                "请运行 scripts/15_theory_tech_upgrade.py"
            )

    st.subheader("换一套信息，预测差多少")
    if timing_metrics.exists():
        st.dataframe(pd.read_csv(timing_metrics), use_container_width=True)
    else:
        st.caption("暂无 decision_timing_model_metrics.csv")
    if construct_csv.exists():
        st.subheader("哪些信息对预测更有用")
        st.dataframe(pd.read_csv(construct_csv), use_container_width=True)
    if thr_csv.exists():
        st.subheader("风险高低怎么分档")
        st.dataframe(pd.read_csv(thr_csv), use_container_width=True)
    if h3_csv.exists():
        with st.expander("H3 代理明细（含 FDR）", expanded=defense_mode):
            st.dataframe(pd.read_csv(h3_csv), use_container_width=True)

    # ---------- 附录：跨品类对照（不进主模型） ----------
    appendix_csv = TABLES_DIR / "appendix_cross_vertical_returns.csv"
    appendix_md = TABLES_DIR / "appendix_cross_vertical_returns.md"
    st.subheader("美妆、数码、男装：对照一下，不放进模型")
    st.caption(
        "服装换来换去仍像尺码问题，是这个行业的常态。"
        "美妆多半是色号和功效，数码多半是功能和兼容，用来对照。"
        "下面是行业里常见的量和本项目实测，没有混进随机森林。"
    )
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
                    "ect_gap_plain_cn": "到手和预期差在哪",
                    "compared_to_fashion_project": "相对本项目",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    if appendix_md.exists():
        with st.expander("附录全文（口径 · 来源 · 报告写法）", expanded=False):
            st.markdown(appendix_md.read_text(encoding="utf-8"))

    # ---------- 附录：品牌/系列场景（不进主模型、不与主表伪对齐） ----------
    brand_csv = TABLES_DIR / "appendix_brand_external.csv"
    brand_md = TABLES_DIR / "appendix_brand_external.md"
    st.subheader("品牌 / 系列场景：只有代理，没有专属退货率")
    st.caption(
        "主表没有品牌和货号。提到具体品牌或系列时，系统最多映射到精选档/版型代理，"
        "再配场景核对清单——**不会**编造该品牌退货率。本附录不进预测模型。"
    )
    if brand_csv.exists():
        _bdf = pd.read_csv(brand_csv)
        _bshow = [
            c
            for c in [
                "scene_cn",
                "mapped_proxy",
                "checklist_plain",
                "compared_to_master",
            ]
            if c in _bdf.columns
        ]
        st.dataframe(
            _bdf[_bshow].rename(
                columns={
                    "scene_cn": "场景",
                    "mapped_proxy": "如何代理到主表",
                    "checklist_plain": "避雷核对",
                    "compared_to_master": "与主表关系",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    if brand_md.exists():
        with st.expander("品牌附录全文（边界 · 禁止写法）", expanded=False):
            st.markdown(brand_md.read_text(encoding="utf-8"))

# ===========================================================================
# 标签页五：扩展 · REES46 可读品类漏斗（与①退货细类不对齐）
# ===========================================================================
with tab_rees46:
    st.header("换一个能读懂的品类，看购买过程差在哪")
    st.info(
        "**先看这个**：换手机、裙子这些叫得出名字的品类，从浏览到购买的数字会变。"
        "这是另一套公开数据（REES46），不是天池购物车，也不能和①的退货对上。"
    )
    if not rees46_funnel_csv_available():
        st.error(
            "未找到 `outputs/tables/rees46_category_funnel.csv`。"
            "请运行 `python scripts/16_build_rees46_category_funnel.py --from-hf`。"
        )
    else:
        _r46 = rees46_load_funnel_table()
        _r46_meta = rees46_load_meta()
        _opts = rees46_list_category_options(_r46, prefer_apparel=False, min_view=50)
        _cart_of = {
            str(r.category_code): int(r.cart or 0) for r in _r46.itertuples()
        }
        _view_of = {
            str(r.category_code): int(r.view or 0) for r in _r46.itertuples()
        }
        # 加购为 0 的（芭蕾鞋、连衣裙、牛仔裤等）整批排到后面，避免下拉前几项全是 0。
        _opts = sorted(_opts, key=lambda c: (_cart_of.get(c, 0) == 0, -_view_of.get(c, 0)))
        _n_zero = sum(1 for c in _opts if _cart_of.get(c, 0) == 0)
        _apparel_details = [
            c
            for c in _opts
            if c.startswith("apparel.")
        ]
        _apparel_zero = sum(1 for c in _apparel_details if _cart_of.get(c, 0) == 0)
        st.caption(
            f"这份样本里，下拉的 {len(_opts)} 个品类有 **{_n_zero}** 个加购是 0。"
            f"服装细类 {len(_apparel_details)} 个里 **{_apparel_zero}** 个是 0"
            "（芭蕾鞋、连衣裙、牛仔裤都属于这一批），不是某一个品类没画出来。"
            "这些项标了「加购 0」，排在列表后面。"
        )
        # 下拉直接用中文项（避免 format_func / 旧 session 仍显示英文码）
        _label_to_code: dict[str, str] = {}
        _cn_opts: list[str] = []
        for _c in _opts:
            _lab = rees46_label_category(_c)
            if _cart_of.get(_c, 0) == 0:
                _lab = f"{_lab} · 加购 0"
            if _lab in _label_to_code:
                _lab = f"{_lab}（{_c}）"
            _label_to_code[_lab] = _c
            _cn_opts.append(_lab)
        # 默认用加购、购买都有的电子·智能手机。
        _default_cn = 0
        for prefer in (
            "electronics.smartphone",
            "electronics",
            "computers.notebook",
        ):
            hit = next(
                (i for i, lab in enumerate(_cn_opts) if _label_to_code[lab] == prefer),
                None,
            )
            if hit is not None:
                _default_cn = hit
                break
        _picked = st.selectbox(
            "选择可读品类（有加购的在前）",
            _cn_opts,
            index=_default_cn,
            key="rees46_category_cn_v3",
            help="标了「加购 0」的是这份样本没记下购物车，含多数服装细类。默认电子·智能手机三层都有数。",
        )
        code = _label_to_code[_picked]
        row = rees46_get_category_row(code, _r46)
        st.caption(f"原始类目码：`{code}`")
        if int(row.get("cart", 0) or 0) == 0:
            st.warning(
                f"**不是页面坏了。**「{rees46_label_category(code)}」在这份样本里加购是 0"
                + (
                    f"，购买仍有 {int(row.get('purchase', 0) or 0):,} 次，多半是跳过购物车直接下单。"
                    if int(row.get("purchase", 0) or 0) > 0
                    else "。"
                )
                + "芭蕾鞋、连衣裙、牛仔裤也是同一情况。想看完整的浏览→加购→购买，改选「电子 · 智能手机」。"
            )
        st.success("**这意味着什么**：" + rees46_plain_read(row))
        fig_r46 = rees46_make_funnel_figure(row)
        st.plotly_chart(fig_r46, use_container_width=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("浏览 view", f"{int(row['view']):,}")
        m2.metric("加购 cart", f"{int(row['cart']):,}")
        m3.metric("购买 purchase", f"{int(row['purchase']):,}")
        v2p = row.get("view_to_purchase")
        m4.metric(
            "浏览→购买",
            f"{float(v2p):.2%}" if pd.notna(v2p) else "—",
        )
        with st.expander("本页数据口径", expanded=defense_mode):
            st.markdown(
                f"- 来源：`{_r46_meta.get('source', 'REES46')}`\n"
                f"- 事件样本约 `{_r46_meta.get('n_events_raw', '—')}` 条"
                f"（`{_r46_meta.get('sample_note', '')}`）\n"
                f"- 有 `category_code` 的事件约 "
                f"`{_r46_meta.get('n_events_with_category_code', '—')}`；"
                f"品类数 `{_r46_meta.get('n_category_codes', '—')}`\n"
                "- 部分品类（尤其 apparel）在本样本中 **cart 很少、purchase 仍有**："
                "存在跳过购物车直接购买，解读加购转化时需谨慎。\n"
                "- 重建命令：`python scripts/16_build_rees46_category_funnel.py --from-hf`"
            )
            st.dataframe(
                _r46.sort_values("view", ascending=False).head(30),
                use_container_width=True,
                hide_index=True,
            )

