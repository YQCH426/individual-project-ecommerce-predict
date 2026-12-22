"""
双阶段消费风险理论评估（可复现）
====================================================================
事前弃单：S-O-R + 感知风险理论（Perceived Risk）
事后退货：ECT 期望确认理论（Expectation–Confirmation / 期望—绩效落差）

数据：
  - 事前宏观漏斗：UserBehavior / 已有 outputs/tables 汇总（匿名 category_id）
  - 事后退货：fashion_returns_master.csv（服装/时尚细类）

输出（outputs/tables/）：
  - theory_construct_mapping.csv
  - stage1_sor_macro_funnel.csv
  - stage1_perceived_risk_vs_return.csv
  - stage2_ect_gap_by_size_mismatch.csv
  - stage2_ect_gap_by_fit_fabric.csv
  - stage2_return_reason_cn.csv
  - stage2_ect_gap_score_bins.csv
  - dual_stage_model_summary.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "tables"
FASHION_CSV = ROOT / "fashion_returns_master.csv"
BEHAVIOR_DIST = OUT / "behavior_type_dist.csv"
CATEGORY_FUNNEL = OUT / "category_funnel.csv"

# 与 returns_analysis.py 保持一致
RETURN_REASON_CN = {
    "not_returned": "未退货",
    "size_too_large": "尺码偏大",
    "too_large": "尺码偏大",
    "size_too_small": "尺码偏小",
    "too_small": "尺码偏小",
    "poor_fit": "版型不合",
    "wrong_color": "颜色不符",
    "changed_mind": "改变主意",
    "quality_defect": "质量破损",
    "defective": "质量破损",
    "damaged": "商品破损",
}

# fashion_returns 精确 25 列（校验用）
EXPECTED_COLUMNS = [
    "order_id",
    "marketplace_region",
    "category",
    "fabric",
    "fit_type",
    "device",
    "price_usd",
    "discount_pct",
    "is_premium",
    "size_ordered",
    "size_usual",
    "size_mismatch",
    "ordered_multiple_sizes",
    "customer_prior_orders",
    "customer_prior_return_rate",
    "avg_review_rating",
    "num_reviews",
    "reviews_read",
    "size_chart_viewed",
    "model_shown",
    "is_gift",
    "days_to_delivery",
    "return_shipping_free",
    "return_reason",
    "returned",
]


def write_construct_mapping() -> pd.DataFrame:
    """理论构念 ↔ 现有字段映射表；显式标注共享构念。"""
    rows = [
        # ---- 共享构念（双阶段共用）----
        {
            "stage": "共享构念",
            "theory": "感知风险（贯穿 S-O-R ↔ ECT）",
            "construct": "感知风险_PerceivedRisk",
            "shared_construct": "感知风险",
            "fields": "price_usd; discount_pct; is_premium; return_shipping_free; customer_prior_return_rate; reviews_read; size_chart_viewed; model_shown; device",
            "role": (
                "共享：事前抬高弃单概率；事后若仍下单，高风险倾向/信息不足会放大落差与退货。"
                "财务风险+功能（合身）风险+信息缓释同属该构念。"
            ),
            "pre_manifestation": "弃单（未加购/加购未买）",
            "post_manifestation": "退货率上升（尤其高 prior_rr、未读评论/未看尺码表）",
            "data_source": "fashion_returns_master + UserBehavior 宏观漏斗",
        },
        {
            "stage": "共享构念",
            "theory": "期望落差（贯穿 感知风险预期 ↔ ECT 确认）",
            "construct": "期望落差_ExpectationGap",
            "shared_construct": "期望落差",
            "fields": "size_usual; size_ordered; size_mismatch; ordered_multiple_sizes; fit_type; fabric; avg_review_rating; return_reason(仅归因，不进预测特征)",
            "role": (
                "共享：事前表现为对合身/品质不确定（预期落差风险）；"
                "事后落实为期望—绩效落差（size_mismatch 等）驱动退货。"
            ),
            "pre_manifestation": "合身不确定→感知风险↑→弃单或囤码对冲",
            "post_manifestation": "mismatch/版型/色差/质量→未确认→returned=1",
            "data_source": "fashion_returns_master",
        },
        # ---- 阶段专属构念 ----
        {
            "stage": "事前弃单",
            "theory": "S-O-R",
            "construct": "Stimulus(S)_商品刺激",
            "shared_construct": "",
            "fields": "category; fabric; fit_type; price_usd; discount_pct; is_premium; avg_review_rating; num_reviews; model_shown",
            "role": "外部刺激：品类/面料/版型/价格/评价展示",
            "pre_manifestation": "进入漏斗的刺激输入",
            "post_manifestation": "",
            "data_source": "fashion_returns_master + UserBehavior",
        },
        {
            "stage": "事前弃单",
            "theory": "S-O-R / 感知风险",
            "construct": "Organism(O)_机体加工",
            "shared_construct": "感知风险",
            "fields": "reviews_read; size_chart_viewed; customer_prior_return_rate; device; return_shipping_free",
            "role": "感知风险在 O 端的操作化（信息搜寻与风险倾向）",
            "pre_manifestation": "风险判断与信息加工",
            "post_manifestation": "同字段可桥接预测 returned",
            "data_source": "fashion_returns_master",
        },
        {
            "stage": "事前弃单",
            "theory": "S-O-R",
            "construct": "Response(R)_行为反应",
            "shared_construct": "",
            "fields": "UserBehavior: pv/cart/fav/buy；弃单率≈1-buy/cart",
            "role": "反应：转化或弃单（匿名 category_id 宏观漏斗）",
            "pre_manifestation": "弃单 vs 下单",
            "post_manifestation": "",
            "data_source": "UserBehavior / behavior_type_dist / category_funnel",
        },
        {
            "stage": "事后退货",
            "theory": "ECT",
            "construct": "Expectation_期望",
            "shared_construct": "期望落差",
            "fields": "size_usual; fit_type; fabric; avg_review_rating; reviews_read; model_shown",
            "role": "ECT 期望端；与共享构念「期望落差」的期望一侧对应",
            "pre_manifestation": "形成预期（亦影响感知风险）",
            "post_manifestation": "作为确认比较的基准",
            "data_source": "fashion_returns_master",
        },
        {
            "stage": "事后退货",
            "theory": "ECT",
            "construct": "Performance_绩效与落差",
            "shared_construct": "期望落差",
            "fields": "size_ordered; size_mismatch; ordered_multiple_sizes; return_reason",
            "role": "ECT 绩效/落差端；size_mismatch 为共享构念核心代理",
            "pre_manifestation": "事前仅能以不确定形式存在",
            "post_manifestation": "落差显化为退货原因与 returned",
            "data_source": "fashion_returns_master",
        },
        {
            "stage": "事后退货",
            "theory": "ECT",
            "construct": "Confirmation→Satisfaction→Behavior",
            "shared_construct": "",
            "fields": "returned; return_reason",
            "role": "落差未确认→不满→退货；return_reason 与 returned 同源，建模须剔除前者",
            "pre_manifestation": "",
            "post_manifestation": "returned=1",
            "data_source": "fashion_returns_master",
        },
    ]
    mapping = pd.DataFrame(rows)
    mapping.to_csv(OUT / "theory_construct_mapping.csv", index=False)

    # 单独一张「共享构念」速查表
    shared = pd.DataFrame(
        [
            {
                "shared_construct": "感知风险",
                "definition": "消费者对购买结果不确定性及负面后果的主观评估",
                "pre_stage_SOR": "O 端核心；抬高弃单（R=不买）",
                "post_stage_ECT": "高风险倾向/信息不足→更易出现期望落差与退货",
                "key_fields": "price_usd; return_shipping_free; customer_prior_return_rate; reviews_read; size_chart_viewed; model_shown",
                "NOT_label_leak": "不使用 return_reason / returned 作为事前特征",
            },
            {
                "shared_construct": "期望落差",
                "definition": "期望与感知绩效之间的差距（事前为不确定预期，事后为已实现落差）",
                "pre_stage_SOR": "合身/品质不确定→感知风险↑→弃单或多码对冲",
                "post_stage_ECT": "size_mismatch 等实现落差→未确认→退货",
                "key_fields": "size_mismatch; size_usual; size_ordered; ordered_multiple_sizes; fit_type; fabric",
                "NOT_label_leak": "return_reason 仅作文后归因，不进预测特征",
            },
        ]
    )
    shared.to_csv(OUT / "shared_constructs.csv", index=False)
    return mapping


def stage1_macro_funnel() -> pd.DataFrame:
    """S-O-R 反应端：匿名品类宏观漏斗与弃单率。"""
    if not BEHAVIOR_DIST.exists():
        raise FileNotFoundError(
            f"缺少 {BEHAVIOR_DIST}，请先运行 scripts/user_behavior_category_funnel.py"
        )

    dist = pd.read_csv(BEHAVIOR_DIST)
    counts = {str(r.behavior_type): int(r.cnt) for r in dist.itertuples()}
    pv = counts.get("pv", 0)
    cart = counts.get("cart", 0)
    fav = counts.get("fav", 0)
    buy = counts.get("buy", 0)

    rows = [
        {
            "stage_en": "pv",
            "stage_cn": "浏览",
            "count": pv,
            "vs_pv_rate": 1.0,
            "vs_prev_rate": np.nan,
            "abandon_vs_prev": np.nan,
            "theory_note": "S 刺激接触；宏观匿名品类汇总之起点",
        },
        {
            "stage_en": "cart",
            "stage_cn": "加购",
            "count": cart,
            "vs_pv_rate": cart / pv if pv else np.nan,
            "vs_prev_rate": cart / pv if pv else np.nan,
            "abandon_vs_prev": 1 - (cart / pv) if pv else np.nan,
            "theory_note": "O→R：浏览后弃单（未加购）= 感知风险/动机不足的反应",
        },
        {
            "stage_en": "fav",
            "stage_cn": "收藏",
            "count": fav,
            "vs_pv_rate": fav / pv if pv else np.nan,
            "vs_prev_rate": fav / cart if cart else np.nan,
            "abandon_vs_prev": 1 - (fav / cart) if cart else np.nan,
            "theory_note": "加购后犹豫/观望（按业务页约定序）",
        },
        {
            "stage_en": "buy",
            "stage_cn": "下单",
            "count": buy,
            "vs_pv_rate": buy / pv if pv else np.nan,
            "vs_prev_rate": buy / cart if cart else np.nan,
            "abandon_vs_prev": 1 - (buy / cart) if cart else np.nan,
            "theory_note": "核心事前弃单：加购未买；R=购买 vs 弃单",
        },
    ]
    funnel = pd.DataFrame(rows)

    if CATEGORY_FUNNEL.exists():
        cat = pd.read_csv(CATEGORY_FUNNEL)
        cat = cat[cat["cart"] > 0].copy()
        cat["cart_to_buy_rate"] = cat["buy"] / cat["cart"]
        cat["cart_abandon_rate"] = 1 - cat["cart_to_buy_rate"]
        summary = pd.DataFrame(
            [
                {
                    "metric": "anonymous_category_id_n",
                    "value": float(cat["category_id"].nunique()),
                },
                {
                    "metric": "median_cart_abandon_rate",
                    "value": float(cat["cart_abandon_rate"].median()),
                },
                {
                    "metric": "p75_cart_abandon_rate",
                    "value": float(cat["cart_abandon_rate"].quantile(0.75)),
                },
                {
                    "metric": "macro_cart_abandon_rate",
                    "value": float(1 - buy / cart) if cart else np.nan,
                },
            ]
        )
        summary.to_csv(OUT / "stage1_sor_abandon_category_summary.csv", index=False)

    funnel.to_csv(OUT / "stage1_sor_macro_funnel.csv", index=False)
    return funnel


def _rate_table(df: pd.DataFrame, by: str, label: str) -> pd.DataFrame:
    grouped = (
        df.groupby(by, dropna=False)
        .agg(
            n=("returned", "size"),
            returns=("returned", "sum"),
            return_rate=("returned", "mean"),
        )
        .reset_index()
        .sort_values("return_rate", ascending=False)
    )
    grouped.insert(0, "group_var", label)
    grouped = grouped.rename(columns={by: "group_value"})
    grouped["group_value"] = grouped["group_value"].astype(str)
    return grouped


def stage1_perceived_risk(df: pd.DataFrame) -> pd.DataFrame:
    """感知风险代理与事后 returned 的桥接检验。"""
    parts = []
    work = df.copy()

    for col, name in [
        ("reviews_read", "信息搜寻_是否读评论"),
        ("size_chart_viewed", "信息搜寻_是否看尺码表"),
        ("model_shown", "信息刺激_是否展示模特"),
        ("return_shipping_free", "财务风险_退货是否包邮"),
        ("is_premium", "财务风险_是否精选高价"),
        ("device", "渠道_下单设备"),
    ]:
        parts.append(_rate_table(work, col, name))

    work["price_bin"] = pd.qcut(work["price_usd"], q=5, duplicates="drop").astype(str)
    parts.append(_rate_table(work, "price_bin", "财务风险_价格五分位"))

    work["prior_rr_bin"] = pd.cut(
        work["customer_prior_return_rate"],
        bins=[-0.01, 0.1, 0.2, 0.3, 0.5, 1.01],
        labels=["0-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.5", "0.5-1"],
    ).astype(str)
    parts.append(_rate_table(work, "prior_rr_bin", "风险倾向_历史退货率分箱"))

    out = pd.concat(parts, ignore_index=True)
    out.to_csv(OUT / "stage1_perceived_risk_vs_return.csv", index=False)
    return out


def ect_gap_score(df: pd.DataFrame) -> pd.Series:
    """ECT 期望—绩效落差综合代理（0~1，越高落差越大）。"""
    mismatch = df["size_mismatch"].astype(float)
    mismatch_n = (mismatch / mismatch.max()) if mismatch.max() > 0 else mismatch * 0
    multi = df["ordered_multiple_sizes"].astype(float)
    risky_fit = df["fit_type"].astype(str).isin(["slim", "oversized"]).astype(float)
    low_rating = ((5.0 - df["avg_review_rating"].astype(float)) / 4.0).clip(0, 1)
    score = 0.45 * mismatch_n + 0.20 * multi + 0.15 * risky_fit + 0.20 * low_rating
    return score.clip(0, 1)


def stage2_ect(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """ECT：期望—绩效落差分层退货率 + 原因分布。"""
    size_tbl = _rate_table(df, "size_mismatch", "ECT_尺码落差_size_mismatch")
    size_tbl.to_csv(OUT / "stage2_ect_gap_by_size_mismatch.csv", index=False)

    fit_tbl = _rate_table(df, "fit_type", "ECT_版型期望_fit_type")
    fabric_tbl = _rate_table(df, "fabric", "ECT_面料期望_fabric")
    multi_tbl = _rate_table(df, "ordered_multiple_sizes", "ECT_多码对冲_ordered_multiple_sizes")
    fit_fabric = pd.concat([fit_tbl, fabric_tbl, multi_tbl], ignore_index=True)
    fit_fabric.to_csv(OUT / "stage2_ect_gap_by_fit_fabric.csv", index=False)

    reason = df.copy()
    reason["return_reason_norm"] = reason["return_reason"].astype(str).str.strip().str.lower()
    reason["return_reason_cn"] = reason["return_reason_norm"].map(RETURN_REASON_CN).fillna("其他")
    # ECT 二分：期望落差类（尺码/版型/色差/质量·破损）vs 非落差类（改变主意/未退货）
    gap_keys = {
        "size_too_large",
        "too_large",
        "size_too_small",
        "too_small",
        "poor_fit",
        "wrong_color",
        "quality_defect",
        "defective",
        "damaged",
    }
    non_gap_keys = {"changed_mind", "not_returned"}
    reason["ect_class"] = reason["return_reason_norm"].map(
        lambda x: "期望落差类"
        if x in gap_keys
        else ("非落差类" if x in non_gap_keys else "其他")
    )
    reason_vc = (
        reason.loc[reason["returned"] == 1]
        .groupby(["ect_class", "return_reason_cn"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["ect_class", "count"], ascending=[True, False])
    )
    reason_vc["pct"] = reason_vc["count"] / reason_vc["count"].sum()
    reason_vc.to_csv(OUT / "stage2_return_reason_cn.csv", index=False)

    scored = df.copy()
    scored["ect_gap_score"] = ect_gap_score(scored)
    scored["ect_gap_bin"] = pd.qcut(
        scored["ect_gap_score"], q=5, duplicates="drop"
    ).astype(str)
    gap_bins = _rate_table(scored, "ect_gap_bin", "ECT_综合落差分位")
    aux = (
        scored.groupby("ect_gap_bin", observed=False)
        .agg(
            mean_gap_score=("ect_gap_score", "mean"),
            mean_size_mismatch=("size_mismatch", "mean"),
            share_multi_size=("ordered_multiple_sizes", "mean"),
        )
        .reset_index()
        .rename(columns={"ect_gap_bin": "group_value"})
    )
    gap_bins = gap_bins.merge(aux, on="group_value", how="left")
    gap_bins.to_csv(OUT / "stage2_ect_gap_score_bins.csv", index=False)

    return {
        "size": size_tbl,
        "fit_fabric": fit_fabric,
        "reason": reason_vc,
        "gap_bins": gap_bins,
    }


def write_summary(
    funnel: pd.DataFrame,
    risk: pd.DataFrame,
    ect: dict[str, pd.DataFrame],
) -> None:
    buy_row = funnel.loc[funnel["stage_en"] == "buy"].iloc[0]
    cart_abandon = float(buy_row["abandon_vs_prev"])
    cart_from_pv = float(funnel.loc[funnel["stage_en"] == "cart", "vs_pv_rate"].iloc[0])

    size0 = ect["size"].loc[ect["size"]["group_value"] == "0", "return_rate"]
    size_hi = ect["size"].loc[ect["size"]["group_value"].isin(["2", "3"]), "return_rate"]
    rate0 = float(size0.iloc[0]) if len(size0) else float("nan")
    rate_hi = float(size_hi.max()) if len(size_hi) else float("nan")

    lines = [
        "# 双阶段消费风险模型评估摘要",
        "",
        "## 共享构念（必须先明确）",
        "",
        "双阶段不是两套无关变量，而是由两个**共享构念**贯通：",
        "",
        "| 共享构念 | 定义 | 事前（S-O-R）表现 | 事后（ECT）表现 | 核心字段 |",
        "|---|---|---|---|---|",
        "| **感知风险** | 对购买不确定性与负面后果的主观评估 | O 端抬高弃单（不买） | 高风险倾向/信息不足→更易退货 | 价格/退货包邮/历史退货率/读评论/尺码表/模特图 |",
        "| **期望落差** | 期望与绩效的差距（事前=不确定预期，事后=已实现落差） | 合身不确定→风险↑→弃单或囤码 | size_mismatch 等→未确认→退货 | size_mismatch / size_usual / size_ordered / 多码 / 版型 / 面料 |",
        "",
        "- 详表：`shared_constructs.csv`、`theory_construct_mapping.csv`（含 `shared_construct` 列）。",
        "- **防泄漏**：`return_reason` 只作文后归因，不进预测特征；与 `returned` 同源。",
        "",
        "## 模型框架",
        "",
        "```",
        "共享构念：感知风险 + 期望落差",
        "                │",
        "    ┌───────────┴───────────┐",
        "事前弃单（S-O-R）              事后退货（ECT）",
        "  S: 价格/评价/模特/品类…        Expectation: 惯用尺码/版型/面料/评价",
        "  O: 感知风险（信息搜寻/倾向）    Gap: size_mismatch、多码、色差/质量",
        "  R: 宏观漏斗弃单或下单           Behavior: returned",
        "```",
        "",
        "## 阶段一｜事前弃单（S-O-R）",
        "",
        f"- 事件级加购→购买未买完：**{cart_abandon:.2%}**（`1 - buy/cart`，漏斗次数对照）",
        "- 用户级主口径：加购过的人里约 **52.1%** 最终未下单（`user_level_conversion_stats.csv`）。",
        f"- 浏览→加购转化约 **{cart_from_pv:.2%}**，大量流失发生在刺激接触后的早期反应阶段。",
        "- 行为侧仅为**匿名品类 ID 宏观漏斗**，不与服装中文细类硬对齐。",
        "- 感知风险桥接（已购样本）见 `stage1_perceived_risk_vs_return.csv`。",
        "",
        "## 阶段二｜事后退货（ECT）",
        "",
        f"- 尺码合码（mismatch=0）退货率约 **{rate0:.2%}**；",
        f"  高落差（mismatch≥2）最高约 **{rate_hi:.2%}** → **期望落差**越大，退货越高。",
        "- 退货原因中文分布见 `stage2_return_reason_cn.csv`。",
        "- 综合 `ect_gap_score` 五分位见 `stage2_ect_gap_score_bins.csv`。",
        "",
        "## 理论含义与产品启示",
        "",
        "1. **降感知风险（事前）**：尺码表、模特图、评价、退货包邮提示 → 减少弃单。",
        "2. **缩期望落差（事后）**：合码推荐、版型/面料说明 → 降低退货。",
        "3. **闭环**：同一共享构念在事前=弃单、事后=退货；两数据源互补，勿硬贴同一中文品类因果。",
        "",
        "## 产出清单",
        "",
        "- `shared_constructs.csv`",
        "- `theory_construct_mapping.csv`",
        "- `stage1_sor_macro_funnel.csv`",
        "- `stage1_sor_abandon_category_summary.csv`",
        "- `stage1_perceived_risk_vs_return.csv`",
        "- `stage2_ect_gap_by_size_mismatch.csv`",
        "- `stage2_ect_gap_by_fit_fabric.csv`",
        "- `stage2_return_reason_cn.csv`",
        "- `stage2_ect_gap_score_bins.csv`",
        "- `dual_stage_model_summary.md`",
        "",
    ]
    (OUT / "dual_stage_model_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    if not FASHION_CSV.exists():
        raise FileNotFoundError(f"缺少退货数据：{FASHION_CSV}")

    df = pd.read_csv(FASHION_CSV)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"fashion_returns_master.csv 缺列：{missing}")

    bad0 = int(((df["returned"] == 0) & (df["return_reason"] != "not_returned")).sum())
    bad1 = int(((df["returned"] == 1) & (df["return_reason"] == "not_returned")).sum())
    if bad0 or bad1:
        raise ValueError(
            f"returned 与 return_reason 不一致：bad0={bad0}, bad1={bad1}"
        )

    print("=== construct mapping (shared constructs first) ===")
    mapping = write_construct_mapping()
    cols = ["stage", "shared_construct", "construct", "theory"]
    print(mapping[cols].to_string(index=False))
    print("\nWrote shared_constructs.csv + theory_construct_mapping.csv")

    print("\n=== stage1 S-O-R macro funnel ===")
    funnel = stage1_macro_funnel()
    print(funnel.to_string(index=False))

    print("\n=== stage1 perceived risk bridge ===")
    risk = stage1_perceived_risk(df)
    print(risk.head(16).to_string(index=False))

    print("\n=== stage2 ECT ===")
    ect = stage2_ect(df)
    print(ect["size"].to_string(index=False))
    print(ect["reason"].to_string(index=False))

    write_summary(funnel, risk, ect)
    print(f"\nAll outputs written under: {OUT}")
    print("Summary:", OUT / "dual_stage_model_summary.md")


if __name__ == "__main__":
    main()
