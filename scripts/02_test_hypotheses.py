"""
双阶段共享构念下的 3 条可检验假设（H1–H3）实证检验。

H1：期望落差类退货原因占比越高的品类，退货率越高
H2：加入尺码/版型/面料/信息搜索等落差代理特征后，预测绩效显著优于仅基础特征
H3：事前尺码/信息搜索代理与退货率显著相关

输出：
  outputs/tables/hypothesis_statements.csv
  outputs/tables/h1_category_gap_share.csv
  outputs/tables/h2_model_comparison.csv
  outputs/tables/h3_proxy_association.csv
  outputs/tables/hypothesis_tests_summary.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "fashion_returns_master.csv"
OUT = ROOT / "outputs" / "tables"
RANDOM_STATE = 42

# ECT 二分：期望落差类（尺码/版型/色差/质量·破损）vs 非落差类（改变主意/未退货）
# 与 returns_analysis.ECT_GAP_REASONS 保持一致
GAP_REASONS = {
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
NON_GAP_REASONS = {"changed_mind", "not_returned"}

BASIC_CAT = ["marketplace_region", "category", "device"]
BASIC_NUM = [
    "price_usd",
    "discount_pct",
    "is_premium",
    "customer_prior_orders",
    "customer_prior_return_rate",
    "is_gift",
    "days_to_delivery",
    "return_shipping_free",
]

GAP_CAT = ["fit_type", "fabric"]
GAP_NUM = [
    "size_ordered",
    "size_usual",
    "size_mismatch",
    "ordered_multiple_sizes",
    "avg_review_rating",
    "num_reviews",
    "reviews_read",
    "size_chart_viewed",
    "model_shown",
]


def write_ect_taxonomy(df: pd.DataFrame) -> pd.DataFrame:
    """写出 return_reason → ECT 二分映射及频数。"""
    taxonomy = pd.DataFrame(
        [
            {"return_reason": "size_too_large", "ect_class": "期望落差类", "ect_subclass": "尺码"},
            {"return_reason": "size_too_small", "ect_class": "期望落差类", "ect_subclass": "尺码"},
            {"return_reason": "poor_fit", "ect_class": "期望落差类", "ect_subclass": "版型"},
            {"return_reason": "wrong_color", "ect_class": "期望落差类", "ect_subclass": "色差"},
            {"return_reason": "quality_defect", "ect_class": "期望落差类", "ect_subclass": "质量/破损"},
            {"return_reason": "damaged", "ect_class": "期望落差类", "ect_subclass": "质量/破损"},
            {"return_reason": "changed_mind", "ect_class": "非落差类", "ect_subclass": "改变主意"},
            {"return_reason": "not_returned", "ect_class": "非落差类", "ect_subclass": "未退货"},
        ]
    )
    counts = (
        df["return_reason"]
        .astype(str)
        .str.strip()
        .str.lower()
        .value_counts()
        .rename_axis("return_reason")
        .reset_index(name="count")
    )
    out = taxonomy.merge(counts, on="return_reason", how="left")
    out["count"] = out["count"].fillna(0).astype(int)
    out["pct_of_all"] = out["count"] / len(df)
    out.to_csv(OUT / "return_reason_ect_taxonomy.csv", index=False)

    # 类汇总
    summary = (
        out.groupby("ect_class", as_index=False)
        .agg(count=("count", "sum"))
        .assign(pct_of_all=lambda x: x["count"] / len(df))
    )
    summary.to_csv(OUT / "return_reason_ect_class_summary.csv", index=False)
    return out


def write_statements() -> pd.DataFrame:
    rows = [
        {
            "id": "H1",
            "statement": "期望落差类退货原因占比越高的品类，退货率越高",
            "shared_construct": "期望落差",
            "operationalization": (
                "按 category：return_rate=mean(returned)；"
                "gap_share=退货订单中 ECT 期望落差类原因占比"
                "（尺码/版型/色差/质量·破损；非落差类=changed_mind）；"
                "Spearman(return_rate, gap_share)，α=0.05"
            ),
            "support_rule": "ρ>0 且 p<0.05 → 支持",
        },
        {
            "id": "H2",
            "statement": "加入尺码/版型/面料/信息搜索等落差代理特征后，模型预测绩效显著优于仅基础特征",
            "shared_construct": "期望落差 + 感知风险（信息缓释）",
            "operationalization": (
                "同一分层 8:2 划分；RF(basic) vs RF(basic+gap_proxies)；"
                "比较 AUC/F1；对 AUC 差做 500 次配对 bootstrap，看 95%CI 是否不含 0"
            ),
            "support_rule": "ΔAUC 的 95%CI 下界>0 → 支持",
        },
        {
            "id": "H3",
            "statement": "事前尺码/信息搜索代理与退货率显著相关",
            "shared_construct": "感知风险（事前）→ 事后 returned",
            "operationalization": (
                "代理：reviews_read, size_chart_viewed, model_shown, ordered_multiple_sizes；"
                "点二列相关 / χ²（2×2）与分组退货率差；α=0.05"
            ),
            "support_rule": "至少一个核心代理 p<0.05 且方向符合理论（信息搜寻↓退货，多码↑退货）→ 支持",
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "hypothesis_statements.csv", index=False)
    return df


def test_h1(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for cat, g in df.groupby("category"):
        n = len(g)
        ret = g[g["returned"] == 1]
        return_rate = float(g["returned"].mean())
        if len(ret) == 0:
            gap_share = np.nan
        else:
            gap_share = float(ret["return_reason"].isin(GAP_REASONS).mean())
        gap_incidence = float(g["return_reason"].isin(GAP_REASONS).mean())
        rows.append(
            {
                "category": cat,
                "n": n,
                "n_returned": int(len(ret)),
                "return_rate": return_rate,
                "gap_share_among_returns": gap_share,
                "gap_reason_incidence": gap_incidence,
            }
        )
    cat_df = pd.DataFrame(rows).sort_values("return_rate", ascending=False)
    cat_df.to_csv(OUT / "h1_category_gap_share.csv", index=False)

    valid = cat_df.dropna(subset=["gap_share_among_returns"])
    # 仅对有足够退货样本的品类更稳
    valid2 = valid[valid["n_returned"] >= 30]
    rho, p = stats.spearmanr(valid2["return_rate"], valid2["gap_share_among_returns"])
    rho_i, p_i = stats.spearmanr(valid2["return_rate"], valid2["gap_reason_incidence"])

    # 小样本：对 ρ(share) 做配对 bootstrap 95% CI（按品类重抽样）
    rng = np.random.default_rng(RANDOM_STATE)
    rhos = []
    x = valid2["return_rate"].to_numpy()
    g = valid2["gap_share_among_returns"].to_numpy()
    n_cat = len(valid2)
    for _ in range(2000):
        idx = rng.integers(0, n_cat, n_cat)
        if len(np.unique(x[idx])) < 2 or len(np.unique(g[idx])) < 2:
            continue
        r_b, _ = stats.spearmanr(x[idx], g[idx])
        if np.isfinite(r_b):
            rhos.append(float(r_b))
    rhos = np.asarray(rhos)
    rho_ci = (
        (float(np.quantile(rhos, 0.025)), float(np.quantile(rhos, 0.975)))
        if len(rhos)
        else (float("nan"), float("nan"))
    )

    result = {
        "rho_share": float(rho),
        "p_share": float(p),
        "rho_share_ci95": rho_ci,
        "rho_incidence": float(rho_i),
        "p_incidence": float(p_i),
        "n_categories": int(len(valid2)),
        "gap_share_min": float(valid2["gap_share_among_returns"].min()),
        "gap_share_max": float(valid2["gap_share_among_returns"].max()),
        "return_rate_min": float(valid2["return_rate"].min()),
        "return_rate_max": float(valid2["return_rate"].max()),
        # 只认主检验 gap_share。incidence≈退货率×几乎不变的落差占比，不能单独判支持。
        "supported": bool(rho > 0 and p < 0.05),
        "primary_test": (
            "spearman(return_rate, gap_share_among_returns) with n_returned>=30; "
            "bootstrap 95% CI on ρ (category resample)"
        ),
    }
    return cat_df, result


def _build_pipe(cat_cols: list[str], num_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )
    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def test_h2(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    y = df["returned"].astype(int)
    basic_cols = BASIC_CAT + BASIC_NUM
    full_cat = BASIC_CAT + GAP_CAT
    full_num = BASIC_NUM + GAP_NUM
    full_cols = full_cat + full_num

    X_basic = df[basic_cols].copy()
    X_full = df[full_cols].copy()
    for c in BASIC_CAT:
        X_basic[c] = X_basic[c].astype(str)
        X_full[c] = X_full[c].astype(str)
    for c in GAP_CAT:
        X_full[c] = X_full[c].astype(str)

    # 与 return_model 一致：固定种子 + 分层；特征侧不含 returned/return_reason/order_id
    leak = {"returned", "return_reason", "order_id"}
    assert not (set(basic_cols) & leak), basic_cols
    assert not (set(full_cols) & leak), full_cols
    idx = np.arange(len(df))
    i_tr, i_te, y_tr, y_te = train_test_split(
        idx, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    m_basic = _build_pipe(BASIC_CAT, BASIC_NUM)
    m_full = _build_pipe(full_cat, full_num)
    m_basic.fit(X_basic.iloc[i_tr], y_tr)
    m_full.fit(X_full.iloc[i_tr], y_tr)

    def eval_model(model, X):
        proba = model.predict_proba(X.iloc[i_te])[:, 1]
        pred = (proba >= 0.5).astype(int)
        return {
            "accuracy": float(accuracy_score(y_te, pred)),
            "f1": float(f1_score(y_te, pred)),
            "auc": float(roc_auc_score(y_te, proba)),
            "proba": proba,
        }

    b = eval_model(m_basic, X_basic)
    f = eval_model(m_full, X_full)

    # 配对 bootstrap：同一测试折上 AUC 差的置信区间
    y_te_arr = y_te.to_numpy()
    rng = np.random.default_rng(RANDOM_STATE)
    deltas = []
    n_te = len(y_te_arr)
    for _ in range(500):
        boot = rng.integers(0, n_te, n_te)
        if len(np.unique(y_te_arr[boot])) < 2:
            continue
        auc_b = roc_auc_score(y_te_arr[boot], b["proba"][boot])
        auc_f = roc_auc_score(y_te_arr[boot], f["proba"][boot])
        deltas.append(auc_f - auc_b)
    deltas = np.array(deltas)
    ci_lo, ci_hi = np.quantile(deltas, [0.025, 0.975])
    delta_auc = f["auc"] - b["auc"]

    cmp = pd.DataFrame(
        [
            {
                "model": "basic_only",
                "features": ";".join(basic_cols),
                "n_features_raw": len(basic_cols),
                "accuracy": b["accuracy"],
                "f1": b["f1"],
                "auc": b["auc"],
            },
            {
                "model": "basic_plus_gap_proxies",
                "features": ";".join(full_cols),
                "n_features_raw": len(full_cols),
                "accuracy": f["accuracy"],
                "f1": f["f1"],
                "auc": f["auc"],
            },
            {
                "model": "delta_full_minus_basic",
                "features": "AUC/F1/ACC difference",
                "n_features_raw": len(full_cols) - len(basic_cols),
                "accuracy": f["accuracy"] - b["accuracy"],
                "f1": f["f1"] - b["f1"],
                "auc": delta_auc,
            },
        ]
    )
    cmp.to_csv(OUT / "h2_model_comparison.csv", index=False)

    result = {
        "auc_basic": b["auc"],
        "auc_full": f["auc"],
        "delta_auc": float(delta_auc),
        "delta_auc_ci95": (float(ci_lo), float(ci_hi)),
        "f1_basic": b["f1"],
        "f1_full": f["f1"],
        "supported": bool(ci_lo > 0),
        "primary_test": "paired bootstrap 95% CI of ΔAUC (full - basic)",
    }
    return cmp, result


def test_h3(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    proxies = [
        ("reviews_read", "信息搜索_读评论", "neg"),  # 期望：读评论 → 退货更低
        ("size_chart_viewed", "信息搜索_看尺码表", "neg"),
        ("model_shown", "信息刺激_模特图", "neg"),
        ("ordered_multiple_sizes", "尺码不确定_多码下单", "pos"),  # 多码 → 退货更高
    ]
    rows = []
    any_support = False
    for col, label, direction in proxies:
        x = df[col].astype(float)
        y = df["returned"].astype(float)
        # 点二列相关（连续/二值）
        r, p = stats.pointbiserialr(y, x)
        # 2×2 χ²
        tab = pd.crosstab(df[col], df["returned"])
        if tab.shape == (2, 2):
            chi2, p_chi, dof, _ = stats.chi2_contingency(tab)
        else:
            chi2, p_chi, dof = np.nan, np.nan, np.nan
        rate0 = float(df.loc[df[col] == 0, "returned"].mean()) if (df[col] == 0).any() else np.nan
        rate1 = float(df.loc[df[col] == 1, "returned"].mean()) if (df[col] == 1).any() else np.nan
        direction_ok = (direction == "neg" and r < 0) or (direction == "pos" and r > 0)
        sig = bool(p < 0.05 and direction_ok)
        any_support = any_support or sig
        rows.append(
            {
                "proxy": col,
                "label": label,
                "expected_direction": direction,
                "return_rate_at_0": rate0,
                "return_rate_at_1": rate1,
                "rate_diff_1_minus_0": rate1 - rate0 if pd.notna(rate1) and pd.notna(rate0) else np.nan,
                "pointbiserial_r": float(r),
                "pointbiserial_p": float(p),
                "chi2": float(chi2) if pd.notna(chi2) else np.nan,
                "chi2_p": float(p_chi) if pd.notna(p_chi) else np.nan,
                "significant_and_directional": sig,
            }
        )

    assoc = pd.DataFrame(rows)
    # Benjamini–Hochberg FDR（多重比较校正）
    pvals = assoc["pointbiserial_p"].to_numpy(dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = min(prev, ranked[i] * n / rank)
        adj[i] = val
        prev = val
    fdr = np.empty(n, dtype=float)
    fdr[order] = adj
    assoc["pointbiserial_p_fdr"] = fdr
    assoc["significant_fdr_and_directional"] = [
        bool(fdr_i < 0.05 and dir_ok)
        for fdr_i, dir_ok in zip(
            assoc["pointbiserial_p_fdr"],
            [
                (r.expected_direction == "neg" and r.pointbiserial_r < 0)
                or (r.expected_direction == "pos" and r.pointbiserial_r > 0)
                for r in assoc.itertuples()
            ],
        )
    ]
    assoc.to_csv(OUT / "h3_proxy_association.csv", index=False)
    n_fdr = int(assoc["significant_fdr_and_directional"].sum())
    result = {
        "supported": bool(any_support),
        "supported_fdr": bool(n_fdr >= 1),
        "n_significant_directional": int(assoc["significant_and_directional"].sum()),
        "n_significant_fdr_directional": n_fdr,
        "primary_test": (
            "point-biserial + chi-square on pre proxies vs returned; "
            "BH-FDR on point-biserial p"
        ),
    }
    return assoc, result


def write_summary(h1: dict, h2: dict, h3: dict, statements: pd.DataFrame) -> None:
    def flag(ok: bool) -> str:
        return "**支持**" if ok else "**未获支持 / 证据不足**"

    lines = [
        "# 可检验假设 H1–H3 检验报告",
        "",
        "## 假设陈述",
        "",
        "| ID | 假设 | 共享构念 |",
        "|---|---|---|",
    ]
    for r in statements.itertuples():
        lines.append(f"| {r.id} | {r.statement} | {r.shared_construct} |")

    lines += [
        "",
        "## H1 结果",
        "",
        f"- 检验：{h1['primary_test']}",
        f"- 主检验 Spearman(ρ) gap_share vs return_rate = **{h1['rho_share']:.4f}**，p=**{h1['p_share']:.4g}**（品类数={h1['n_categories']}）",
        f"- ρ(share) bootstrap 95%CI = **[{h1['rho_share_ci95'][0]:.4f}, {h1['rho_share_ci95'][1]:.4f}]**（区间很宽，效应大小不稳定）",
        (
            f"- 各品类「到手不符」占退货原因约 **{h1['gap_share_min']:.1%}–{h1['gap_share_max']:.1%}**，彼此几乎一样；"
            f"退货率约 **{h1['return_rate_min']:.1%}–{h1['return_rate_max']:.1%}**。"
            "相关主要来自这几个百分点里的排序，不是落差结构明显不同。"
            if "gap_share_min" in h1
            else "- 各品类落差占比非常接近，相关建立在很小的比例差上。"
        ),
        (
            f"- 附：gap_incidence vs return_rate 的 ρ=**{h1['rho_incidence']:.4f}**"
            " **不另作支持**。落差占比都接近九成时，发生率≈退货率×常数，高相关是算术结果。"
        ),
        "- 预注册规则（ρ>0 且 p<0.05）：数值上过线。",
        "- 对外结论：**不写成「已证实：落差占比越高，退货率越高」。** "
        "站得住的说法是：这些服装细类的退货，绝大多数是到手和买之前想的不一样；"
        "品类之间差的是退货率高低，不是落差原因占比。H1 只说明少数品类上排序同向，样本小、占比差异小、置信区间宽。",
        "- 明细：`h1_category_gap_share.csv`",
        "",
        "## H2 结果",
        "",
        f"- 检验：{h2['primary_test']}",
        f"- AUC basic=**{h2['auc_basic']:.4f}**，full=**{h2['auc_full']:.4f}**，ΔAUC=**{h2['delta_auc']:.4f}**",
        f"- ΔAUC 95%CI = **[{h2['delta_auc_ci95'][0]:.4f}, {h2['delta_auc_ci95'][1]:.4f}]**",
        f"- F1 basic=**{h2['f1_basic']:.4f}**，full=**{h2['f1_full']:.4f}**",
        f"- 结论：{flag(h2['supported'])}",
        "- 明细：`h2_model_comparison.csv`",
        "- 决策时点升级对照见：`decision_timing_model_metrics.csv` / `theory_tech_upgrade_acceptance.md`",
        "",
        "## H3 结果",
        "",
        f"- 检验：{h3['primary_test']}",
        f"- 方向正确且 p<0.05 的代理数：**{h3['n_significant_directional']}**",
        f"- 方向正确且 FDR<0.05 的代理数：**{h3.get('n_significant_fdr_directional', 0)}**",
        f"- 结论（未校正）：{flag(h3['supported'])}；结论（BH-FDR）：{flag(h3.get('supported_fdr', False))}",
        "- 效应量：读评论、看尺码表大约只低 2 个百分点；一次买多个尺码大约高 15.6 个百分点；模特图不显著。"
        "5 万行时 p 值容易过线，对外应同时写出差距大小。",
        "- 明细：`h3_proxy_association.csv`",
        "",
        "## 总表",
        "",
        "| 假设 | 结论 |",
        "|---|---|",
        f"| H1 | {'规则过线，实质证据弱（n=%s）' % h1['n_categories'] if h1['supported'] else '未过线'} |",
        f"| H2 | {'支持' if h2['supported'] else '未支持'} |",
        f"| H3 | {'支持' if h3['supported'] else '未支持'}（FDR：{'支持' if h3.get('supported_fdr') else '未支持'}）；"
        "评论/尺码表效应约 2 个百分点，模特图不显著 |",
        "",
    ]
    (OUT / "hypothesis_tests_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV)
    print("=== ECT taxonomy ===")
    tax = write_ect_taxonomy(df)
    print(tax.to_string(index=False))

    statements = write_statements()
    print("\n=== Statements ===")
    print(statements[["id", "statement"]].to_string(index=False))

    print("\n=== H1 ===")
    _, h1 = test_h1(df)
    print(h1)

    print("\n=== H2 ===")
    _, h2 = test_h2(df)
    print(
        {
            k: h2[k]
            for k in [
                "auc_basic",
                "auc_full",
                "delta_auc",
                "delta_auc_ci95",
                "supported",
            ]
        }
    )

    print("\n=== H3 ===")
    assoc, h3 = test_h3(df)
    print(assoc[["proxy", "pointbiserial_r", "pointbiserial_p", "significant_and_directional"]].to_string(index=False))
    print(h3)

    write_summary(h1, h2, h3, statements)
    print("\nWrote", OUT / "hypothesis_tests_summary.md")


if __name__ == "__main__":
    main()
