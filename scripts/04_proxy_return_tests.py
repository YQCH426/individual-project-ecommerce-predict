"""
关键代理变量：分组退货率 + 显著性检验。

代理：
  - size_mismatch（0/1/2 有序）
  - ordered_multiple_sizes / size_chart_viewed / model_shown / reviews_read（0/1）
  - avg_review_rating（连续，分位组）
  - 附加：return_shipping_free、customer_prior_return_rate（分位组）

检验：
  - 二值 / 少水平：χ²（列联）、点二列相关（或 Spearman）
  - 连续：Spearman；分位组 χ² / Kruskal–Wallis（退货率差异）

输出：
  outputs/tables/proxy_group_return_rates.csv
  outputs/tables/proxy_significance_tests.csv
  outputs/tables/proxy_association_summary.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "fashion_returns_master.csv"
OUT = ROOT / "outputs" / "tables"
ALPHA = 0.05

# (col, label_cn, expected_direction vs returned)
# pos: 代理↑ → 退货↑；neg: 代理↑ → 退货↓；na: 无先验方向
PROXIES = [
    ("size_mismatch", "尺码落差_size_mismatch", "pos"),
    ("ordered_multiple_sizes", "多码下单_ordered_multiple_sizes", "pos"),
    ("size_chart_viewed", "查看尺码表_size_chart_viewed", "neg"),
    ("model_shown", "模特图展示_model_shown", "neg"),
    ("reviews_read", "阅读评论_reviews_read", "neg"),
    ("avg_review_rating", "均分评分_avg_review_rating", "neg"),
    ("return_shipping_free", "免运费退货_return_shipping_free", "pos"),
    ("customer_prior_return_rate", "历史退货率_customer_prior_return_rate", "pos"),
]


def _group_rates(df: pd.DataFrame, col: str, groups: pd.Series) -> pd.DataFrame:
    rows = []
    for gval, idx in groups.groupby(groups).groups.items():
        sub = df.loc[idx]
        n = int(len(sub))
        n_ret = int(sub["returned"].sum())
        rate = float(sub["returned"].mean()) if n else np.nan
        rows.append(
            {
                "proxy": col,
                "group": str(gval),
                "n": n,
                "n_returned": n_ret,
                "return_rate": rate,
            }
        )
    out = pd.DataFrame(rows)
    # 尽量按数值序排
    try:
        out["_k"] = out["group"].astype(float)
        out = out.sort_values("_k").drop(columns="_k")
    except ValueError:
        out = out.sort_values("group")
    return out.reset_index(drop=True)


def _bin_continuous(s: pd.Series, q: int = 4) -> pd.Series:
    """等频分位；标签为区间中点或分位名。"""
    cats, bins = pd.qcut(s, q=q, retbins=True, duplicates="drop")
    # 用可读区间字符串
    return cats.astype(str)


def test_proxy(
    df: pd.DataFrame, col: str, label: str, direction: str
) -> tuple[pd.DataFrame, dict]:
    y = df["returned"].astype(int)
    x = df[col].astype(float)
    nunique = int(x.nunique(dropna=True))

    # ---- 分组退货率 ----
    if nunique <= 5 and set(x.dropna().unique()).issubset({0, 1, 2, 3, 4}):
        # 离散水平（含 size_mismatch 0/1/2、二值）
        group_key = x.astype(int).astype(str)
        rate_tbl = _group_rates(df, col, group_key)
        rate_tbl["group_type"] = "level"
        association = "discrete"
    else:
        group_key = _bin_continuous(x, q=4)
        rate_tbl = _group_rates(df, col, group_key)
        rate_tbl["group_type"] = "quartile"
        association = "continuous"

    rate_tbl.insert(1, "label", label)

    # ---- 关联强度 ----
    if association == "discrete" and nunique == 2:
        r_pb, p_pb = stats.pointbiserialr(y, x)
        corr_name, corr_r, corr_p = "pointbiserial", float(r_pb), float(p_pb)
    else:
        r_sp, p_sp = stats.spearmanr(x, y)
        corr_name, corr_r, corr_p = "spearman", float(r_sp), float(p_sp)

    # ---- 分组差异显著性 ----
    # 列联 χ²：group × returned
    tab = pd.crosstab(group_key, y)
    if tab.shape[0] >= 2 and tab.shape[1] == 2:
        chi2, p_chi, dof, _ = stats.chi2_contingency(tab)
        chi2, p_chi, dof = float(chi2), float(p_chi), int(dof)
    else:
        chi2, p_chi, dof = np.nan, np.nan, np.nan

    # Kruskal–Wallis：各水平 returned 是否同分布（对 0/1 等价于秩检验）
    samples = [y[group_key == g].to_numpy() for g in group_key.unique()]
    samples = [s for s in samples if len(s) > 0]
    if len(samples) >= 2:
        try:
            h_stat, p_kw = stats.kruskal(*samples)
            h_stat, p_kw = float(h_stat), float(p_kw)
        except ValueError:
            h_stat, p_kw = np.nan, np.nan
    else:
        h_stat, p_kw = np.nan, np.nan

    # 方向是否符合先验
    if direction == "pos":
        direction_ok = bool(corr_r > 0)
    elif direction == "neg":
        direction_ok = bool(corr_r < 0)
    else:
        direction_ok = True

    sig_corr = bool(corr_p < ALPHA)
    sig_chi = bool(pd.notna(p_chi) and p_chi < ALPHA)
    sig_and_dir = bool(sig_corr and direction_ok)

    # 极端组退货率差（最高组 − 最低组，按 return_rate）
    if len(rate_tbl) >= 2:
        rate_min = float(rate_tbl["return_rate"].min())
        rate_max = float(rate_tbl["return_rate"].max())
        rate_spread = rate_max - rate_min
        low_g = str(rate_tbl.loc[rate_tbl["return_rate"].idxmin(), "group"])
        high_g = str(rate_tbl.loc[rate_tbl["return_rate"].idxmax(), "group"])
    else:
        rate_min = rate_max = rate_spread = np.nan
        low_g = high_g = ""

    test_row = {
        "proxy": col,
        "label": label,
        "nunique": nunique,
        "association_type": association,
        "expected_direction": direction,
        "corr_test": corr_name,
        "corr_r": corr_r,
        "corr_p": corr_p,
        "chi2": chi2,
        "chi2_dof": dof,
        "chi2_p": p_chi,
        "kruskal_h": h_stat,
        "kruskal_p": p_kw,
        "return_rate_min_group": low_g,
        "return_rate_min": rate_min,
        "return_rate_max_group": high_g,
        "return_rate_max": rate_max,
        "return_rate_spread": rate_spread,
        "significant_corr_alpha05": sig_corr,
        "significant_chi2_alpha05": sig_chi,
        "direction_ok": direction_ok,
        "significant_and_directional": sig_and_dir,
    }
    return rate_tbl, test_row


def write_md(rates: pd.DataFrame, tests: pd.DataFrame, n_orders: int) -> None:
    lines = [
        "# 关键代理变量：分组退货率与显著性检验",
        "",
        f"- 数据：`fashion_returns_master.csv`（N={n_orders:,}）",
        f"- α = {ALPHA}",
        "- 二值/少水平：水平分组 + 点二列/Spearman + χ²；连续：四分位分组 + Spearman + χ²/Kruskal–Wallis",
        "",
        "## 显著性总览",
        "",
        "| 代理 | 期望方向 | 相关 r | p | χ² p | 退货率跨度 | 方向正确且相关显著 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for _, r in tests.iterrows():
        lines.append(
            "| {lab} | {d} | {rr:.4f} | {p:.4g} | {cp} | {sp:.1%} | {ok} |".format(
                lab=r["label"],
                d=r["expected_direction"],
                rr=float(r["corr_r"]),
                p=float(r["corr_p"]),
                cp=f"{float(r['chi2_p']):.4g}" if pd.notna(r["chi2_p"]) else "—",
                sp=float(r["return_rate_spread"]),
                ok="是" if r["significant_and_directional"] else "否",
            )
        )

    lines += ["", "## 分组退货率", ""]
    for proxy, g in rates.groupby("proxy", sort=False):
        label = g["label"].iloc[0]
        lines.append(f"### {label} (`{proxy}`)")
        lines.append("")
        lines.append("| 组 | n | 退货数 | 退货率 |")
        lines.append("|---|---:|---:|---:|")
        for _, row in g.iterrows():
            lines.append(
                f"| {row['group']} | {int(row['n']):,} | {int(row['n_returned']):,} | {float(row['return_rate']):.1%} |"
            )
        lines.append("")

    n_ok = int(tests["significant_and_directional"].sum())
    lines += [
        "## 结论摘要",
        "",
        f"- {n_ok}/{len(tests)} 个代理在 α={ALPHA} 下相关显著且方向符合先验。",
        "- 明细 CSV：`proxy_group_return_rates.csv`、`proxy_significance_tests.csv`。",
        "",
    ]
    (OUT / "proxy_association_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    usecols = ["returned"] + [c for c, _, _ in PROXIES]
    df = pd.read_csv(CSV, usecols=usecols).dropna()

    rate_parts = []
    test_rows = []
    for col, label, direction in PROXIES:
        rate_tbl, test_row = test_proxy(df, col, label, direction)
        rate_parts.append(rate_tbl)
        test_rows.append(test_row)

    rates = pd.concat(rate_parts, ignore_index=True)
    # 按 PROXIES 顺序
    order = {c: i for i, (c, _, _) in enumerate(PROXIES)}
    rates["_o"] = rates["proxy"].map(order)
    rates = rates.sort_values(["_o"]).drop(columns="_o").reset_index(drop=True)

    tests = pd.DataFrame(test_rows)
    rates.to_csv(OUT / "proxy_group_return_rates.csv", index=False)
    tests.to_csv(OUT / "proxy_significance_tests.csv", index=False)
    write_md(rates, tests, n_orders=len(df))

    show = tests[
        [
            "proxy",
            "corr_test",
            "corr_r",
            "corr_p",
            "chi2_p",
            "return_rate_spread",
            "significant_and_directional",
        ]
    ]
    print(show.to_string(index=False))
    print(f"\nWrote: {OUT / 'proxy_group_return_rates.csv'}")
    print(f"Wrote: {OUT / 'proxy_significance_tests.csv'}")
    print(f"Wrote: {OUT / 'proxy_association_summary.md'}")


if __name__ == "__main__":
    main()
