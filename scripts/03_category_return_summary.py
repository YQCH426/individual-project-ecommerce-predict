"""
按 category 汇总退货侧指标（ECT 口径）。

指标：
  - 订单量
  - 退货率
  - 期望落差占比（退货单中落差类原因占比；另附全单落差发生率）
  - Top 退货原因（仅 returned=1，中文）

输出：
  outputs/tables/category_return_summary.csv
  outputs/tables/category_return_reason_top.csv
  outputs/tables/category_return_summary.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from returns_analysis import ECT_GAP_REASONS, ect_reason_class, map_reason  # noqa: E402

# app.py 的中文品类映射（脚本侧自包含，避免拉 Streamlit）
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

CSV = ROOT / "fashion_returns_master.csv"
OUT = ROOT / "outputs" / "tables"
TOP_K = 3


def _reason_cn(reason: object) -> str:
    mapped = map_reason(reason)
    return mapped if mapped is not None else "其他"


def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["return_reason"] = df["return_reason"].astype(str).str.strip().str.lower()
    df["return_reason_cn"] = df["return_reason"].map(_reason_cn)
    df["ect_class"] = df["return_reason"].map(ect_reason_class)
    df["is_gap"] = df["return_reason"].isin(ECT_GAP_REASONS)

    summary_rows: list[dict] = []
    top_rows: list[dict] = []

    for cat, g in df.groupby("category", sort=True):
        n = int(len(g))
        ret = g[g["returned"] == 1]
        n_returned = int(len(ret))
        return_rate = float(g["returned"].mean()) if n else float("nan")

        if n_returned > 0:
            gap_share = float(ret["is_gap"].mean())
            gap_n = int(ret["is_gap"].sum())
        else:
            gap_share = float("nan")
            gap_n = 0
        gap_incidence = float(g["is_gap"].mean()) if n else float("nan")

        # Top 退货原因（仅退货单）
        top_labels: list[str] = []
        if n_returned > 0:
            vc = (
                ret["return_reason_cn"]
                .value_counts()
                .head(TOP_K)
            )
            for rank, (reason_cn, cnt) in enumerate(vc.items(), start=1):
                pct_of_returns = float(cnt) / n_returned
                top_rows.append(
                    {
                        "category": cat,
                        "category_cn": CATEGORY_CN.get(str(cat), str(cat)),
                        "rank": rank,
                        "return_reason_cn": reason_cn,
                        "count": int(cnt),
                        "pct_of_returns": pct_of_returns,
                    }
                )
                top_labels.append(f"{reason_cn}({pct_of_returns:.1%})")

        summary_rows.append(
            {
                "category": cat,
                "category_cn": CATEGORY_CN.get(str(cat), str(cat)),
                "n_orders": n,
                "n_returned": n_returned,
                "return_rate": return_rate,
                "gap_n_among_returns": gap_n,
                "gap_share_among_returns": gap_share,
                "gap_reason_incidence": gap_incidence,
                "top1_return_reason": top_labels[0] if len(top_labels) > 0 else "",
                "top2_return_reason": top_labels[1] if len(top_labels) > 1 else "",
                "top3_return_reason": top_labels[2] if len(top_labels) > 2 else "",
                "top_return_reasons": "；".join(top_labels),
            }
        )

    summary = (
        pd.DataFrame(summary_rows)
        .sort_values("return_rate", ascending=False)
        .reset_index(drop=True)
    )
    top = (
        pd.DataFrame(top_rows)
        .sort_values(["category", "rank"])
        .reset_index(drop=True)
    )
    return summary, top


def write_md(summary: pd.DataFrame) -> None:
    lines = [
        "# 品类退货汇总（ECT 口径）",
        "",
        "- **数据**：`fashion_returns_master.csv`",
        "- **期望落差占比**：退货单中 `return_reason ∈` 尺码/版型/色差/质量·破损 的占比",
        "- **落差发生率**：全部订单中落差类原因占比（含未退货为 0）",
        f"- **Top 退货原因**：仅 `returned=1`，中文映射，Top{TOP_K}",
        "",
        "| 品类 | 订单量 | 退货率 | 期望落差占比 | Top 退货原因 |",
        "|---|---:|---:|---:|---|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            "| {cat} | {n:,} | {rr:.1%} | {gs:.1%} | {top} |".format(
                cat=r["category_cn"],
                n=int(r["n_orders"]),
                rr=float(r["return_rate"]),
                gs=float(r["gap_share_among_returns"]),
                top=r["top_return_reasons"],
            )
        )
    lines.append("")
    (OUT / "category_return_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not CSV.exists():
        raise FileNotFoundError(CSV)

    df = pd.read_csv(CSV, usecols=["category", "returned", "return_reason"])
    summary, top = summarize(df)
    summary.to_csv(OUT / "category_return_summary.csv", index=False)
    top.to_csv(OUT / "category_return_reason_top.csv", index=False)
    write_md(summary)

    print(summary.to_string(index=False))
    print(f"\nWrote: {OUT / 'category_return_summary.csv'}")
    print(f"Wrote: {OUT / 'category_return_reason_top.csv'}")
    print(f"Wrote: {OUT / 'category_return_summary.md'}")


if __name__ == "__main__":
    main()
