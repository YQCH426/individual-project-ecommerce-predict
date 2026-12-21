"""
预聚合 fashion_returns_master 的属性退货切片：
  category × (fabric | fit_type | is_premium | combo)

输出：outputs/tables/attribute_return_slices.csv
供 AI 避雷建议与数字对照优先读取，避免每次全表扫描。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FASHION = ROOT / "fashion_returns_master.csv"
OUT = ROOT / "outputs" / "tables" / "attribute_return_slices.csv"
MIN_N = 40

REASON_CN = {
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


def _top_reasons(ret: pd.DataFrame, n: int = 3) -> str:
    if ret.empty:
        return ""
    mapped = ret["return_reason"].map(
        lambda x: REASON_CN.get(str(x).lower(), str(x))
    )
    mapped = mapped[mapped != "未退货"]
    if mapped.empty:
        return ""
    tot = len(mapped)
    vc = mapped.value_counts().head(n)
    return "；".join(f"{k}({v / tot:.1%})" for k, v in vc.items())


def _row(category: str, dim: str, value: str, sub: pd.DataFrame) -> dict:
    n = len(sub)
    n_ret = int(sub["returned"].sum())
    rate = float(sub["returned"].mean()) if n else float("nan")
    top = _top_reasons(sub[sub["returned"] == 1])
    return {
        "category": category,
        "dim": dim,
        "value": value,
        "n_orders": n,
        "n_returned": n_ret,
        "return_rate": rate,
        "top_return_reasons": top,
        "meets_min_n": int(n >= MIN_N),
    }


def build(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for cat, g in df.groupby("category"):
        cat_s = str(cat)
        for fab, sub in g.groupby("fabric"):
            rows.append(_row(cat_s, "fabric", str(fab), sub))
        for fit, sub in g.groupby("fit_type"):
            rows.append(_row(cat_s, "fit_type", str(fit), sub))
        for prem, sub in g.groupby("is_premium"):
            rows.append(_row(cat_s, "is_premium", str(int(prem)), sub))

        # 两维 / 三维组合（value 用 fabric=..|fit_type=..|is_premium=..）
        for fab, g1 in g.groupby("fabric"):
            for fit, g2 in g1.groupby("fit_type"):
                val = f"fabric={fab}|fit_type={fit}"
                rows.append(_row(cat_s, "combo", val, g2))
                for prem, g3 in g2.groupby("is_premium"):
                    val3 = f"fabric={fab}|fit_type={fit}|is_premium={int(prem)}"
                    rows.append(_row(cat_s, "combo", val3, g3))
            for prem, g2 in g1.groupby("is_premium"):
                val = f"fabric={fab}|is_premium={int(prem)}"
                rows.append(_row(cat_s, "combo", val, g2))
        for fit, g1 in g.groupby("fit_type"):
            for prem, g2 in g1.groupby("is_premium"):
                val = f"fit_type={fit}|is_premium={int(prem)}"
                rows.append(_row(cat_s, "combo", val, g2))
    return pd.DataFrame(rows)


def main() -> None:
    global MIN_N
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-n", type=int, default=MIN_N)
    args = parser.parse_args()
    MIN_N = int(args.min_n)

    if not FASHION.exists():
        raise SystemExit(f"missing {FASHION}")
    df = pd.read_csv(
        FASHION,
        usecols=[
            "category",
            "fabric",
            "fit_type",
            "is_premium",
            "returned",
            "return_reason",
        ],
    )
    out = build(df)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    usable = int(out["meets_min_n"].sum())
    print(f"wrote {OUT} rows={len(out)} meets_min_n={usable} min_n={MIN_N}")


if __name__ == "__main__":
    main()
