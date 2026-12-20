"""
从 REES46 行为样本构建「按可读品类」漏斗汇总表。

默认读 data/rees46/events_*.parquet；若无本地文件可 --from-hf 流式抽样。
产物：outputs/tables/rees46_category_funnel.csv（可入库供 Streamlit Cloud）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "outputs" / "tables" / "rees46_category_funnel.csv"
META_CSV = ROOT / "outputs" / "tables" / "rees46_category_funnel_meta.csv"
DATA_DIR = ROOT / "data" / "rees46"


def load_events(from_hf: bool, n_events: int) -> pd.DataFrame:
    local = sorted(DATA_DIR.glob("events_*.parquet"), key=lambda p: p.stat().st_size)
    if local and not from_hf:
        path = local[-1]
        print(f"读取本地 {path}")
        return pd.read_parquet(path)

    from datasets import load_dataset

    print(f"HuggingFace 流式抽样 n={n_events} …")
    ds = load_dataset(
        "kevykibbz/ecommerce-behavior-data-from-multi-category-store_oct-nov_2019",
        split="train",
        streaming=True,
    )
    rows = []
    for i, row in enumerate(ds):
        rows.append(row)
        if i + 1 >= n_events:
            break
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    out = DATA_DIR / f"events_{len(df)}.parquet"
    df.to_parquet(out, index=False)
    print(f"已缓存 {out}")
    return df


def build_funnel(df: pd.DataFrame, min_view: int = 50) -> tuple[pd.DataFrame, dict]:
    work = df.copy()
    work["category_code"] = work["category_code"].fillna("").astype(str).str.strip()
    work = work[work["category_code"] != ""].copy()
    work["main_category"] = work["category_code"].str.split(".").str[0]

    def _agg(frame: pd.DataFrame, code_col: str) -> pd.DataFrame:
        g = (
            frame.groupby(code_col)["event_type"]
            .value_counts()
            .unstack(fill_value=0)
            .reset_index()
            .rename(columns={code_col: "category_code"})
        )
        for col in ("view", "cart", "purchase"):
            if col not in g.columns:
                g[col] = 0
        g["view"] = g["view"].astype(int)
        g["cart"] = g["cart"].astype(int)
        g["purchase"] = g["purchase"].astype(int)
        g["view_to_cart"] = g.apply(
            lambda r: (r["cart"] / r["view"]) if r["view"] else float("nan"), axis=1
        )
        g["cart_to_purchase"] = g.apply(
            lambda r: (r["purchase"] / r["cart"]) if r["cart"] else float("nan"),
            axis=1,
        )
        g["view_to_purchase"] = g.apply(
            lambda r: (r["purchase"] / r["view"]) if r["view"] else float("nan"),
            axis=1,
        )
        return g

    detail = _agg(work, "category_code")
    detail["main_category"] = detail["category_code"].str.split(".").str[0]
    detail["is_main_rollup"] = False

    main = _agg(work, "main_category")
    main["main_category"] = main["category_code"]
    main["is_main_rollup"] = True

    out = pd.concat([main, detail], ignore_index=True)
    out = out[out["view"] >= int(min_view)].sort_values(
        ["is_main_rollup", "view"], ascending=[False, False]
    )
    meta = {
        "source": "REES46 / Kaggle multi-category (HF: kevykibbz/..._oct-nov_2019)",
        "n_events_raw": int(len(df)),
        "n_events_with_category_code": int(len(work)),
        "n_category_codes": int(work["category_code"].nunique()),
        "sample_note": "streaming/local sample — not full month file",
        "aligns_with_fashion_returns": False,
    }
    return out, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-hf", action="store_true")
    parser.add_argument("--n-events", type=int, default=800_000)
    parser.add_argument("--min-view", type=int, default=50)
    args = parser.parse_args()

    df = load_events(from_hf=args.from_hf, n_events=args.n_events)
    funnel, meta = build_funnel(df, min_view=args.min_view)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    funnel.to_csv(OUT_CSV, index=False)
    pd.DataFrame([meta]).to_csv(META_CSV, index=False)
    print(f"写入 {OUT_CSV} rows={len(funnel)}")
    print(meta)


if __name__ == "__main__":
    main()
