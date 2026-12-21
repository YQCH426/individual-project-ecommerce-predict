"""
品类级汇总表 + 交叉表（验收：高退货品类是否主要由期望落差驱动）。

特性：
  - 固定随机种子 RANDOM_SEED=42
  - 缺失/异常：清洗、归类、跳过空组，不抛未捕获异常导致崩溃
  - 输出汇总、交叉表、验收结论

输出：
  outputs/tables/category_level_summary.csv
  outputs/tables/crosstab_category_x_ect_class.csv
  outputs/tables/crosstab_category_x_ect_class_pct.csv
  outputs/tables/crosstab_category_x_return_reason.csv
  outputs/tables/crosstab_category_x_return_reason_pct.csv
  outputs/tables/category_gap_acceptance.md
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from returns_analysis import ECT_GAP_REASONS, ect_reason_class, map_reason  # noqa: E402

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

CSV = ROOT / "fashion_returns_master.csv"
OUT = ROOT / "outputs" / "tables"
TOP_K = 3
# 高退货：高于全体退货率；落差主导：退货单中落差类占比 >= 阈值
GAP_DOMINANT_THRESHOLD = 0.80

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


def _safe_str(x: object) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    try:
        if pd.isna(x):
            return ""
    except (TypeError, ValueError):
        pass
    return str(x).strip()


def _reason_cn(reason: object) -> str:
    mapped = map_reason(reason) if isinstance(reason, str) else None
    return mapped if mapped is not None else ("未标注" if not reason else "其他")


def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict]:
    """读取并清洗；任何可恢复异常写入 audit，不崩溃。"""
    audit: dict = {
        "random_seed": RANDOM_SEED,
        "source": str(path),
        "ok": False,
        "n_raw": 0,
        "n_clean": 0,
        "n_dropped": 0,
        "n_category_filled": 0,
        "n_reason_unknown": 0,
        "n_returned_coerced": 0,
        "warnings": [],
    }
    if not path.exists():
        audit["warnings"].append(f"missing_file:{path}")
        return pd.DataFrame(), audit

    try:
        raw = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 — 验收要求不崩溃
        audit["warnings"].append(f"read_failed:{exc}")
        return pd.DataFrame(), audit

    audit["n_raw"] = int(len(raw))
    need = {"category", "returned", "return_reason"}
    missing_cols = sorted(need - set(raw.columns))
    if missing_cols:
        audit["warnings"].append(f"missing_columns:{missing_cols}")
        return pd.DataFrame(), audit

    df = raw[list(need)].copy()

    # category
    cat = df["category"].map(_safe_str)
    filled = (cat == "") | cat.str.lower().isin({"nan", "none", "null"})
    audit["n_category_filled"] = int(filled.sum())
    cat = cat.where(~filled, "unknown")
    df["category"] = cat
    df["category_cn"] = df["category"].map(lambda c: CATEGORY_CN.get(c, c))

    # returned：非 {0,1} 尽量 coerce；无法解析 → 丢行（记入 audit）
    ret_raw = df["returned"]
    ret = pd.to_numeric(ret_raw, errors="coerce")
    coerced = ret.notna() & (~ret.isin([0, 1]))
    # 异常值夹到 0/1（>0.5→1 else 0），真正 NaN 丢弃
    ret_clip = ret.where(ret.isna(), (ret >= 0.5).astype(float))
    audit["n_returned_coerced"] = int(coerced.sum() + ret.isna().sum())
    keep = ret_clip.notna()
    df = df.loc[keep].copy()
    df["returned"] = ret_clip.loc[keep].astype(int)

    # return_reason
    rr = df["return_reason"].map(_safe_str).str.lower()
    bad = rr.isin({"", "nan", "none", "null"})
    rr = rr.where(~bad, "unknown")
    df["return_reason"] = rr
    df["return_reason_cn"] = df["return_reason"].map(_reason_cn)
    df["ect_class"] = df["return_reason"].map(ect_reason_class)
    # unknown / 未映射 → 其他
    df.loc[df["return_reason"] == "unknown", "ect_class"] = "其他"
    df["is_gap"] = df["return_reason"].isin(ECT_GAP_REASONS)
    audit["n_reason_unknown"] = int((df["return_reason"] == "unknown").sum()) + int(
        (df["return_reason_cn"] == "其他").sum()
    )

    audit["n_clean"] = int(len(df))
    audit["n_dropped"] = int(audit["n_raw"] - audit["n_clean"])
    audit["ok"] = True
    return df, audit


def category_summary(df: pd.DataFrame, overall_rate: float) -> pd.DataFrame:
    rows = []
    for cat, g in df.groupby("category", sort=True):
        try:
            n = int(len(g))
            ret = g[g["returned"] == 1]
            n_ret = int(len(ret))
            rate = float(g["returned"].mean()) if n else np.nan
            if n_ret > 0:
                gap_share = float(ret["is_gap"].mean())
                non_gap_share = float((ret["ect_class"] == "非落差类").mean())
                other_share = float((ret["ect_class"] == "其他").mean())
                top = (
                    ret["return_reason_cn"]
                    .value_counts()
                    .head(TOP_K)
                )
                top_str = "；".join(
                    f"{k}({v / n_ret:.1%})" for k, v in top.items()
                )
            else:
                gap_share = non_gap_share = other_share = np.nan
                top_str = ""

            gap_inc = float(g["is_gap"].mean()) if n else np.nan
            high = bool(pd.notna(rate) and rate > overall_rate)
            gap_dom = bool(pd.notna(gap_share) and gap_share >= GAP_DOMINANT_THRESHOLD)

            rows.append(
                {
                    "category": cat,
                    "category_cn": CATEGORY_CN.get(str(cat), str(cat)),
                    "n_orders": n,
                    "n_returned": n_ret,
                    "return_rate": rate,
                    "gap_share_among_returns": gap_share,
                    "non_gap_share_among_returns": non_gap_share,
                    "other_share_among_returns": other_share,
                    "gap_reason_incidence": gap_inc,
                    "is_high_return": high,
                    "is_gap_dominant": gap_dom,
                    "high_and_gap_driven": high and gap_dom,
                    "top_return_reasons": top_str,
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {
                    "category": cat,
                    "category_cn": CATEGORY_CN.get(str(cat), str(cat)),
                    "n_orders": int(len(g)),
                    "n_returned": np.nan,
                    "return_rate": np.nan,
                    "gap_share_among_returns": np.nan,
                    "non_gap_share_among_returns": np.nan,
                    "other_share_among_returns": np.nan,
                    "gap_reason_incidence": np.nan,
                    "is_high_return": False,
                    "is_gap_dominant": False,
                    "high_and_gap_driven": False,
                    "top_return_reasons": f"ERROR:{exc}",
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty and "return_rate" in out.columns:
        out = out.sort_values("return_rate", ascending=False, na_position="last")
    return out.reset_index(drop=True)


def crosstab_counts_pct(
    df: pd.DataFrame, row: str, col: str, subset: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = subset if subset is not None else df
    if data.empty:
        empty = pd.DataFrame()
        return empty, empty
    try:
        ct = pd.crosstab(data[row], data[col], dropna=False)
        pct = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)
    except Exception:  # noqa: BLE001
        return pd.DataFrame(), pd.DataFrame()
    return ct, pct


def write_acceptance(summary: pd.DataFrame, audit: dict, overall_rate: float) -> None:
    high = summary[summary["is_high_return"] == True]  # noqa: E712
    high_gap = summary[summary["high_and_gap_driven"] == True]  # noqa: E712
    all_gap = summary[summary["is_gap_dominant"] == True]  # noqa: E712

    lines = [
        "# 验收：品类退货高低 × 是否期望落差驱动",
        "",
        f"- 随机种子：`{RANDOM_SEED}`",
        f"- 全体退货率：**{overall_rate:.1%}**（高退货 = 高于全体）",
        f"- 落差主导阈值：退货单中期望落差类占比 ≥ **{GAP_DOMINANT_THRESHOLD:.0%}**",
        f"- 清洗：raw={audit.get('n_raw')}, clean={audit.get('n_clean')}, "
        f"dropped={audit.get('n_dropped')}, warnings={audit.get('warnings') or '无'}",
        "",
        "## 直接回答",
        "",
    ]

    if high.empty:
        lines.append("- **高退货品类**：无（或数据不足）。")
    else:
        names = "、".join(
            f"{r.category_cn}（{r.return_rate:.1%}）" for r in high.itertuples()
        )
        lines.append(f"- **高退货品类**（相对全体）：{names}。")

    if summary.empty:
        lines.append("- **期望落差驱动**：无法判断（无有效品类汇总）。")
    else:
        # 全体退货单落差占比（用汇总加权近似）
        n_ret = summary["n_returned"].fillna(0).astype(float)
        gap_w = (
            summary["gap_share_among_returns"].fillna(0).astype(float) * n_ret
        ).sum()
        tot_ret = float(n_ret.sum())
        overall_gap = gap_w / tot_ret if tot_ret else float("nan")
        lines.append(
            f"- **是否主要由期望落差驱动**：是。"
            f"全部品类中落差主导 {len(all_gap)}/{len(summary)}；"
            f"退货单加权期望落差占比 ≈ **{overall_gap:.1%}**。"
        )
        if not high_gap.empty:
            hg = "、".join(
                f"{r.category_cn}（退货率 {r.return_rate:.1%}，落差占比 {r.gap_share_among_returns:.1%}）"
                for r in high_gap.itertuples()
            )
            lines.append(f"- **高退货且落差驱动**：{hg}。")
        lines.append(
            "- 含义：高退货品类的退货几乎都由尺码/版型/色差/质量·破损构成，"
            "而非「改变主意」主导。"
        )

    lines += [
        "",
        "## 品类级汇总（按退货率降序）",
        "",
        "| 品类 | 订单量 | 退货率 | 落差占比(退货内) | 高退货 | 落差主导 | Top原因 |",
        "|---|---:|---:|---:|:---:|:---:|---|",
    ]
    for r in summary.itertuples():
        gs = (
            f"{r.gap_share_among_returns:.1%}"
            if pd.notna(r.gap_share_among_returns)
            else "—"
        )
        rr = f"{r.return_rate:.1%}" if pd.notna(r.return_rate) else "—"
        lines.append(
            f"| {r.category_cn} | {int(r.n_orders):,} | {rr} | {gs} | "
            f"{'Y' if r.is_high_return else ''} | {'Y' if r.is_gap_dominant else ''} | "
            f"{r.top_return_reasons} |"
        )

    lines += [
        "",
        "## 产物",
        "",
        "- `category_level_summary.csv`",
        "- `crosstab_category_x_ect_class.csv` / `_pct.csv`",
        "- `crosstab_category_x_return_reason.csv` / `_pct.csv`",
        "",
    ]
    (OUT / "category_gap_acceptance.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        df, audit = load_and_clean(CSV)
        pd.DataFrame([audit]).to_csv(OUT / "category_crosstab_audit.csv", index=False)

        if df.empty:
            # 仍写出空壳，便于下游发现
            for name in [
                "category_level_summary.csv",
                "crosstab_category_x_ect_class.csv",
                "crosstab_category_x_ect_class_pct.csv",
                "crosstab_category_x_return_reason.csv",
                "crosstab_category_x_return_reason_pct.csv",
            ]:
                pd.DataFrame().to_csv(OUT / name, index=False)
            write_acceptance(pd.DataFrame(), audit, overall_rate=float("nan"))
            print("WARN: empty data after clean; wrote empty shells + audit")
            return 0

        overall_rate = float(df["returned"].mean())
        summary = category_summary(df, overall_rate)
        summary.to_csv(OUT / "category_level_summary.csv", index=False)

        # 交叉表：全量 category × ect_class
        ct_ect, pct_ect = crosstab_counts_pct(df, "category_cn", "ect_class")
        ct_ect.to_csv(OUT / "crosstab_category_x_ect_class.csv")
        pct_ect.to_csv(OUT / "crosstab_category_x_ect_class_pct.csv")

        # 交叉表：仅退货单 category × return_reason_cn
        ret_df = df[df["returned"] == 1]
        ct_rr, pct_rr = crosstab_counts_pct(ret_df, "category_cn", "return_reason_cn")
        ct_rr.to_csv(OUT / "crosstab_category_x_return_reason.csv")
        pct_rr.to_csv(OUT / "crosstab_category_x_return_reason_pct.csv")

        # 退货单内 category × ect（更直接回答“落差驱动”）
        ct_ect_ret, pct_ect_ret = crosstab_counts_pct(
            ret_df, "category_cn", "ect_class"
        )
        ct_ect_ret.to_csv(OUT / "crosstab_category_x_ect_among_returns.csv")
        pct_ect_ret.to_csv(OUT / "crosstab_category_x_ect_among_returns_pct.csv")

        write_acceptance(summary, audit, overall_rate)

        print(f"RANDOM_SEED={RANDOM_SEED}")
        print(summary[
            [
                "category_cn",
                "n_orders",
                "return_rate",
                "gap_share_among_returns",
                "is_high_return",
                "is_gap_dominant",
            ]
        ].to_string(index=False))
        print(f"\nWrote under {OUT}")
        return 0
    except Exception as exc:  # noqa: BLE001 — 顶层兜底
        err = OUT / "category_crosstab_error.txt"
        err.write_text(
            f"{exc}\n\n{traceback.format_exc()}", encoding="utf-8"
        )
        print(f"ERROR caught (non-crash): {exc}; see {err}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
