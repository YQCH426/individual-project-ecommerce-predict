"""
REES46 多品类行为漏斗（扩展页）。

数据为带可读 category_code 的外部行为集汇总，**不与**
fashion_returns_master 服装细类键对齐，也不替换天池宏观漏斗。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

BASE_DIR = Path(__file__).resolve().parent
TABLES_DIR = BASE_DIR / "outputs" / "tables"
FUNNEL_CSV = TABLES_DIR / "rees46_category_funnel.csv"
META_CSV = TABLES_DIR / "rees46_category_funnel_meta.csv"

STAGE_ORDER = ["view", "cart", "purchase"]
STAGE_CN = {"view": "浏览 (view)", "cart": "加购 (cart)", "purchase": "购买 (purchase)"}


def funnel_csv_available() -> bool:
    return FUNNEL_CSV.exists()


def load_funnel_table() -> pd.DataFrame:
    if not FUNNEL_CSV.exists():
        raise FileNotFoundError(f"未找到 {FUNNEL_CSV}")
    df = pd.read_csv(FUNNEL_CSV)
    for col in ("view", "cart", "purchase"):
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)
    if "is_main_rollup" in df.columns:
        df["is_main_rollup"] = df["is_main_rollup"].astype(str).str.lower().isin(
            {"true", "1", "yes"}
        )
    return df


def load_meta() -> dict[str, Any]:
    if not META_CSV.exists():
        return {}
    return pd.read_csv(META_CSV).iloc[0].to_dict()


def list_category_options(
    df: pd.DataFrame | None = None,
    *,
    prefer_apparel: bool = True,
    min_view: int = 50,
) -> list[str]:
    """返回可选 category_code（一级汇总 + 细类），浏览量优先。"""
    table = df if df is not None else load_funnel_table()
    table = table[table["view"] >= int(min_view)].copy()
    mains = table[table.get("is_main_rollup", False) == True]["category_code"].tolist()
    details = table[table.get("is_main_rollup", False) != True].sort_values(
        "view", ascending=False
    )
    if prefer_apparel:
        apparel = details[
            details["category_code"].astype(str).str.startswith("apparel")
        ]["category_code"].tolist()
        others = details[
            ~details["category_code"].astype(str).str.startswith("apparel")
        ]["category_code"].tolist()
        detail_codes = apparel + others
    else:
        detail_codes = details["category_code"].tolist()
    # 一级在前，细类在后，去重保序
    seen: set[str] = set()
    out: list[str] = []
    for code in list(mains) + detail_codes:
        code = str(code)
        if code not in seen:
            seen.add(code)
            out.append(code)
    return out


def get_category_row(category_code: str, df: pd.DataFrame | None = None) -> pd.Series:
    table = df if df is not None else load_funnel_table()
    hit = table[table["category_code"].astype(str) == str(category_code)]
    if hit.empty:
        raise KeyError(f"无品类：{category_code}")
    return hit.iloc[0]


def make_category_funnel_figure(row: pd.Series, title: str | None = None) -> go.Figure:
    stages = [STAGE_CN[s] for s in STAGE_ORDER]
    values = [int(row.get(s, 0) or 0) for s in STAGE_ORDER]
    code = str(row.get("category_code", ""))
    fig = px.funnel(
        {"stage": stages, "count": values},
        x="count",
        y="stage",
        title=title or f"可读品类漏斗：{code}",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plain_read(row: pd.Series) -> str:
    view = int(row.get("view", 0) or 0)
    cart = int(row.get("cart", 0) or 0)
    purchase = int(row.get("purchase", 0) or 0)
    v2c = float(row["view_to_cart"]) if pd.notna(row.get("view_to_cart")) else None
    c2p = (
        float(row["cart_to_purchase"])
        if pd.notna(row.get("cart_to_purchase"))
        else None
    )
    bits = [
        f"浏览 {view:,} → 加购 {cart:,} → 购买 {purchase:,}。",
    ]
    if v2c is not None:
        bits.append(f"浏览→加购约 {v2c:.1%}。")
    if cart == 0 and purchase > 0:
        bits.append(
            "本样本中该品类几乎无 cart 事件、仍有购买，常见于「跳过购物车直接下单」；"
            "加购转化不宜硬读。"
        )
    elif c2p is not None and c2p > 1:
        bits.append(
            f"购买数大于加购（cart→purchase≈{c2p:.2f}），存在未加购直接购买；"
            "转化率解释需谨慎。"
        )
    elif c2p is not None:
        bits.append(f"加购→购买约 {c2p:.1%}。")
    return "".join(bits)
