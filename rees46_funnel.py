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

# 展示用中文名；底层仍用英文 category_code 做键
_SEGMENT_CN: dict[str, str] = {
    "electronics": "电子",
    "appliances": "家电",
    "computers": "电脑",
    "furniture": "家具",
    "apparel": "服装",
    "auto": "汽车配件",
    "construction": "五金建材",
    "kids": "母婴儿童",
    "accessories": "配件",
    "sport": "运动",
    "medicine": "医疗器械",
    "country_yard": "庭院园艺",
    "stationery": "文具耗材",
    "smartphone": "智能手机",
    "clocks": "钟表",
    "notebook": "笔记本",
    "video": "影音",
    "tv": "电视",
    "audio": "音频",
    "headphone": "耳机",
    "kitchen": "厨房",
    "washer": "洗衣机",
    "shoes": "鞋",
    "environment": "环境电器",
    "vacuum": "吸尘器",
    "refrigerators": "冰箱",
    "living_room": "客厅",
    "cabinet": "柜类",
    "bedroom": "卧室",
    "bed": "床",
    "desktop": "台式机",
    "sofa": "沙发",
    "keds": "帆布鞋",
    "tablet": "平板",
    "player": "车载播放器",
    "tools": "工具",
    "drill": "电钻",
    "telephone": "电话",
    "carriage": "童车",
    "subwoofer": "低音炮",
    "blender": "搅拌机",
    "table": "桌",
    "costume": "套装/礼服",
    "oven": "烤箱",
    "bag": "包袋",
    "microwave": "微波炉",
    "sewing_machine": "缝纫机",
    "kettle": "电热水壶",
    "peripherals": "外设",
    "printer": "打印机",
    "videoregister": "行车记录仪",
    "iron": "熨斗",
    "chair": "椅",
    "alarm": "报警器",
    "water_heater": "热水器",
    "toys": "玩具",
    "saw": "锯",
    "meat_grinder": "绞肉机",
    "monitor": "显示器",
    "hood": "抽油烟机",
    "hob": "灶具",
    "components": "配件/组件",
    "videocards": "显卡",
    "generator": "发电机",
    "welding": "焊接",
    "mixer": "搅拌器",
    "bicycle": "自行车",
    "acoustic": "音箱",
    "dishwasher": "洗碗机",
    "air_heater": "暖风机",
    "coffee_machine": "咖啡机",
    "skates": "溜冰鞋",
    "personal": "个护",
    "scales": "体重秤",
    "grill": "烧烤/煎烤",
    "dress": "连衣裙",
    "mouse": "鼠标",
    "compressor": "压缩机",
    "hdd": "硬盘",
    "hair_cutter": "理发器",
    "jeans": "牛仔裤",
    "dolls": "玩偶",
    "keyboard": "键盘",
    "trainer": "健身器械",
    "cpu": "CPU",
    "wallet": "钱包",
    "air_conditioner": "空调",
    "music_tools": "乐器",
    "piano": "钢琴",
    "memory": "内存",
    "motherboard": "主板",
    "cooler": "散热器",
    "camera": "相机",
    "microphone": "麦克风",
    "juicer": "榨汁机",
    "ebooks": "电子书",
    "underwear": "内衣",
    "fmcg": "日用品",
    "diapers": "纸尿裤",
    "swing": "秋千",
    "pump": "泵",
    "ironing_board": "熨衣板",
    "faucet": "水龙头",
    "massager": "按摩器",
    "light": "灯具",
    "radar": "雷达测速",
    "shirt": "衬衫",
    "tshirt": "T恤",
    "bathroom": "卫浴",
    "toilet": "马桶",
    "jumper": "针织衫",
    "trousers": "裤装",
    "toster": "烤面包机",
    "blanket": "毛毯",
    "tonometer": "血压计",
    "projector": "投影仪",
    "painting": "涂装工具",
    "power_supply": "电源",
    "pillow": "枕头",
    "steam_cooker": "蒸锅",
    "bath": "浴缸",
    "sandals": "凉鞋",
    "universal": "通用",
    "coffee_grinder": "磨豆机",
    "parktronic": "倒车雷达",
    "moccasins": "莫卡辛鞋",
    "photo": "摄影",
    "cartrige": "墨盒",
    "cultivator": "耕耘机",
    "umbrella": "雨伞",
    "snowboard": "滑雪板",
    "ski": "滑雪",
    "winch": "绞盘",
    "lawn_mower": "割草机",
    "tennis": "网球",
    "slipons": "一脚蹬",
    "ballet_shoes": "芭蕾鞋",
    "scarf": "围巾",
    "belt": "腰带",
}


def label_category(category_code: str) -> str:
    """英文 category_code → 中文展示名（未知段回退原文）。"""
    code = str(category_code or "").strip()
    if not code:
        return code
    parts = [_SEGMENT_CN.get(p, p.replace("_", " ")) for p in code.split(".")]
    return " · ".join(parts)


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
    title = title or f"可读品类漏斗：{label_category(code)}"
    cart = int(row.get("cart", 0) or 0)
    # 加购为 0 时漏斗图会塌成一根柱，看起来像坏了。改用三根柱，把 0 标出来。
    if cart == 0:
        fig = go.Figure(
            go.Bar(
                y=stages,
                x=values,
                orientation="h",
                text=[f"{v:,}" for v in values],
                textposition="outside",
                marker_color=["#4C78A8", "#F2C14E", "#54A24B"],
            )
        )
        fig.update_layout(
            title=title + "（加购为 0，不是图没画出来）",
            xaxis_title="次数",
            yaxis=dict(categoryorder="array", categoryarray=list(reversed(stages))),
            margin=dict(l=20, r=40, t=50, b=20),
        )
        return fig
    fig = px.funnel(
        {"stage": stages, "count": values},
        x="count",
        y="stage",
        title=title,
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
            "加购是 0 仍有购买，不是页面坏了：这份样本里该品类几乎没记下购物车，"
            "人可以直接下单。不要用它算「浏览到加购」的转化。"
        )
    elif cart == 0:
        bits.append("这份样本里该品类没有加购记录，图上的 0 是数据，不是图没画出来。")
    elif c2p is not None and c2p > 1:
        bits.append(
            f"购买数大于加购（cart→purchase≈{c2p:.2f}），存在未加购直接购买；"
            "转化率解释需谨慎。"
        )
    elif c2p is not None:
        bits.append(f"加购→购买约 {c2p:.1%}。")
    return "".join(bits)
