"""
AI 避雷导购：结构化证据组装 + 固定 JSON 输出约定。

证据字段：
  - 品类样本量、退货率、Top 退货原因、期望落差占比
  - 商品细分：面料 / 版型 / 精选档切片退货率与 Top 原因（品牌仅知识库建议，非主表率）
  - 用户陈述的长短（无字段，仅核对提示）
  - 行为侧宏观：用户级 cart 弃单率 / cart→buy / 中位决策间隔（匿名漏斗，不与中文品类对齐）

LLM 必须区分：
  - 事前预警（感知风险 / 决策犹豫）→ pre_purchase_risk
  - 事后归因（期望落差 / ECT 未确认）→ post_purchase_disconfirmation
并输出固定 JSON：pre_purchase_risk, post_purchase_disconfirmation,
suggestion, evidence_used
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

# 固定输出字段（验收契约）
JSON_FIELDS = (
    "pre_purchase_risk",
    "post_purchase_disconfirmation",
    "suggestion",
    "evidence_used",
)

SYSTEM_PROMPT = (
    "你是面向普通网购消费者的避雷顾问，不是商家运营顾问。"
    "必须严格区分「事前预警」与「事后归因」。"
    "只依据用户消息中的结构化证据作答，禁止编造未给出的统计数字。"
    "若证据含面料/版型/精选档等细分切片，结论必须点到这些切片数字，"
    "不能只复述大类退货率；不得编造某品牌专属退货率。"
    "若仅有品牌知识库建议且用户未确认档次，不得假装已按该品牌精选档切片。"
    "建议必须具体到当前品类与已识别属性、可当场执行；"
    "禁止空泛套话（如「谨慎下单」「注意风险」），禁止写给商家的话"
    "（如详情页改版、消息推送、运营策略）。"
    "对百分比用人话说明相对全库或相对本品类偏高/接近/偏低。"
    "只输出一个 JSON 对象，不要 Markdown 代码围栏，不要其它说明文字。"
)

# 品类差异化买家提示（回退模板 / 提示模型时用）
CATEGORY_BUYER_HINTS: dict[str, str] = {
    "dress": "重点看裙长、腰线、胸围余量；对比同身高晒图，勿只看模特效果。",
    "trousers": "核对腰围、裤长、直筒/修身标注；看评价里「显腿短/卡腿」类描述。",
    "jeans": "看腰围与裤型（直筒/阔腿/小脚）；弹性面料也要对照常穿牛仔裤尺码。",
    "t_shirt": "看版型偏长/偏短、肩宽；宽松款按胸围而非习惯码选。",
    "shoes": "对照脚长脚宽与鞋楦说明；看「偏大半码/偏窄」评价，慎盲目按运动鞋码。",
    "activewear": "看弹力与压缩感评价；运动场景（跑步/健身）是否压档或磨腿。",
    "knitwear": "看缩水/起球与实际厚度；针织易松，优先看洗后反馈。",
    "jacket": "看肩宽、袖长、能否叠穿；外套尺码常与内搭习惯码不同。",
    "lingerie": "看罩杯/底围或尺码对照表；优先店铺测量图，勿只看模特。",
    "accessories": "看实测尺寸（长宽厚/周长）与佩戴图；配饰「尺码」常指规格而非衣码。",
}

CATEGORY_CHECKLISTS: dict[str, list[str]] = {
    "dress": [
        "量或对照裙长、腰线位置和胸围余量，不要只看模特全身图。",
        "搜同身高买家秀，看坐下、抬手时会不会吊、透或勒。",
        "评价里分开搜「偏大」「偏小」「腰围」，两者是不同买家对不上自己的常穿码。",
    ],
    "trousers": [
        "核对腰围、臀围、裤长和直筒/修身标注。",
        "评价里搜「卡腿」「显腿短」「裆短」。",
        "同一码不同裤型不要直接套用平时尺码。",
    ],
    "jeans": [
        "对照常穿牛仔裤的腰围和裤型（直筒/阔腿/小脚），不要只看时装裤码。",
        "弹性面料也要看洗后是否松垮。",
        "评价里搜「勒腰」「裤长短」「大腿紧」。",
    ],
    "t_shirt": [
        "看衣长、肩宽、胸围，宽松款按胸围选，不要按习惯码盲选。",
        "评价里搜「透」「缩水」「领口松」。",
        "对比同身高晒图的衣长是否盖住腰。",
    ],
    "shoes": [
        "对照脚长、脚宽和鞋楦说明，不要直接套运动鞋码。",
        "评价里搜「偏大半码」「偏窄」「磨脚」。",
        "看内长厘米数，而不是只看 37/38 这种标码。",
    ],
    "activewear": [
        "看压缩感和弹力评价，确认跑步或健身时会不会压档、磨腿。",
        "评价里搜「透」「卷边」「尺码偏小」。",
        "紧身款按实际围度选，不要按宽松常服码。",
    ],
    "knitwear": [
        "看厚度、起球和洗后缩水反馈。",
        "针织容易越穿越松，优先看洗后评价。",
        "对照衣长和肩宽，不要只看面料特写。",
    ],
    "jacket": [
        "核对照肩宽、袖长，以及里面能否再穿一件毛衣。",
        "外套码常和内搭习惯码不同。",
        "评价里搜「袖短」「肩窄」「拉链紧」。",
    ],
    "lingerie": [
        "对照罩杯、底围或尺码表，优先看测量图。",
        "不要只按平时内衣码或模特图下单。",
        "评价里搜「空杯」「勒」「肩带滑」。",
    ],
    "accessories": [
        "看长宽厚或周长的实测厘米数，配饰尺码通常不是衣码。",
        "对照佩戴图，看实际大小而不是主图比例。",
        "评价里搜「比想象小」「掉色」「五金」。",
    ],
}

BASE_DIR = Path(__file__).resolve().parent
TABLES = BASE_DIR / "outputs" / "tables"
CATEGORY_SUMMARY = TABLES / "category_level_summary.csv"
USER_FUNNEL_EVIDENCE = TABLES / "user_level_funnel_evidence.csv"
USER_CONVERSION = TABLES / "user_level_conversion_stats.csv"
ATTRIBUTE_SLICES = TABLES / "attribute_return_slices.csv"
FASHION_CSV = BASE_DIR / "fashion_returns_master.csv"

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

# 备注里的细类词 → category 码（长词/特殊词优先；不把品牌名当成品类）
CATEGORY_INFER_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    (
        "lingerie",
        ("内衣", "文胸", "胸罩", "内裤", "塑身衣", "lingerie", "bra", "panties"),
    ),
    ("dress", ("连衣裙", "半身裙", "裙装", "dress", "skirt")),
    ("jeans", ("牛仔裤", "jeans", "denim jeans")),
    ("trousers", ("西裤", "休闲裤", "阔腿裤", "裤装", "trousers", "pants")),
    ("t_shirt", ("t恤", "T恤", "短袖衫", "t-shirt", "tshirt", "tee")),
    (
        "shoes",
        ("运动鞋", "皮鞋", "靴子", "凉鞋", "鞋靴", "shoes", "sneakers", "boots"),
    ),
    (
        "activewear",
        ("运动服", "瑜伽服", "健身衣", "运动裤", "activewear", "leggings"),
    ),
    (
        "knitwear",
        ("针织衫", "毛衣", "开衫", "羊毛衫", "knitwear", "cardigan", "sweater"),
    ),
    ("jacket", ("外套", "夹克", "大衣", "风衣", "jacket", "coat")),
    ("accessories", ("配饰", "围巾", "帽子", "腰带", "accessories", "scarf")),
]

# ---------- 商品细分（面料 / 版型 / 精选档；长短仅用户陈述） ----------
FABRIC_CN = {
    "cotton": "棉",
    "cotton_stretch": "弹力棉",
    "polyester": "聚酯/涤纶",
    "wool": "羊毛",
    "silk": "丝绸",
    "linen": "亚麻",
    "denim": "牛仔",
    "blend": "混纺",
    "jersey": "针织面料",
}
FIT_CN = {
    "slim": "修身",
    "oversized": "宽松/oversize",
    "regular": "常规版型",
    "true_to_size": "正码版型",
}
LENGTH_CN = {
    "short": "短款",
    "midi": "中长款",
    "long": "长款",
}
LENGTH_BUYER_TIPS = {
    "short": "核对衣长/裙长厘米数与同身高晒图；短款重点看「显短、露腰、缩水后更短」。",
    "midi": "核对腰线到下摆长度；中长款看「显矮、卡腿、开叉位置」评价。",
    "long": "核对衣长/裙长与身高；长款看「拖地、开叉、走路绊脚」晒图。",
}
# 品牌/系列知识库路径（独立于主表；禁止据此宣称品牌退货率）
BRAND_LEXICON_CSV = BASE_DIR / "data" / "brand_lexicon.csv"
# 兼容旧别名结构（测试/附录）；匹配主路径改走 brand_lexicon.csv
PREMIUM_BRAND_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("拉夫劳伦", ("拉夫劳伦", "ralph lauren", "ralphlauren", "polo ralph lauren")),
    ("露露乐蒙", ("露露乐蒙", "lululemon", "lulu lemon")),
    ("耐克", ("耐克", "nike")),
    ("阿迪达斯", ("阿迪达斯", "adidas")),
    ("始祖鸟", ("始祖鸟", "arc'teryx", "arcteryx")),
    ("巴塔哥尼亚", ("巴塔哥尼亚", "patagonia")),
    ("加拿大鹅", ("加拿大鹅", "canada goose")),
    ("古驰", ("古驰", "gucci")),
    ("路易威登", ("路易威登", "louis vuitton", "louisvuitton")),
    ("香奈儿", ("香奈儿", "chanel")),
    ("迪奥", ("迪奥", "dior")),
    ("爱马仕", ("爱马仕", "hermes", "hermès")),
    ("普拉达", ("普拉达", "prada")),
    ("巴宝莉", ("巴宝莉", "burberry")),
)
MASS_BRAND_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("优衣库", ("优衣库", "uniqlo")),
    ("Zara", ("zara",)),
    ("H&M", ("h&m", "h & m")),
    ("希音", ("希音", "shein")),
    ("Gap", ("gap",)),
)
# 表内价为美元；界面用人民币。全库兜底阈值（品类未知时）
USD_CNY_RATE = 7.2
PRICE_PREMIUM_USD = 100.0
PRICE_MASS_USD = 80.0
PRICE_PREMIUM_CNY = PRICE_PREMIUM_USD * USD_CNY_RATE  # 720
PRICE_MASS_CNY = PRICE_MASS_USD * USD_CNY_RATE  # 576
# 分品类人民币档：低于 mass_max → 普通；不低于 premium_min → 精选；中间手选
# 校准：各品类 mass 的 p90 与 premium 的 p10（美元×7.2，取整到十元）
CATEGORY_PRICE_BANDS_CNY: dict[str, tuple[float, float]] = {
    "t_shirt": (340.0, 780.0),
    "lingerie": (420.0, 770.0),
    "accessories": (480.0, 750.0),
    "activewear": (560.0, 750.0),
    "trousers": (600.0, 750.0),
    "jeans": (650.0, 750.0),
    "knitwear": (670.0, 760.0),
    "dress": (690.0, 760.0),
    "shoes": (690.0, 760.0),
    "jacket": (710.0, 800.0),
}


def price_bands_cny(category: str | None) -> tuple[float, float]:
    """返回 (普通档上限, 精选档下限)，人民币。"""
    if category and str(category) in CATEGORY_PRICE_BANDS_CNY:
        return CATEGORY_PRICE_BANDS_CNY[str(category)]
    return (PRICE_MASS_CNY, PRICE_PREMIUM_CNY)
# 系列/货号场景 → 属性代理（非该系列专属退货率）
SERIES_LEXICON: dict[str, dict[str, Any]] = {
    "define": {
        "label": "Define 式修身压缩上衣",
        "fit_type": "slim",
        "is_premium": 1,
        "tips": (
            "压缩/修身上衣：对照胸围与袖笼评价，搜「偏小、勒腋下、起球」；"
            "短款再核对衣长厘米与同身高晒图。"
        ),
    },
    "align": {
        "label": "Align 式裸感裤/leggings",
        "fit_type": "slim",
        "is_premium": 1,
        "tips": "高弹贴体：看裆缝与腰头滑落评价；慎按常服裤码盲目选。",
    },
    "scuba": {
        "label": "Scuba 式卫衣/抓绒",
        "fit_type": "oversized",
        "is_premium": 1,
        "tips": "抓绒卫衣：看缩水、起球与实际厚度；宽松款按胸围而非习惯码。",
    },
    "wunder": {
        "label": "Wunder 式训练裤",
        "fit_type": "slim",
        "is_premium": 1,
        "tips": "训练紧身裤：核对腰头高度与深蹲是否滑腰；看「磨裆/透」评价。",
    },
    "swiftly": {
        "label": "Swiftly 式速干上衣",
        "fit_type": "slim",
        "is_premium": 1,
        "tips": "速干修身：看透色与袖长；运动出汗后是否黏身。",
    },
    "nulu": {
        "label": "Nulu 类裸感面料",
        "fabric": "jersey",
        "is_premium": 1,
        "tips": "裸感面料易起球/勾丝：优先看「起球、勾纱、耐穿」长评。",
    },
    "everlux": {
        "label": "Everlux 类训练面料",
        "fabric": "polyester",
        "is_premium": 1,
        "tips": "训练面料：看透汗、摩擦起球与洗涤缩水反馈。",
    },
}
CONCERN_OPTIONS: dict[str, str] = {
    "size_unstable": "尺码不准（偏大/偏小）",
    "looks_short": "显短 / 衣长不够",
    "compression": "太紧 / 压缩感不适",
    "shrink_pill": "缩水 / 起球",
    "color_diff": "色差 / 和图片不符",
}
CONCERN_TIPS: dict[str, str] = {
    "size_unstable": "评价搜索「偏大」「偏小」「版型」，对照常穿码与尺码表实测围度。",
    "looks_short": "看详情衣长厘米与同身高晒图；短款重点防「露腰、缩水后更短」。",
    "compression": "修身/压缩款看「勒、卡、闷」评价；可对比常规版型或放大一码策略。",
    "shrink_pill": "搜「缩水」「起球」「洗后」；优先看多次洗涤后的真实反馈。",
    "color_diff": "看自然光实拍与「色差」评价；别只信官方精修主图。",
}
MIN_SLICE_N = 40
RETURN_REASON_CN_LOCAL = {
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


@lru_cache(maxsize=1)
def _load_fashion_attr_frame() -> pd.DataFrame:
    if not FASHION_CSV.exists():
        return pd.DataFrame()
    cols = [
        "category",
        "fabric",
        "fit_type",
        "is_premium",
        "returned",
        "return_reason",
    ]
    return pd.read_csv(FASHION_CSV, usecols=cols)


@lru_cache(maxsize=1)
def _load_attribute_slices_table() -> pd.DataFrame:
    if not ATTRIBUTE_SLICES.exists():
        return pd.DataFrame()
    return pd.read_csv(ATTRIBUTE_SLICES)


def _kw_hit(raw: str, low: str, kw: str) -> bool:
    """中文子串；英文/数字要求整词（两侧非字母数字），降低短词误伤。"""
    if not kw:
        return False
    if not kw.isascii():
        return kw in raw
    esc = re.escape(kw.lower())
    return bool(re.search(rf"(?<![a-z0-9]){esc}(?![a-z0-9])", low))


@lru_cache(maxsize=1)
def load_brand_lexicon() -> pd.DataFrame:
    """读取 data/brand_lexicon.csv；缺失则空表。"""
    if not BRAND_LEXICON_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(BRAND_LEXICON_CSV)
    if "aliases" in df.columns:
        df = df.copy()
        df["alias_list"] = df["aliases"].fillna("").map(
            lambda s: [a.strip() for a in str(s).split("|") if a.strip()]
        )
    return df


def match_brand_suggestion(text: str | None) -> dict[str, Any] | None:
    """
    匹配品牌/系列知识库 → 建议勾选属性（不自动写入证据）。
    禁止把返回值当成该品牌在主表中的退货率。
    """
    raw = (text or "").strip()
    if not raw:
        return None
    low = raw.lower()
    df = load_brand_lexicon()
    if df.empty:
        return None
    # 长别名优先，减少短词误伤
    best: dict[str, Any] | None = None
    best_len = -1
    for row in df.itertuples(index=False):
        aliases = getattr(row, "alias_list", None) or []
        for alias in aliases:
            if not _kw_hit(raw, low, alias):
                continue
            if len(alias) < best_len:
                continue
            best_len = len(alias)
            tier = getattr(row, "tier_hint", None)
            fit = getattr(row, "fit_hint", None)
            fab = getattr(row, "fabric_hint", None)
            best = {
                "brand_id": str(getattr(row, "brand_id", "")),
                "matched_alias": alias,
                "tier_hint": (
                    int(tier) if tier is not None and str(tier).strip() != "" and not pd.isna(tier) else None
                ),
                "fit_hint": str(fit) if fit is not None and str(fit).strip() and not pd.isna(fit) else None,
                "fabric_hint": (
                    str(fab) if fab is not None and str(fab).strip() and not pd.isna(fab) else None
                ),
                "checklist_cn": str(getattr(row, "checklist_cn", "") or ""),
                "source_note": str(getattr(row, "source_note", "") or ""),
            }
    return best


def _match_brand_alias(
    raw: str, low: str, aliases: tuple[tuple[str, tuple[str, ...]], ...]
) -> str | None:
    """返回命中的规范品牌名；别名按长度降序匹配。"""
    ranked: list[tuple[int, str, str]] = []
    for canon, keys in aliases:
        for kw in keys:
            ranked.append((len(kw), canon, kw))
    for _, canon, kw in sorted(ranked, key=lambda x: x[0], reverse=True):
        if _kw_hit(raw, low, kw):
            return canon
    return None


def premium_from_price(
    price: float | None,
    *,
    currency: str = "CNY",
    category: str | None = None,
) -> dict[str, Any]:
    """
    用标价代理档次（与表内 is_premium 校准）。
    默认人民币；阈值按品类区分（T恤/内衣更低，外套更高）。
    """
    empty = {
        "is_premium": None,
        "note": "",
        "band": None,
        "price_cny": None,
        "mass_max_cny": None,
        "premium_min_cny": None,
        "category": category,
    }
    if price is None:
        return empty
    try:
        p_in = float(price)
    except (TypeError, ValueError):
        return empty
    if p_in <= 0 or pd.isna(p_in):
        return empty

    cur = (currency or "CNY").upper()
    if cur == "USD":
        p_usd = p_in
        p_cny = p_in * USD_CNY_RATE
    else:
        p_cny = p_in
        p_usd = p_in / USD_CNY_RATE

    mass_max, prem_min = price_bands_cny(category)
    cat_cn = CATEGORY_CN.get(str(category), str(category)) if category else "全库"
    base = {
        "price_cny": p_cny,
        "price_usd": p_usd,
        "mass_max_cny": mass_max,
        "premium_min_cny": prem_min,
        "category": category,
    }

    if p_cny >= prem_min:
        return {
            **base,
            "is_premium": 1,
            "band": "high",
            "note": (
                f"「{cat_cn}」标价约 ¥{p_cny:.0f} ≥¥{prem_min:.0f} → 按精选档代理"
                "（本品类价带校准，非品牌专属）"
            ),
        }
    if p_cny < mass_max:
        return {
            **base,
            "is_premium": 0,
            "band": "low",
            "note": (
                f"「{cat_cn}」标价约 ¥{p_cny:.0f} <¥{mass_max:.0f} → 按普通档代理"
                "（本品类价带校准，非品牌专属）"
            ),
        }
    return {
        **base,
        "is_premium": None,
        "band": "mid",
        "note": (
            f"「{cat_cn}」标价约 ¥{p_cny:.0f} 落在 ¥{mass_max:.0f}–¥{prem_min:.0f} "
            "中间带，请手动选档或结合品牌/材质。"
        ),
    }


def infer_category_from_text(text: str | None) -> str | None:
    """从备注推断服装细类码；无法判断则返回 None（不猜全库）。"""
    raw = (text or "").strip()
    if not raw:
        return None
    low = raw.lower()
    for code, keys in CATEGORY_INFER_PATTERNS:
        # 按关键词长度降序，减少短词误伤
        for kw in sorted(keys, key=len, reverse=True):
            if _kw_hit(raw, low, kw):
                return code
    return None


def parse_product_query(text: str | None) -> dict[str, Any]:
    """
    从用户商品描述里解析可对照字段。

    - 文案中的面料/版型/长短词：可直接识别（对应主表字段或核对提示）。
    - 品牌/系列：只进 ``brand_suggestion``，**不**自动写入 ``is_premium``；
      须用户在 UI 确认后才进入切片证据。
    """
    raw = (text or "").strip()
    low = raw.lower()
    out: dict[str, Any] = {
        "fabric": None,
        "fit_type": None,
        "is_premium": None,  # 仅用户显式确认或手选后由 UI 填入
        "length_hint": None,
        "brand_mention": None,
        "series_mention": None,
        "brand_suggestion": None,
        "inferred_category": None,
        "scenario_tips": [],
        "notes": [],
        "raw_query": raw,
    }
    if not raw:
        return out

    inferred = infer_category_from_text(raw)
    if inferred:
        out["inferred_category"] = inferred
        out["notes"].append(
            f"备注推断细类→{CATEGORY_CN.get(inferred, inferred)}（`{inferred}`）"
        )

    # 面料 / 版型 / 长短：仅当用户文案直接写出时识别（表内或核对字段）
    fabric_patterns: list[tuple[str, tuple[str, ...]]] = [
        ("cotton_stretch", ("弹力棉", "莱卡", "cotton stretch", "棉氨")),
        ("polyester", ("聚酯", "涤纶", "polyester", "化纤")),
        ("cotton", ("纯棉", "全棉", "棉质", "棉料", "棉混", "cotton")),
        ("wool", ("羊绒", "羊毛", "毛呢", "wool", "cashmere")),
        ("silk", ("真丝", "丝绸", "桑蚕丝", "silk")),
        ("linen", ("亚麻", "麻质", "linen", "麻料")),
        ("denim", ("牛仔布", "牛仔面料", "牛仔", "denim")),
        ("blend", ("混纺", "blend")),
        ("jersey", ("jersey", "汗布")),
    ]
    for code, keys in fabric_patterns:
        if any(_kw_hit(raw, low, k) for k in keys):
            out["fabric"] = code
            out["notes"].append(f"识别面料→{FABRIC_CN.get(code, code)}")
            break

    fit_patterns: list[tuple[str, tuple[str, ...]]] = [
        ("oversized", ("oversized", "oversize", "宽松", "廓形", "落肩")),
        ("slim", ("修身", "紧身", "slim", "收腰", "压缩")),
        ("true_to_size", ("正码", "标准版", "true to size", "tts")),
        ("regular", ("常规版", "常规版型", "regular")),
    ]
    for code, keys in fit_patterns:
        if any(_kw_hit(raw, low, k) for k in keys):
            out["fit_type"] = code
            out["notes"].append(f"识别版型→{FIT_CN.get(code, code)}")
            break

    length_patterns: list[tuple[str, tuple[str, ...]]] = [
        ("short", ("短款", "短裙", "短裤", "短上衣", "cropped", "crop")),
        ("long", ("长款", "长裙", "拖地", "加长", "ankle", "maxi")),
        ("midi", ("中长", "中长款", "midi", "及膝")),
    ]
    for code, keys in length_patterns:
        if any(_kw_hit(raw, low, k) for k in keys):
            out["length_hint"] = code
            out["notes"].append(
                f"识别长短→{LENGTH_CN.get(code, code)}（数据无长短字段，仅作核对提示）"
            )
            break

    # 品牌/系列知识库：只建议，不自动改 is_premium / 切片
    sug = match_brand_suggestion(raw)
    if sug:
        out["brand_suggestion"] = sug
        out["brand_mention"] = sug.get("matched_alias") or sug.get("brand_id")
        bid = str(sug.get("brand_id") or "")
        if bid.startswith("series_"):
            out["series_mention"] = bid.replace("series_", "", 1)
        tip = sug.get("checklist_cn")
        if tip:
            out["scenario_tips"].append(str(tip))
        out["notes"].append(
            f"识别「{out['brand_mention']}」→知识库建议（须确认后才写入档次/版型；"
            "非该品牌专属退货率）"
        )

    return out


def concern_tips_for(keys: list[str] | None) -> list[str]:
    tips: list[str] = []
    for k in keys or []:
        tip = CONCERN_TIPS.get(str(k))
        if tip:
            tips.append(f"{CONCERN_OPTIONS.get(str(k), k)}：{tip}")
    return tips


def category_note_conflict(
    current_category: str | None, inferred_category: str | None
) -> dict[str, Any]:
    """页顶/AI 品类与备注推断细类是否冲突。"""
    cur = str(current_category or "").strip() or None
    inf = str(inferred_category or "").strip() or None
    if not inf:
        return {
            "conflict": False,
            "current": cur,
            "inferred": None,
            "message": "",
        }
    if cur and cur == inf:
        return {
            "conflict": False,
            "current": cur,
            "inferred": inf,
            "message": "",
        }
    cur_cn = CATEGORY_CN.get(cur or "", cur or "（未选）")
    inf_cn = CATEGORY_CN.get(inf, inf)
    return {
        "conflict": True,
        "current": cur,
        "inferred": inf,
        "message": (
            f"备注更像【{inf_cn}】，当前 AI 品类却是【{cur_cn}】。"
            f"下列数字默认按【{cur_cn}】计算——可一键改用【{inf_cn}】数据。"
        ),
    }


def coverage_status(attrs: dict[str, Any] | None, attr_ev: dict[str, Any] | None) -> dict[str, Any]:
    """评估输入覆盖：能否落到可计算切片。"""
    attrs = attrs or {}
    attr_ev = attr_ev or {}
    has_fabric = bool(attrs.get("fabric"))
    has_fit = bool(attrs.get("fit_type"))
    has_prem = attrs.get("is_premium") is not None and str(attrs.get("is_premium")) != ""
    has_length = bool(attrs.get("length_hint"))
    has_mappable = has_fabric or has_fit or has_prem
    usable = [s for s in (attr_ev.get("slices") or []) if s.get("usable")]
    combo_ok = bool((attr_ev.get("combo") or {}).get("usable"))
    only_length = has_length and not has_mappable
    if usable or combo_ok:
        level = "partial" if only_length or not (has_fabric and has_fit) else "full"
        if has_fabric and has_fit and has_prem:
            level = "full"
        warn = ""
    elif only_length:
        level = "length_only"
        warn = (
            "目前主要识别到长短；表无衣长退货率。"
            "下列数字是本品类整体——请补选材质 / 版型 / 品牌档次。"
        )
    elif attrs.get("raw_query") and not has_mappable:
        level = "category_only"
        warn = (
            "备注里的品牌/货号未能落到可统计字段。"
            "请在上方补选材质、版型或品牌档次；否则建议只代表本品类整体。"
        )
    elif not has_mappable:
        level = "category_only"
        warn = "尚未选择材质/版型/档次——建议将偏本品类整体。请先勾选属性再生成。"
    else:
        level = "category_only"
        warn = "已选属性但切片样本不足，以下回退本品类整体。"
    return {
        "level": level,
        "warn": warn,
        "has_mappable": has_mappable,
        "only_length": only_length,
        "usable_slice_count": len(usable) + (1 if combo_ok else 0),
    }


def merge_product_attrs(
    parsed: dict[str, Any] | None,
    *,
    fabric: str | None = None,
    fit_type: str | None = None,
    is_premium: int | None = None,
    length_hint: str | None = None,
) -> dict[str, Any]:
    """手动下拉优先于文本解析；空值保留解析结果。"""
    base = dict(parsed or parse_product_query(None))
    notes = list(base.get("notes") or [])
    if fabric:
        base["fabric"] = fabric
        notes.append(f"手动选择面料→{FABRIC_CN.get(fabric, fabric)}")
    if fit_type:
        base["fit_type"] = fit_type
        notes.append(f"手动选择版型→{FIT_CN.get(fit_type, fit_type)}")
    if is_premium is not None:
        base["is_premium"] = int(is_premium)
        notes.append(
            "手动选择档次→精选/高价" if int(is_premium) == 1 else "手动选择档次→普通价位"
        )
    if length_hint:
        base["length_hint"] = length_hint
        notes.append(
            f"手动选择长短→{LENGTH_CN.get(length_hint, length_hint)}"
            "（无字段，仅核对提示）"
        )
    # 去重保序
    seen: set[str] = set()
    uniq: list[str] = []
    for n in notes:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    base["notes"] = uniq
    return base


def _top_reasons_str(ret_df: pd.DataFrame, n: int = 3) -> str:
    if ret_df is None or ret_df.empty:
        return ""
    mapped = ret_df["return_reason"].map(
        lambda x: RETURN_REASON_CN_LOCAL.get(str(x).lower(), str(x))
    )
    mapped = mapped[mapped != "未退货"]
    if mapped.empty:
        return ""
    tot = int(len(mapped)) or 1
    vc = mapped.value_counts().head(n)
    return "；".join(f"{k}({v / tot:.1%})" for k, v in vc.items())


def _slice_stats(
    sub: pd.DataFrame,
    *,
    label: str,
    dim: str,
    value: str,
    baseline_rate: float | None,
) -> dict[str, Any] | None:
    n = int(len(sub))
    if n < MIN_SLICE_N:
        return {
            "dim": dim,
            "value": value,
            "label": label,
            "n_orders": n,
            "n_returned": int(sub["returned"].sum()) if n else 0,
            "return_rate": float(sub["returned"].mean()) if n else None,
            "top_return_reasons": "",
            "vs_category_plain": f"{label}样本仅 {n} 单，低于展示门槛 {MIN_SLICE_N}，改用本品类整体。",
            "usable": False,
        }
    rate = float(sub["returned"].mean())
    n_ret = int(sub["returned"].sum())
    top = _top_reasons_str(sub[sub["returned"] == 1])
    if baseline_rate is None or pd.isna(baseline_rate):
        vs = f"{label}退货率 {_pct(rate)}（本品类内切片）"
    else:
        diff_pp = (rate - float(baseline_rate)) * 100.0
        if abs(diff_pp) < 1.0:
            vs = (
                f"{label}退货率 {_pct(rate)}，与本品类整体 {_pct(baseline_rate)} 接近"
            )
        elif rate > float(baseline_rate):
            vs = (
                f"{label}退货率 {_pct(rate)}，比本品类整体 {_pct(baseline_rate)} "
                f"高约 {diff_pp:.1f} 个百分点"
            )
        else:
            vs = (
                f"{label}退货率 {_pct(rate)}，比本品类整体 {_pct(baseline_rate)} "
                f"低约 {abs(diff_pp):.1f} 个百分点"
            )
    return {
        "dim": dim,
        "value": value,
        "label": label,
        "n_orders": n,
        "n_returned": n_ret,
        "return_rate": rate,
        "top_return_reasons": top,
        "vs_category_plain": vs,
        "usable": True,
    }


def _slice_from_offline(
    category: str,
    dim: str,
    value: str,
    *,
    label: str,
    baseline_rate: float | None,
) -> dict[str, Any] | None:
    """优先读预聚合 attribute_return_slices.csv。"""
    tab = _load_attribute_slices_table()
    if tab.empty:
        return None
    hit = tab[
        (tab["category"].astype(str) == str(category))
        & (tab["dim"].astype(str) == str(dim))
        & (tab["value"].astype(str) == str(value))
    ]
    if hit.empty:
        return None
    r = hit.iloc[0]
    n = int(r["n_orders"])
    rate = float(r["return_rate"]) if pd.notna(r["return_rate"]) else None
    top = str(r.get("top_return_reasons") or "")
    n_ret = int(r["n_returned"]) if pd.notna(r.get("n_returned")) else 0
    if n < MIN_SLICE_N:
        return {
            "dim": dim,
            "value": value,
            "label": label,
            "n_orders": n,
            "n_returned": n_ret,
            "return_rate": rate,
            "top_return_reasons": top,
            "vs_category_plain": (
                f"{label}样本仅 {n} 单，低于展示门槛 {MIN_SLICE_N}，改用本品类整体。"
            ),
            "usable": False,
            "source": "attribute_return_slices.csv",
        }
    if baseline_rate is None or rate is None or pd.isna(baseline_rate):
        vs = f"{label}退货率 {_pct(rate)}（本品类内切片）"
    else:
        diff_pp = (float(rate) - float(baseline_rate)) * 100.0
        if abs(diff_pp) < 1.0:
            vs = f"{label}退货率 {_pct(rate)}，与本品类整体 {_pct(baseline_rate)} 接近"
        elif float(rate) > float(baseline_rate):
            vs = (
                f"{label}退货率 {_pct(rate)}，比本品类整体 {_pct(baseline_rate)} "
                f"高约 {diff_pp:.1f} 个百分点"
            )
        else:
            vs = (
                f"{label}退货率 {_pct(rate)}，比本品类整体 {_pct(baseline_rate)} "
                f"低约 {abs(diff_pp):.1f} 个百分点"
            )
    return {
        "dim": dim,
        "value": value,
        "label": label,
        "n_orders": n,
        "n_returned": n_ret,
        "return_rate": rate,
        "top_return_reasons": top,
        "vs_category_plain": vs,
        "usable": True,
        "source": "attribute_return_slices.csv",
    }


def build_attribute_evidence(
    category: str | None,
    attrs: dict[str, Any] | None,
) -> dict[str, Any]:
    """按面料/版型/精选档在品类内切片；长短仅提示。优先离线切片表。"""
    attrs = attrs or {}
    scenario_tips = list(attrs.get("scenario_tips") or [])
    concern_tips = concern_tips_for(attrs.get("concerns"))
    empty: dict[str, Any] = {
        "available": False,
        "slices": [],
        "combo": None,
        "length_hint": attrs.get("length_hint"),
        "length_tip": LENGTH_BUYER_TIPS.get(str(attrs.get("length_hint") or ""), ""),
        "brand_mention": attrs.get("brand_mention"),
        "series_mention": attrs.get("series_mention"),
        "scenario_tips": scenario_tips,
        "concern_tips": concern_tips,
        "notes": list(attrs.get("notes") or []),
        "boundary_note": (
            "细分来自 fashion_returns_master 的 fabric / fit_type / is_premium"
            "（可经 attribute_return_slices 预聚合）；"
            "无品牌名、无衣长字段。提到具体品牌/系列时按档次或版型代理，"
            "不是该品牌专属退货率。"
        ),
    }
    if not category:
        empty["coverage"] = coverage_status(attrs, empty)
        return empty
    df = _load_fashion_attr_frame()
    if df.empty and _load_attribute_slices_table().empty:
        empty["notes"] = empty["notes"] + ["缺 fashion CSV / 切片表，无法细分"]
        empty["coverage"] = coverage_status(attrs, empty)
        return empty

    cat_df = (
        df[df["category"].astype(str) == str(category)]
        if not df.empty
        else pd.DataFrame()
    )
    if not cat_df.empty:
        cat_rate = float(cat_df["returned"].mean())
    else:
        # 仅离线表：本品类平均用单维切片推不稳，回退 category_level_summary
        cat_row = _load_category_row(str(category))
        cat_rate = float(cat_row["return_rate"]) if cat_row else None

    slices: list[dict[str, Any]] = []

    def _resolve_slice(dim: str, value: str, label: str) -> dict[str, Any] | None:
        off = _slice_from_offline(
            str(category), dim, value, label=label, baseline_rate=cat_rate
        )
        if off is not None:
            return off
        if cat_df.empty:
            return None
        if dim == "fabric":
            sub = cat_df[cat_df["fabric"].astype(str) == str(value)]
        elif dim == "fit_type":
            sub = cat_df[cat_df["fit_type"].astype(str) == str(value)]
        elif dim == "is_premium":
            sub = cat_df[cat_df["is_premium"].astype(int) == int(value)]
        else:
            return None
        st = _slice_stats(
            sub, label=label, dim=dim, value=str(value), baseline_rate=cat_rate
        )
        if st:
            st["source"] = "fashion_returns_master.csv(runtime)"
        return st

    fabric = attrs.get("fabric")
    if fabric:
        st = _resolve_slice("fabric", str(fabric), f"{FABRIC_CN.get(str(fabric), fabric)}面料")
        if st:
            slices.append(st)

    fit = attrs.get("fit_type")
    if fit:
        st = _resolve_slice("fit_type", str(fit), FIT_CN.get(str(fit), str(fit)))
        if st:
            slices.append(st)

    prem = attrs.get("is_premium")
    if prem is not None and str(prem) != "":
        prem_i = int(prem)
        label = "精选/高价档" if prem_i == 1 else "普通价位档"
        if attrs.get("brand_mention"):
            label = f"{label}（品牌词「{attrs['brand_mention']}」代理）"
        st = _resolve_slice("is_premium", str(prem_i), label)
        if st:
            slices.append(st)

    combo = None
    combo_bits: list[str] = []
    combo_val_parts: list[str] = []
    if fabric:
        combo_bits.append(FABRIC_CN.get(str(fabric), str(fabric)))
        combo_val_parts.append(f"fabric={fabric}")
    if fit:
        combo_bits.append(FIT_CN.get(str(fit), str(fit)))
        combo_val_parts.append(f"fit_type={fit}")
    if prem is not None and str(prem) != "":
        combo_bits.append("精选档" if int(prem) == 1 else "普通档")
        combo_val_parts.append(f"is_premium={int(prem)}")
    if len(combo_bits) >= 2:
        combo_value = "|".join(combo_val_parts)
        off = _slice_from_offline(
            str(category),
            "combo",
            combo_value,
            label="+".join(combo_bits),
            baseline_rate=cat_rate,
        )
        if off is not None:
            combo = off
        elif not cat_df.empty:
            mask = pd.Series(True, index=cat_df.index)
            if fabric:
                mask &= cat_df["fabric"].astype(str) == str(fabric)
            if fit:
                mask &= cat_df["fit_type"].astype(str) == str(fit)
            if prem is not None and str(prem) != "":
                mask &= cat_df["is_premium"].astype(int) == int(prem)
            combo = _slice_stats(
                cat_df[mask],
                label="+".join(combo_bits),
                dim="combo",
                value=combo_value,
                baseline_rate=cat_rate,
            )
            if combo:
                combo["source"] = "fashion_returns_master.csv(runtime)"

    usable = [s for s in slices if s.get("usable")]
    empty.update(
        {
            "available": bool(usable or (combo and combo.get("usable"))),
            "slices": slices,
            "combo": combo,
            "category_return_rate": cat_rate,
            "length_hint": attrs.get("length_hint"),
            "length_tip": LENGTH_BUYER_TIPS.get(
                str(attrs.get("length_hint") or ""), ""
            ),
            "brand_mention": attrs.get("brand_mention"),
            "series_mention": attrs.get("series_mention"),
            "scenario_tips": scenario_tips,
            "concern_tips": concern_tips,
            "notes": list(attrs.get("notes") or []),
        }
    )
    empty["coverage"] = coverage_status(attrs, empty)
    return empty


def build_layered_readout(evidence: dict[str, Any] | None) -> dict[str, Any]:
    """三层读数：大类基线 / 可用切片 / 无字段声明+场景清单。"""
    evidence = evidence or {}
    cat = evidence.get("category_evidence") or {}
    attr_ev = evidence.get("attribute_evidence") or {}
    cov = attr_ev.get("coverage") or coverage_status(
        evidence.get("product_attrs"), attr_ev
    )
    layer1 = {
        "title": "① 本品类基线",
        "plain": cat.get("vs_overall_plain") or "",
        "return_rate": cat.get("return_rate"),
        "gap_share": cat.get("gap_share_among_returns"),
        "top_return_reasons": cat.get("top_return_reasons") or "",
        "category_cn": cat.get("category_cn") or "该品类",
    }
    usable = [s for s in (attr_ev.get("slices") or []) if s.get("usable")]
    combo = attr_ev.get("combo") if (attr_ev.get("combo") or {}).get("usable") else None
    layer2_items = []
    if combo:
        layer2_items.append(combo)
    layer2_items.extend(usable)
    layer2 = {
        "title": "② 你勾选的属性切片",
        "items": layer2_items,
        "empty_note": (
            "暂无可用属性切片（未选或样本不足）——数字请看①本品类基线。"
        ),
    }
    layer3_bits: list[str] = []
    if attr_ev.get("brand_mention"):
        layer3_bits.append(
            f"品牌词「{attr_ev['brand_mention']}」：主表无品牌字段，"
            "仅按精选/价位档代理，不是该品牌专属退货率。"
        )
    if attr_ev.get("series_mention"):
        meta = SERIES_LEXICON.get(str(attr_ev["series_mention"]), {})
        layer3_bits.append(
            f"系列场景「{meta.get('label', attr_ev['series_mention'])}」："
            "无系列专属统计，以下为场景核对清单。"
        )
    if attr_ev.get("length_tip"):
        layer3_bits.append(
            f"长短（无退货率字段）：{attr_ev['length_tip']}"
        )
    for tip in attr_ev.get("scenario_tips") or []:
        layer3_bits.append(f"场景清单：{tip}")
    for tip in attr_ev.get("concern_tips") or []:
        layer3_bits.append(f"你担心的点：{tip}")
    layer3 = {
        "title": "③ 表外声明 + 场景避雷清单",
        "items": layer3_bits,
        "empty_note": "无额外品牌/系列/长短声明。",
    }
    return {
        "coverage": cov,
        "layer1": layer1,
        "layer2": layer2,
        "layer3": layer3,
    }


def _pct(x: float | None, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    return f"{100.0 * float(x):.{digits}f}%"


def _load_overall_return_rate() -> float | None:
    """全库服装/时尚订单退货率，作访客读数参照。"""
    if CATEGORY_SUMMARY.exists():
        df = pd.read_csv(CATEGORY_SUMMARY)
        n = float(df["n_orders"].sum())
        nr = float(df["n_returned"].sum())
        if n > 0:
            return nr / n
    if FASHION_CSV.exists():
        df = pd.read_csv(FASHION_CSV, usecols=["returned"])
        return float(df["returned"].mean())
    return None


def describe_vs_overall(
    rate: float | None, overall: float | None, *, subject: str = "该品类"
) -> str:
    """把退货率翻译成相对全库的人话。"""
    if rate is None or overall is None or pd.isna(rate) or pd.isna(overall):
        return "暂无全库对照，请结合 Top 退货原因理解。"
    rate_f, overall_f = float(rate), float(overall)
    diff_pp = (rate_f - overall_f) * 100.0
    if abs(diff_pp) < 1.0:
        return (
            f"{subject}退货率 {_pct(rate_f)}，与全库平均 {_pct(overall_f)} 接近"
            "——属于中等水平，下单前仍建议核对尺码/版型。"
        )
    if rate_f > overall_f:
        return (
            f"{subject}退货率 {_pct(rate_f)}，比全库平均 {_pct(overall_f)} "
            f"高出约 {diff_pp:.1f} 个百分点——**偏高**，下单前更要核对尺码与评价。"
        )
    return (
        f"{subject}退货率 {_pct(rate_f)}，比全库平均 {_pct(overall_f)} "
        f"低约 {abs(diff_pp):.1f} 个百分点——相对好一些，但仍可能因尺码/版型退货。"
    )


def _load_category_row(category: str) -> dict[str, Any] | None:
    if CATEGORY_SUMMARY.exists():
        df = pd.read_csv(CATEGORY_SUMMARY)
        hit = df[df["category"].astype(str) == str(category)]
        if len(hit):
            r = hit.iloc[0]
            return {
                "category": str(r["category"]),
                "category_cn": CATEGORY_CN.get(
                    str(category), str(r.get("category_cn", category))
                ),
                "n_orders": int(r["n_orders"]),
                "n_returned": int(r["n_returned"]),
                "return_rate": float(r["return_rate"]),
                "gap_share_among_returns": float(r["gap_share_among_returns"]),
                "top_return_reasons": str(r.get("top_return_reasons", "")),
                "is_high_return": bool(r.get("is_high_return", False)),
                "is_gap_dominant": bool(r.get("is_gap_dominant", False)),
                "high_and_gap_driven": bool(r.get("high_and_gap_driven", False)),
                "source": "category_level_summary.csv",
            }

    # 回退：现场从 fashion CSV 聚合
    if not FASHION_CSV.exists():
        return None
    from returns_analysis import ECT_GAP_REASONS, map_reason

    df = pd.read_csv(
        FASHION_CSV, usecols=["category", "returned", "return_reason"]
    )
    g = df[df["category"].astype(str) == str(category)]
    if g.empty:
        return None
    ret = g[g["returned"] == 1]
    n = len(g)
    n_ret = len(ret)
    gap_share = (
        float(ret["return_reason"].astype(str).str.lower().isin(ECT_GAP_REASONS).mean())
        if n_ret
        else float("nan")
    )
    reason_cn = ret["return_reason"].map(
        lambda x: map_reason(x) or "其他"
    )
    top = reason_cn.value_counts().head(3)
    top_str = "；".join(f"{k}({v / n_ret:.1%})" for k, v in top.items()) if n_ret else ""
    return {
        "category": str(category),
        "category_cn": CATEGORY_CN.get(str(category), str(category)),
        "n_orders": int(n),
        "n_returned": int(n_ret),
        "return_rate": float(g["returned"].mean()),
        "gap_share_among_returns": gap_share,
        "top_return_reasons": top_str,
        "is_high_return": False,
        "is_gap_dominant": bool(gap_share >= 0.8) if pd.notna(gap_share) else False,
        "source": "fashion_returns_master.csv(runtime)",
    }


def _load_behavior_macro() -> dict[str, Any] | None:
    """行为侧宏观风险背景（匿名漏斗；可展示则返回）。"""
    out: dict[str, Any] = {
        "available": False,
        "scope_note": (
            "匿名品类宏观漏斗（UserBehavior），不与服装中文品类强行对齐"
        ),
    }
    if USER_CONVERSION.exists():
        r = pd.read_csv(USER_CONVERSION).iloc[0]
        out.update(
            {
                "available": True,
                "n_users": int(r.get("n_users", 0)),
                "cart_to_buy_rate": float(r.get("cart_to_buy_rate", float("nan"))),
                "cart_abandon_rate": float(r.get("cart_abandon_rate", float("nan"))),
                "fav_to_buy_rate": float(r.get("fav_to_buy_rate", float("nan"))),
                "median_cart_to_buy_hours": float(
                    r.get("median_cart_to_buy_hours", float("nan"))
                ),
                "source": "user_level_conversion_stats.csv",
            }
        )
        return out

    if USER_FUNNEL_EVIDENCE.exists():
        ev = pd.read_csv(USER_FUNNEL_EVIDENCE).set_index("evidence_id")
        def v(eid: str) -> float:
            return float(ev.loc[eid, "value"]) if eid in ev.index else float("nan")

        out.update(
            {
                "available": True,
                "cart_abandon_rate": v("E1_cart_abandon_rate"),
                "cart_to_buy_rate": v("E2_cart_to_buy_rate"),
                "fav_to_buy_rate": v("E3_fav_to_buy_rate"),
                "median_cart_to_buy_hours": v("E4_median_cart_to_buy_hours"),
                "source": "user_level_funnel_evidence.csv",
            }
        )
        return out
    return out


def build_structured_evidence(
    category: str | None,
    *,
    product_query: str | None = None,
    attrs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """组装当前品类 + 可选商品细分的结构化证据包。"""
    cat = _load_category_row(category) if category else None
    behavior = _load_behavior_macro()
    overall = _load_overall_return_rate()
    if cat is not None and overall is not None:
        cat = dict(cat)
        cat["overall_return_rate"] = float(overall)
        cat["vs_overall_plain"] = describe_vs_overall(
            float(cat["return_rate"]),
            float(overall),
            subject=str(cat.get("category_cn") or "该品类"),
        )
    resolved_attrs = attrs
    if resolved_attrs is None and product_query:
        resolved_attrs = parse_product_query(product_query)
    attr_ev = build_attribute_evidence(category, resolved_attrs)
    return {
        "category_evidence": cat,
        "product_attrs": resolved_attrs or {},
        "attribute_evidence": attr_ev,
        "behavior_macro_risk": behavior,
        "benchmarks": {
            "overall_return_rate": overall,
            "overall_note": "fashion_returns_master 全库（10 个服装/时尚细类）平均退货率",
        },
        "data_boundary": {
            "returns_side": (
                "fashion_returns_master 服装/时尚品类；可按 fabric/fit_type/is_premium 细分；"
                "无独立品牌名与衣长字段。本表呈教学订单表特征，结论不外推到真实品牌或淘宝订单"
            ),
            "behavior_side": "UserBehavior 匿名 category_id 宏观漏斗，不与中文服装品类硬对齐",
        },
    }


def evidence_to_display_rows(evidence: dict[str, Any]) -> pd.DataFrame:
    """供 Streamlit 表格展示。"""
    rows: list[dict[str, str]] = []
    cat = evidence.get("category_evidence")
    if cat:
        rows.extend(
            [
                {"区块": "退货品类", "字段": "品类", "值": cat["category_cn"]},
                {"区块": "退货品类", "字段": "样本量(订单)", "值": f"{cat['n_orders']:,}"},
                {"区块": "退货品类", "字段": "退货量", "值": f"{cat['n_returned']:,}"},
                {"区块": "退货品类", "字段": "退货率", "值": _pct(cat["return_rate"])},
                {
                    "区块": "对照",
                    "字段": "全库平均退货率",
                    "值": _pct(cat.get("overall_return_rate")),
                },
                {
                    "区块": "对照",
                    "字段": "这意味着什么",
                    "值": cat.get("vs_overall_plain") or "—",
                },
                {
                    "区块": "退货品类",
                    "字段": "到手不符占比（期望落差）",
                    "值": _pct(cat["gap_share_among_returns"]),
                },
                {
                    "区块": "退货品类",
                    "字段": "Top 退货原因",
                    "值": cat["top_return_reasons"] or "—",
                },
                {
                    "区块": "退货品类",
                    "字段": "高退货∧落差主导",
                    "值": (
                        "是"
                        if cat.get("high_and_gap_driven")
                        or (cat.get("is_high_return") and cat.get("is_gap_dominant"))
                        else (
                            "落差主导"
                            if cat.get("is_gap_dominant")
                            else "否"
                        )
                    ),
                },
            ]
        )
    else:
        rows.append(
            {"区块": "退货品类", "字段": "状态", "值": "无可用品类证据（缺汇总表/CSV）"}
        )

    attr_ev = evidence.get("attribute_evidence") or {}
    for note in attr_ev.get("notes") or []:
        rows.append({"区块": "商品识别", "字段": "解析", "值": str(note)})
    for sl in attr_ev.get("slices") or []:
        rows.append(
            {
                "区块": "商品细分",
                "字段": sl.get("label") or sl.get("dim") or "切片",
                "值": (
                    f"n={sl.get('n_orders')}；退货率 {_pct(sl.get('return_rate'))}；"
                    f"{sl.get('vs_category_plain') or ''}"
                    + (
                        f"；Top {sl.get('top_return_reasons')}"
                        if sl.get("top_return_reasons")
                        else ""
                    )
                ),
            }
        )
    combo = attr_ev.get("combo")
    if combo:
        rows.append(
            {
                "区块": "商品细分",
                "字段": f"组合：{combo.get('label')}",
                "值": (
                    f"n={combo.get('n_orders')}；退货率 {_pct(combo.get('return_rate'))}；"
                    f"{combo.get('vs_category_plain') or ''}"
                ),
            }
        )
    if attr_ev.get("length_hint"):
        rows.append(
            {
                "区块": "商品细分",
                "字段": f"长短（用户陈述·{LENGTH_CN.get(str(attr_ev['length_hint']), attr_ev['length_hint'])}）",
                "值": attr_ev.get("length_tip")
                or "数据无衣长字段，仅作核对提示，无专属退货率",
            }
        )
    if attr_ev.get("boundary_note"):
        rows.append(
            {"区块": "数据边界", "字段": "细分说明", "值": str(attr_ev["boundary_note"])}
        )

    beh = evidence.get("behavior_macro_risk") or {}
    if beh.get("available"):
        rows.extend(
            [
                {
                    "区块": "行为宏观(匿名)",
                    "字段": "范围",
                    "值": beh.get("scope_note", "—"),
                },
                {
                    "区块": "行为宏观(匿名)",
                    "字段": "用户级 cart 弃单率",
                    "值": _pct(beh.get("cart_abandon_rate")),
                },
                {
                    "区块": "行为宏观(匿名)",
                    "字段": "cart→buy 转化率",
                    "值": _pct(beh.get("cart_to_buy_rate")),
                },
                {
                    "区块": "行为宏观(匿名)",
                    "字段": "fav→buy 转化率",
                    "值": _pct(beh.get("fav_to_buy_rate")),
                },
                {
                    "区块": "行为宏观(匿名)",
                    "字段": "cart→buy 中位间隔",
                    "值": (
                        f"{float(beh['median_cart_to_buy_hours']):.1f} 小时"
                        if beh.get("median_cart_to_buy_hours") is not None
                        and pd.notna(beh.get("median_cart_to_buy_hours"))
                        else "—"
                    ),
                },
            ]
        )
    else:
        rows.append(
            {
                "区块": "行为宏观(匿名)",
                "字段": "状态",
                "值": "暂不可展示（缺 user_level_conversion_stats / funnel_evidence）",
            }
        )
    return pd.DataFrame(rows)


def format_structured_prompt(evidence: dict[str, Any]) -> str:
    """把证据格式化为 LLM user prompt（结构化 + 固定 JSON 输出契约）。"""
    cat = evidence.get("category_evidence")
    beh = evidence.get("behavior_macro_risk") or {}
    boundary = evidence.get("data_boundary") or {}

    cat_code = str(cat.get("category") or "") if cat else ""
    cat_cn = str(cat.get("category_cn") or "该品类") if cat else "该品类"
    buyer_hint = CATEGORY_BUYER_HINTS.get(cat_code, "对照尺码表、同身材晒图与「偏大/偏小」评价。")

    lines = [
        "读者是准备下单的普通买家。请基于【结构化证据】分析，并严格区分：",
        "- 事前预警（pre_purchase_risk）：下单前要警惕什么；以【本品类】风险为主。",
        "  行为宏观漏斗最多用半句作「全站很多人会犹豫」的背景，",
        "  不得写成「本服装品类弃单率」，不得用同一套宏观数字撑满全文。",
        "- 事后归因（post_purchase_disconfirmation）：买回家后，到手和买之前想的不一样",
        "  （尺码偏大或偏小、版型、颜色或质量；可点一次「研究里叫期望落差」）。",
        "  须点名本品类退货率相对全库、到手不符占比或 Top 原因。",
        "  不要把「偏大」和「偏小」写成同一批货的质量问题：那是不同买家相对自己常穿码的两种对不上。",
        "不得编造证据中未出现的数字；换品类时建议内容必须能区分开。",
        "",
        "【数据边界】",
        f"- 退货侧：{boundary.get('returns_side', '—')}",
        f"- 行为侧：{boundary.get('behavior_side', '—')}",
        "",
        "【退货品类证据｜事后归因主证据 + 建议必须锚定于此】",
    ]
    if cat:
        lines.extend(
            [
                f"- 品类：{cat_cn}（`{cat_code}`）",
                f"- 样本量：{cat['n_orders']} 单；退货 {cat['n_returned']} 单",
                f"- 退货率：{_pct(cat['return_rate'])}",
                f"- 全库平均退货率（对照）：{_pct(cat.get('overall_return_rate'))}",
                f"- 对照解读：{cat.get('vs_overall_plain') or '—'}",
                f"- 到手不符占比（研究称期望落差，退货原因中）：{_pct(cat['gap_share_among_returns'])}",
                f"- Top 退货原因：{cat['top_return_reasons'] or '—'}",
                f"- 本品类买家核对重点（请融入建议，勿原文照抄）：{buyer_hint}",
                f"- 是否高退货：{'是' if cat.get('is_high_return') else '否'}；"
                f"是否落差主导：{'是' if cat.get('is_gap_dominant') else '否'}",
            ]
        )
    else:
        lines.append("- （缺失）无品类退货汇总；事后归因请写「证据不足」。")

    attr_ev = evidence.get("attribute_evidence") or {}
    attrs = evidence.get("product_attrs") or {}
    cov = attr_ev.get("coverage") or {}
    lines.extend(
        [
            "",
            "【输出必须分三层｜禁止把大类数字说成该品牌/该货号专属】",
            "① 本品类基线（可引用退货率/落差/Top）；"
            "② 可用属性切片（有则必须引用）；"
            "③ 表外声明：品牌/系列/长短无专属退货率，只给核对清单。",
            "",
            "【商品细分证据｜禁止只复述大类】",
            f"- 边界：{attr_ev.get('boundary_note') or '—'}",
            f"- 覆盖状态：{cov.get('level') or '—'}；告警：{cov.get('warn') or '无'}",
        ]
    )
    if attrs.get("raw_query"):
        lines.append(f"- 用户备注：{attrs.get('raw_query')}")
    for note in attr_ev.get("notes") or []:
        lines.append(f"- 识别：{note}")
    usable_slices = [s for s in (attr_ev.get("slices") or []) if s.get("usable")]
    weak_slices = [s for s in (attr_ev.get("slices") or []) if not s.get("usable")]
    if usable_slices:
        for sl in usable_slices:
            lines.append(
                f"- 可用切片「{sl.get('label')}」：n={sl.get('n_orders')}，"
                f"退货率 {_pct(sl.get('return_rate'))}；"
                f"{sl.get('vs_category_plain') or ''}；"
                f"Top原因：{sl.get('top_return_reasons') or '—'}"
            )
    for sl in weak_slices:
        lines.append(
            f"- 样本不足切片「{sl.get('label')}」：n={sl.get('n_orders')}，"
            f"{sl.get('vs_category_plain') or '改用大类'}"
        )
    combo = attr_ev.get("combo")
    if combo:
        if combo.get("usable"):
            lines.append(
                f"- 组合切片「{combo.get('label')}」：n={combo.get('n_orders')}，"
                f"退货率 {_pct(combo.get('return_rate'))}；"
                f"{combo.get('vs_category_plain') or ''}；"
                f"Top原因：{combo.get('top_return_reasons') or '—'}"
            )
        else:
            lines.append(
                f"- 组合切片样本不足（n={combo.get('n_orders')}）："
                f"{combo.get('vs_category_plain') or ''}"
            )
    if attr_ev.get("length_hint"):
        lines.append(
            f"- 长短（用户陈述，无退货率字段）："
            f"{LENGTH_CN.get(str(attr_ev['length_hint']), attr_ev['length_hint'])}；"
            f"核对提示：{attr_ev.get('length_tip') or '对照衣长厘米与同身高晒图'}"
        )
    for tip in attr_ev.get("scenario_tips") or []:
        lines.append(f"- 系列/场景清单：{tip}")
    for tip in attr_ev.get("concern_tips") or []:
        lines.append(f"- 用户担心：{tip}")
    if not usable_slices and not (combo and combo.get("usable")):
        lines.append(
            "- （无可用切片）事后归因必须明确写「以下为品类整体，非该品牌/货号专属」；"
            "避雷要点改用场景清单与尺码/衣长核对，勿编造品牌退货率。"
        )
    else:
        lines.append(
            "- 写作要求：事后归因先写大类一句，再写至少 1 条可用细分；"
            "若有品牌词，须写明「按精选/普通档代理，非该品牌专属」；"
            "有长短/场景清单时，suggestion 至少 1 条落地对应核对。"
        )

    lines.extend(["", "【行为侧宏观风险背景｜仅作事前一句背景，勿主导三条建议】"])
    if beh.get("available"):
        lines.extend(
            [
                f"- 声明：{beh.get('scope_note', '匿名宏观漏斗')}",
                f"- 用户级 cart 弃单率：{_pct(beh.get('cart_abandon_rate'))}",
                f"- 用户级 cart→buy：{_pct(beh.get('cart_to_buy_rate'))}",
                f"- 用户级 fav→buy：{_pct(beh.get('fav_to_buy_rate'))}",
                (
                    f"- cart→buy 决策间隔中位数："
                    f"{float(beh['median_cart_to_buy_hours']):.1f} 小时"
                    if beh.get("median_cart_to_buy_hours") is not None
                    and pd.notna(beh.get("median_cart_to_buy_hours"))
                    else "- cart→buy 决策间隔中位数：—"
                ),
            ]
        )
    else:
        lines.append("- （不可展示）行为宏观证据缺失；事前预警勿臆造转化率。")

    schema = {
        "pre_purchase_risk": (
            f"string，1-2句，买家口吻；先点 {cat_cn} 下单前风险，"
            "宏观弃单最多半句背景"
        ),
        "post_purchase_disconfirmation": (
            f"string，1-2句；必须出现 {cat_cn} 的退货率/落差/Top原因之一，"
            "并说明相对全库高低"
        ),
        "suggestion": [
            "买家可执行动作1（含品类特有核对点）",
            "买家可执行动作2",
            "买家可执行动作3",
        ],
        "evidence_used": ["string，列出实际用到的证据短摘"],
    }
    lines.extend(
        [
            "",
            "【输出格式｜必须】",
            "只输出如下 JSON（字段名固定，不要增删字段，不要代码围栏）：",
            json.dumps(schema, ensure_ascii=False, indent=2),
            "suggestion 必须恰好 3 条，且须同时满足：",
            f"1) 明确写到「{cat_cn}」或该品类特有核对动作（鞋≠裙≠配饰）；",
            "2) 面向买家当场能做的事（看评价关键词/量尺寸/比常穿码），禁止商家运营话术；",
            "3) 至少 1 条点明相对全库或相对本品类切片偏高/接近/偏低（若有对照）；",
            "4) 不要三条都只重复「看尺码表」而无品类/材质/版型差异；",
            "5) 有细分切片时，至少 1 条直接针对该面料/版型/档次或长短核对。",
            "evidence_used 至少 2 项且能在上文证据中找到。",
        ]
    )
    return "\n".join(lines)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    if not text or not str(text).strip():
        return None
    raw = str(text).strip()
    # 去掉 ```json ... ``` 围栏
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.I)
    if fence:
        raw = fence.group(1)
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # 回退：截取第一个 {...}
    start, end = raw.find("{"), raw.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


# 失败回退：静态骨架（再由证据填充）；保证四字段始终齐全
FAILURE_FALLBACK_TEMPLATE: dict[str, Any] = {
    "pre_purchase_risk": (
        "【回退模板·事前预警】行为宏观显示购买前存在弃单与决策延迟，"
        "下单前请提高对合身/信息不足的警觉（匿名漏斗背景，非本服装品类专属弃单率）。"
    ),
    "post_purchase_disconfirmation": (
        "【回退模板·事后归因】退货里常见的是到手和买之前想的不一样"
        "（期望落差：尺码偏大或偏小、版型、色差、质量）；"
        "请结合本页品类退货率与 Top 原因理解，勿忽略样本与落差占比。"
    ),
    "suggestion": [
        "下单前对照尺码表与「偏大/偏小」评价，优先看同身高体重晒图。",
        "选择含运费险、版型/模特实拍清晰的店铺，降低色差与合身误判。",
        "犹豫时先收藏比价与面料说明，确认合身信息后再付款。",
    ],
    "evidence_used": ["fallback_template", "format_validation_failed"],
}

# 触发「整包回退」的硬错误（软错误则尝试修补）
HARD_FAIL_MARKERS = (
    "未解析到 JSON 对象",
    "JSON 根类型不是 object",
    "含未知字段",
)


def _as_str_list(val: Any, *, split_str: bool = True) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        if split_str:
            parts = re.split(r"[\n；;]+", val)
            return [p.strip() for p in parts if p.strip()]
        return [val.strip()]
    return []


def parse_advice_json(text: str) -> tuple[dict[str, Any], list[str]]:
    """
    解析并做格式校验（不自动回退）。
    返回 (规范化后的 dict, 问题列表)。
    """
    problems: list[str] = []
    obj = _extract_json_object(text)
    if obj is None:
        problems.append("未解析到 JSON 对象")
        return {k: None for k in JSON_FIELDS}, problems
    if not isinstance(obj, dict):
        problems.append("JSON 根类型不是 object")
        return {k: None for k in JSON_FIELDS}, problems

    extra = sorted(set(obj) - set(JSON_FIELDS))
    if extra:
        problems.append(f"含未知字段: {', '.join(extra)}")

    out: dict[str, Any] = {}
    for key in JSON_FIELDS:
        if key not in obj:
            problems.append(f"缺少字段: {key}")
        out[key] = obj.get(key)

    for key in ("pre_purchase_risk", "post_purchase_disconfirmation"):
        val = out.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            out[key] = ""
            problems.append(f"{key} 为空")
        elif not isinstance(val, str):
            out[key] = str(val).strip()
            problems.append(f"{key} 类型非 string，已转换")
        else:
            out[key] = val.strip()
            if len(out[key]) < 8:
                problems.append(f"{key} 过短(<8字)")
            if len(out[key]) > 400:
                out[key] = out[key][:400]
                problems.append(f"{key} 过长，已截断至400字")

    if "suggestion" in obj and not isinstance(obj.get("suggestion"), (list, str)):
        problems.append("suggestion 类型非法（应为 array 或 string）")
    out["suggestion"] = _as_str_list(out.get("suggestion"))
    if len(out["suggestion"]) != 3:
        problems.append(f"suggestion 条数={len(out['suggestion'])}（期望 3）")
    for i, tip in enumerate(out["suggestion"]):
        if len(tip) < 2:
            problems.append(f"suggestion[{i}] 过短")

    if "evidence_used" in obj and not isinstance(obj.get("evidence_used"), (list, str)):
        problems.append("evidence_used 类型非法（应为 array 或 string）")
    out["evidence_used"] = _as_str_list(out.get("evidence_used"), split_str=False)
    if len(out["evidence_used"]) < 2:
        problems.append("evidence_used 少于 2 项")
    if len(out["evidence_used"]) > 10:
        out["evidence_used"] = out["evidence_used"][:10]
        problems.append("evidence_used 过多，已截断至10项")

    return out, problems


def validate_advice_format(parsed: dict[str, Any], problems: list[str]) -> bool:
    """格式是否通过（无问题且四字段形状正确）。"""
    if problems:
        return False
    if not isinstance(parsed.get("pre_purchase_risk"), str):
        return False
    if not isinstance(parsed.get("post_purchase_disconfirmation"), str):
        return False
    if not isinstance(parsed.get("suggestion"), list) or len(parsed["suggestion"]) != 3:
        return False
    if not isinstance(parsed.get("evidence_used"), list) or len(parsed["evidence_used"]) < 2:
        return False
    return True


def build_fallback_advice_json(evidence: dict[str, Any] | None = None) -> dict[str, Any]:
    """证据驱动的失败回退模板（字段齐全，可直接展示）。"""
    evidence = evidence or {}
    cat = evidence.get("category_evidence") or {}
    beh = evidence.get("behavior_macro_risk") or {}
    attr_ev = evidence.get("attribute_evidence") or {}
    cn = cat.get("category_cn") or "该品类"
    rr = _pct(cat.get("return_rate")) if cat else "—"
    gap = _pct(cat.get("gap_share_among_returns")) if cat else "—"
    top = (cat.get("top_return_reasons") if cat else None) or "尺码/版型"
    abandon = _pct(beh.get("cart_abandon_rate")) if beh.get("available") else "—"
    hours = (
        f"{float(beh['median_cart_to_buy_hours']):.1f}小时"
        if beh.get("available")
        and beh.get("median_cart_to_buy_hours") is not None
        and pd.notna(beh.get("median_cart_to_buy_hours"))
        else "—"
    )
    used: list[str] = ["fallback_template"]
    if cat:
        used.extend([f"退货率={rr}", f"期望落差占比={gap}", f"Top原因={top}"])
    if beh.get("available"):
        used.extend([f"宏观cart弃单率={abandon}", f"宏观决策间隔={hours}"])

    usable_slices = [s for s in (attr_ev.get("slices") or []) if s.get("usable")]
    combo = attr_ev.get("combo") if (attr_ev.get("combo") or {}).get("usable") else None
    focal = combo or (usable_slices[0] if usable_slices else None)
    slice_top = (focal or {}).get("top_return_reasons") or top
    slice_vs = (focal or {}).get("vs_category_plain") or ""
    if focal:
        used.append(
            f"细分{(focal.get('label') or '')}退货率={_pct(focal.get('return_rate'))}"
        )
    if len(used) < 2:
        used = list(FAILURE_FALLBACK_TEMPLATE["evidence_used"])

    vs = cat.get("vs_overall_plain") if cat else None
    overall = _pct(cat.get("overall_return_rate")) if cat else "—"
    code = str(cat.get("category") or "") if cat else ""
    buyer_hint = CATEGORY_BUYER_HINTS.get(
        code, "对照尺码表、同身材晒图与「偏大/偏小」评价。"
    )
    checklist = CATEGORY_CHECKLISTS.get(code) or []
    tips: list[str] = []
    if focal:
        tips.append(
            f"你关注的「{focal.get('label')}」：{slice_vs}。"
            f"评价里优先搜：{slice_top}。"
        )
        if checklist:
            tips.append(checklist[0])
    else:
        tips.append(
            f"买{cn}时：{buyer_hint}"
            + "（当前无可用属性切片时，这是品类整体建议，不是单品/品牌专属。）"
        )
        for item in checklist[:2]:
            if len(tips) >= 3:
                break
            tips.append(item)
    for tip in (attr_ev.get("scenario_tips") or [])[:1]:
        tips.append(f"场景清单：{tip}")
    if attr_ev.get("length_tip") and len(tips) < 3:
        tips.append(f"长短核对：{attr_ev['length_tip']}")
    for tip in (attr_ev.get("concern_tips") or []):
        if len(tips) >= 3:
            break
        tips.append(tip)
    if len(tips) < 3:
        tips.append(
            f"先看位置：全库平均退货约 {overall}。"
            + (f" {vs}" if vs else f" 本类约 {rr}。")
            + " 偏高就多花一分钟核对，别只看主图。"
        )
    if len(tips) < 3:
        tips.append(
            f"打开评价搜索与 Top 原因相关的词（当前：{slice_top}），"
            "有多条真实吐槽再决定是否付款。"
        )
    tips = tips[:3]

    brand_note = ""
    if attr_ev.get("brand_mention"):
        brand_note = (
            f"提到「{attr_ev['brand_mention']}」时，数据无品牌专属退货率，"
            "以下按精选/价位档代理对照。"
        )
    cov_warn = (attr_ev.get("coverage") or {}).get("warn") or ""
    pre = (
        f"【回退·事前】买{cn}前先默认「合身信息可能不够」。{brand_note}"
        f"{cov_warn}"
        f"全站加购未买完并不少见（弃单约 {abandon}，间隔约 {hours}），"
        f"但那是平台背景——真正要防的是本类/细分常见的 {slice_top}。"
        if cat and beh.get("available")
        else (
            f"【回退·事前】买{cn}前重点防 {slice_top}。{brand_note}{cov_warn}"
            "下单前把尺码/面料/实拍核对完再付款。"
            if cat
            else FAILURE_FALLBACK_TEMPLATE["pre_purchase_risk"]
        )
    )
    if focal and cat:
        base_vs = (vs or (cn + " 退货率约 " + rr)).rstrip("。.;；")
        post = (
            f"【回退·事后】①大类：{base_vs}。"
            f"②属性切片：{slice_vs}；该切片常见原因：{slice_top}。"
            f"退货里约 {gap} 仍是到手和预期不一样。"
        )
    elif cat:
        post = (
            f"【回退·事后】①本品类整体（非品牌专属）："
            f"{vs or (cn + ' 退货率约 ' + rr)}；"
            f"退货里约 {gap} 是到手和买之前想的不一样，最常见：{top}。"
        )
        if attr_ev.get("brand_mention") or attr_ev.get("series_mention"):
            post += "③品牌/系列无专属统计，请改看场景核对清单。"
    else:
        post = FAILURE_FALLBACK_TEMPLATE["post_purchase_disconfirmation"]
    return {
        "pre_purchase_risk": pre,
        "post_purchase_disconfirmation": post,
        "suggestion": tips,
        "evidence_used": used[:6],
    }


def _needs_hard_fallback(problems: list[str]) -> bool:
    if any(any(m in p for m in HARD_FAIL_MARKERS) for p in problems):
        return True
    # 事前/事后双空 → 硬回退
    empty_core = sum(
        1
        for p in problems
        if p.startswith("pre_purchase_risk 为空")
        or p.startswith("post_purchase_disconfirmation 为空")
    )
    return empty_core >= 2


def _soft_patch(
    parsed: dict[str, Any], problems: list[str], fallback: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """软修补：用回退模板补齐条数/空字段，保留模型已给出的有效内容。"""
    notes = list(problems)
    out = {k: parsed.get(k) for k in JSON_FIELDS}

    if not (out.get("pre_purchase_risk") or "").strip():
        out["pre_purchase_risk"] = fallback["pre_purchase_risk"]
        notes.append("已回退填充 pre_purchase_risk")
    if not (out.get("post_purchase_disconfirmation") or "").strip():
        out["post_purchase_disconfirmation"] = fallback["post_purchase_disconfirmation"]
        notes.append("已回退填充 post_purchase_disconfirmation")

    tips = list(out.get("suggestion") or [])
    fb_tips = list(fallback["suggestion"])
    while len(tips) < 3:
        tips.append(fb_tips[len(tips) % len(fb_tips)])
        notes.append(f"已回退补齐 suggestion[{len(tips)-1}]")
    out["suggestion"] = tips[:3]

    used = list(out.get("evidence_used") or [])
    for item in fallback["evidence_used"]:
        if len(used) >= 2:
            break
        if item not in used:
            used.append(item)
            notes.append("已回退补齐 evidence_used")
    if len(used) < 2:
        used = list(fallback["evidence_used"])
        notes.append("已整表替换 evidence_used")
    out["evidence_used"] = used

    return out, notes


def resolve_advice_payload(
    raw_text: str | None,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    格式校验 + 失败回退入口。

    返回：
      {
        ok: bool,              # 原始输出是否通过校验
        used_fallback: bool,   # 是否启用回退（硬/软）
        fallback_mode: str,    # none | soft_patch | hard_template
        problems: [str],
        data: {四字段...},
        raw_preview: str,
      }
    """
    evidence = evidence or {}
    fallback = build_fallback_advice_json(evidence)
    raw_preview = (raw_text or "")[:800]

    if raw_text is None or not str(raw_text).strip():
        return {
            "ok": False,
            "used_fallback": True,
            "fallback_mode": "hard_template",
            "problems": ["模型输出为空"],
            "data": fallback,
            "raw_preview": raw_preview,
        }

    parsed, problems = parse_advice_json(raw_text)
    if validate_advice_format(parsed, problems):
        return {
            "ok": True,
            "used_fallback": False,
            "fallback_mode": "none",
            "problems": [],
            "data": {k: parsed[k] for k in JSON_FIELDS},
            "raw_preview": raw_preview,
        }

    if _needs_hard_fallback(problems):
        return {
            "ok": False,
            "used_fallback": True,
            "fallback_mode": "hard_template",
            "problems": problems + ["已启用失败回退模板"],
            "data": fallback,
            "raw_preview": raw_preview,
        }

    patched, notes = _soft_patch(parsed, problems, fallback)
    # 软补后仍须通过形状校验
    soft_problems = [p for p in notes if p]
    if validate_advice_format(patched, []):
        return {
            "ok": False,
            "used_fallback": True,
            "fallback_mode": "soft_patch",
            "problems": problems + soft_problems,
            "data": {k: patched[k] for k in JSON_FIELDS},
            "raw_preview": raw_preview,
        }

    return {
        "ok": False,
        "used_fallback": True,
        "fallback_mode": "hard_template",
        "problems": problems + soft_problems + ["软修补仍失败，改用整包回退模板"],
        "data": fallback,
        "raw_preview": raw_preview,
    }
