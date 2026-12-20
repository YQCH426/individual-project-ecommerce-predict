"""
AI 避雷导购：结构化证据组装 + 固定 JSON 输出约定。

证据字段：
  - 品类样本量、退货率、Top 退货原因、期望落差占比
  - 行为侧宏观：cart 弃单率 / cart→buy / 中位决策间隔（匿名漏斗，不与中文品类对齐）

LLM 必须区分：
  - 事前预警（感知风险 / 决策犹豫）→ pre_purchase_risk
  - 事后归因（期望落差 / ECT 未确认）→ post_purchase_disconfirmation
并输出固定 JSON：pre_purchase_risk, post_purchase_disconfirmation,
suggestion, evidence_used
"""

from __future__ import annotations

import json
import re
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
    "建议必须具体到当前品类、可当场执行（例如看哪类评价、量哪一处、对比什么）；"
    "禁止空泛套话（如「谨慎下单」「注意风险」），禁止写给商家的话"
    "（如详情页改版、消息推送、运营策略）。"
    "对百分比用人话说明相对全库偏高/接近/偏低。"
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

BASE_DIR = Path(__file__).resolve().parent
TABLES = BASE_DIR / "outputs" / "tables"
CATEGORY_SUMMARY = TABLES / "category_level_summary.csv"
USER_FUNNEL_EVIDENCE = TABLES / "user_level_funnel_evidence.csv"
USER_CONVERSION = TABLES / "user_level_conversion_stats.csv"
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


def build_structured_evidence(category: str | None) -> dict[str, Any]:
    """组装当前品类的结构化证据包。"""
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
    return {
        "category_evidence": cat,
        "behavior_macro_risk": behavior,
        "benchmarks": {
            "overall_return_rate": overall,
            "overall_note": "fashion_returns_master 全库（10 个服装/时尚细类）平均退货率",
        },
        "data_boundary": {
            "returns_side": "fashion_returns_master 服装/时尚品类（无独立男装/美妆/数码类目）",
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
                    "字段": "cart 弃单率",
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
            "3) 至少 1 条点明相对全库偏高/接近/偏低（若有全库对照）；",
            "4) 不要三条都只重复「看尺码表」而无品类差异。",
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
    if len(used) < 2:
        used = list(FAILURE_FALLBACK_TEMPLATE["evidence_used"])

    vs = cat.get("vs_overall_plain") if cat else None
    overall = _pct(cat.get("overall_return_rate")) if cat else "—"
    code = str(cat.get("category") or "") if cat else ""
    buyer_hint = CATEGORY_BUYER_HINTS.get(
        code, "对照尺码表、同身材晒图与「偏大/偏小」评价。"
    )
    tips = [
        f"买{cn}时：{buyer_hint}",
        (
            f"先看位置：全库平均退货约 {overall}。"
            + (f" {vs}" if vs else f" 本类约 {rr}。")
            + " 偏高就多花一分钟核对，别只看主图。"
        ),
        f"打开评价搜索与 Top 原因相关的词（当前 Top：{top}），"
        "有多条真实吐槽再决定是否付款。",
    ]
    pre = (
        f"【回退·事前】买{cn}前先默认「合身信息可能不够」；"
        f"全站加购未买完并不少见（弃单约 {abandon}，间隔约 {hours}），"
        f"但那是平台背景，不是{cn}专属弃单率——真正要防的是本类常见的 {top}。"
        if cat and beh.get("available")
        else (
            f"【回退·事前】买{cn}前重点防 {top}；下单前把尺码/实拍核对完再付款。"
            if cat
            else FAILURE_FALLBACK_TEMPLATE["pre_purchase_risk"]
        )
    )
    post = (
        f"【回退·事后】{vs or (cn + ' 退货率约 ' + rr)}；"
        f"退货里约 {gap} 是到手和买之前想的不一样（期望落差），最常见：{top}。"
        if cat
        else FAILURE_FALLBACK_TEMPLATE["post_purchase_disconfirmation"]
    )
    return {
        "pre_purchase_risk": pre,
        "post_purchase_disconfirmation": post,
        "suggestion": tips,
        "evidence_used": used[:5],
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
