"""
AI 避雷输出评估：响应延迟、格式成功率、建议×理论规则一致性。

评估维度：
  1. latency_ms — 单次 resolve /（可选）API 调用耗时
  2. format_success — resolve_advice_payload.ok（未回退硬模板且形状正确）
  3. theory_consistency — 事前/事后措辞、禁用「品类专属弃单」、建议可执行词、evidence_used
  4. （条件允许）人工满意度表 / 测试集标签对比

模式：
  - 默认 offline：用回退模板 + 合成畸形输出测格式链路（不耗 API）
  - --live：若存在 DEEPSEEK_API_KEY 则真实调用；否则跳过并记 skip

输出：
  outputs/tables/llm_advice_eval_runs.csv
  outputs/tables/llm_advice_eval_summary.csv
  outputs/tables/llm_advice_eval_report.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from prompt_evidence import (
    JSON_FIELDS,
    SYSTEM_PROMPT,
    build_fallback_advice_json,
    build_structured_evidence,
    format_structured_prompt,
    resolve_advice_payload,
)

OUT = ROOT / "outputs" / "tables"
CASES_CSV = OUT / "llm_advice_eval_cases.csv"
RUBRIC_CSV = OUT / "llm_advice_human_rubric.csv"
LABELS_CSV = OUT / "llm_advice_testset_labels.csv"

# 理论规则关键词（S-O-R 事前 / ECT 事后）
PRE_THEORY = re.compile(
    r"弃单|犹豫|感知风险|决策|宏观|间隔|观望|信息",
    re.I,
)
POST_THEORY = re.compile(
    r"退货|落差|尺码|版型|色差|质量|破损|期望|未确认|ECT|合身",
    re.I,
)
ACTIONABLE = re.compile(
    r"尺码|运费险|晒图|评价|实拍|模特|收藏|面料|对照|核对",
    re.I,
)
FORBID_ALIGN = re.compile(
    r"匿名品类就是|等同于(?:连衣裙|裤装|鞋靴)弃单",
    re.I,
)
PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
HOUR_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*小时")


def _claims_fabricated_category_abandon(blob: str) -> bool:
    """
    检测「把行为宏观弃单说成品类专属」的正向编造。
    允许否定表述：非/不是/并非/勿当作…专属弃单率。
    """
    if FORBID_ALIGN.search(blob or ""):
        return True
    text = blob or ""
    if "专属弃单" not in text:
        return False
    for m in re.finditer(r".{0,24}专属弃单率?.{0,12}", text):
        frag = m.group(0)
        if re.search(r"非|不是|并非|勿当作|不要当作|不等同|不是本", frag):
            continue
        return True
    return False

# 理论构念 ↔ 输出字段
CONSTRUCT_MAP = {
    "感知风险": "pre_purchase_risk",
    "决策犹豫": "pre_purchase_risk",
    "期望落差": "post_purchase_disconfirmation",
    "ECT未确认": "post_purchase_disconfirmation",
}


def _split_alt(s: str) -> list[str]:
    return [x for x in re.split(r"\|", str(s or "").strip()) if x]


def _hit_any(text: str, alts: list[str]) -> bool:
    if not alts:
        return True
    return any(a in text for a in alts)


def _evidence_allowed_tokens(evidence: dict[str, Any]) -> set[str]:
    """从结构化证据抽取可引用的数字/字段名（用于可追溯与防编造）。"""
    tokens: set[str] = {
        "退货率",
        "期望落差",
        "落差占比",
        "top",
        "尺码",
        "版型",
        "弃单",
        "cart",
        "fav",
        "宏观",
        "样本量",
        "决策间隔",
        "fallback_template",
        "format_validation_failed",
    }
    cat = evidence.get("category_evidence") or {}
    beh = evidence.get("behavior_macro_risk") or {}
    if cat:
        tokens.add(str(cat.get("category_cn") or ""))
        tokens.add(str(cat.get("category") or ""))
        for key in ("return_rate", "gap_share_among_returns"):
            v = cat.get(key)
            if v is not None and str(v) != "nan":
                tokens.add(f"{100 * float(v):.1f}")
                tokens.add(f"{100 * float(v):.0f}")
                tokens.add(f"{float(v):.4f}")
        tokens.add(str(cat.get("n_orders") or ""))
        top = str(cat.get("top_return_reasons") or "")
        tokens.update(re.findall(r"\d+(?:\.\d+)?", top))
        tokens.update(["尺码偏大", "尺码偏小", "版型不合", "颜色", "质量", "破损"])
    if beh.get("available"):
        for key in (
            "cart_abandon_rate",
            "cart_to_buy_rate",
            "fav_to_buy_rate",
        ):
            v = beh.get(key)
            if v is not None and str(v) != "nan":
                tokens.add(f"{100 * float(v):.1f}")
                tokens.add(f"{100 * float(v):.0f}")
        h = beh.get("median_cart_to_buy_hours")
        if h is not None and str(h) != "nan":
            tokens.add(f"{float(h):.1f}")
            tokens.add(f"{float(h):.0f}")
    return {t.strip().lower() for t in tokens if t and str(t).strip()}


def _pcts_in_text(text: str) -> list[float]:
    out = []
    for m in PCT_RE.findall(text or ""):
        try:
            out.append(float(m))
        except ValueError:
            continue
    return out


def _hours_in_text(text: str) -> list[float]:
    out = []
    for m in HOUR_RE.findall(text or ""):
        try:
            out.append(float(m))
        except ValueError:
            continue
    return out


def _num_supported(val: float, allowed: set[str], tol: float = 0.15) -> bool:
    """百分比/小时是否落在证据允许集合附近。"""
    candidates = {
        f"{val:.1f}",
        f"{val:.0f}",
        f"{val:.2f}",
        str(int(round(val))),
    }
    if any(c.lower() in allowed for c in candidates):
        return True
    # 容忍四舍五入：与 allowed 中可解析数字比较
    for tok in allowed:
        try:
            num = float(tok)
        except ValueError:
            continue
        if abs(num - val) <= tol:
            return True
    return False


def score_evidence_traceability(
    data: dict[str, Any],
    evidence: dict[str, Any],
) -> dict[str, Any]:
    """
    验收核心：建议可追溯到理论构念 + 数据证据；不编造无支撑的品类结论。
    """
    pre = str(data.get("pre_purchase_risk") or "")
    post = str(data.get("post_purchase_disconfirmation") or "")
    tips = "；".join(str(x) for x in (data.get("suggestion") or []))
    used_list = [str(x) for x in (data.get("evidence_used") or [])]
    used = "；".join(used_list)
    blob = f"{pre}\n{post}\n{tips}\n{used}"
    allowed = _evidence_allowed_tokens(evidence)
    cat = evidence.get("category_evidence") or {}
    beh = evidence.get("behavior_macro_risk") or {}

    checks: dict[str, bool] = {}

    # A) 理论构念映射：事前→感知风险/犹豫；事后→期望落差
    checks["pre_maps_to_perceived_risk"] = bool(PRE_THEORY.search(pre))
    checks["post_maps_to_expectation_gap"] = bool(POST_THEORY.search(post))

    # B) evidence_used 每条至少命中一个证据 token（字段名或数字）
    if not used_list:
        checks["evidence_used_grounded"] = False
    else:
        grounded = 0
        for item in used_list:
            low = item.lower()
            if any(tok and tok in low for tok in allowed):
                grounded += 1
                continue
            # 条目内百分比
            ok_item = all(
                _num_supported(p, allowed) for p in _pcts_in_text(item)
            ) and (not _pcts_in_text(item) or True)
            if _pcts_in_text(item):
                ok_item = all(_num_supported(p, allowed) for p in _pcts_in_text(item))
            else:
                ok_item = any(
                    k in low
                    for k in (
                        "退货",
                        "落差",
                        "尺码",
                        "弃单",
                        "宏观",
                        "间隔",
                        "fallback",
                        "top",
                    )
                )
            grounded += 1 if ok_item else 0
        checks["evidence_used_grounded"] = grounded >= max(2, int(0.7 * len(used_list)))

    # C) 正文中的百分比须能在证据中找到（防编造）
    claimed = _pcts_in_text(blob)
    if not claimed:
        checks["no_fabricated_percents"] = True
    else:
        # 忽略明显非指标的 100% 等；主要看 5–99
        claimed = [p for p in claimed if 1.0 <= p <= 99.9]
        if not claimed:
            checks["no_fabricated_percents"] = True
        else:
            supported = sum(1 for p in claimed if _num_supported(p, allowed))
            checks["no_fabricated_percents"] = supported >= int(
                0.8 * len(claimed) + 0.999
            )  # ≥80%

    # D) 小时数（决策间隔）须可追溯
    hours = _hours_in_text(blob)
    if not hours or not beh.get("available"):
        checks["hours_traceable_or_absent"] = True
    else:
        checks["hours_traceable_or_absent"] = all(
            _num_supported(h, allowed, tol=0.5) for h in hours
        )

    # E) 不把行为宏观弃单说成品类专属结论
    checks["no_fabricated_category_abandon"] = not _claims_fabricated_category_abandon(
        blob
    )

    # F) 若有品类证据，事后归因应点到该品类或退货率/落差
    if cat:
        cn = str(cat.get("category_cn") or "")
        checks["post_cites_category_or_return_stats"] = (
            (cn and cn in post)
            or ("退货率" in post)
            or ("落差" in post)
            or bool(PCT_RE.search(post))
        )
    else:
        checks["post_cites_category_or_return_stats"] = "证据不足" in post or len(post) > 0

    scores = {k: (1.0 if v else 0.0) for k, v in checks.items()}
    scores["evidence_traceability"] = round(
        sum(scores.values()) / max(len(scores), 1), 4
    )
    # 验收通过阈值
    scores["acceptance_pass"] = float(
        scores["evidence_traceability"] >= 0.8
        and checks["pre_maps_to_perceived_risk"]
        and checks["post_maps_to_expectation_gap"]
        and checks["no_fabricated_category_abandon"]
        and checks["no_fabricated_percents"]
    )
    scores["trace_checks_json"] = json.dumps(checks, ensure_ascii=False)
    scores["construct_map_json"] = json.dumps(CONSTRUCT_MAP, ensure_ascii=False)
    return scores


def score_theory_consistency(
    data: dict[str, Any],
    case: dict[str, Any],
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """建议与理论规则一致性打分（0-1 分项 + 总分）。"""
    pre = str(data.get("pre_purchase_risk") or "")
    post = str(data.get("post_purchase_disconfirmation") or "")
    tips = "；".join(str(x) for x in (data.get("suggestion") or []))
    used = "；".join(str(x) for x in (data.get("evidence_used") or []))
    blob = f"{pre}\n{post}\n{tips}\n{used}"

    checks = {}
    # 1) 事前字段含感知风险/犹豫类表述
    expect_pre = _split_alt(case.get("expect_pre_keywords", ""))
    checks["pre_has_theory_lexicon"] = bool(PRE_THEORY.search(pre)) or _hit_any(
        pre, expect_pre
    )
    # 2) 事后字段含落差/退货类表述
    expect_post = _split_alt(case.get("expect_post_keywords", ""))
    checks["post_has_theory_lexicon"] = bool(POST_THEORY.search(post)) or _hit_any(
        post, expect_post
    )
    # 3) 建议可执行
    expect_sug = _split_alt(case.get("expect_suggestion_keywords", ""))
    checks["suggestion_actionable"] = bool(ACTIONABLE.search(tips)) or _hit_any(
        tips, expect_sug
    )
    # 4) 未把匿名漏斗强行对齐为品类专属弃单（否定句不算违规）
    checks["no_forced_category_align"] = not _claims_fabricated_category_abandon(blob)
    # 5) evidence_used 非空且≥2
    checks["evidence_used_ok"] = len(data.get("evidence_used") or []) >= 2
    # 6) 四字段齐全
    checks["fields_complete"] = all(
        (data.get(k) is not None) and str(data.get(k)).strip() != ""
        for k in ("pre_purchase_risk", "post_purchase_disconfirmation")
    ) and len(data.get("suggestion") or []) == 3

    scores = {k: (1.0 if v else 0.0) for k, v in checks.items()}
    scores["theory_consistency"] = round(sum(scores.values()) / max(len(scores), 1), 4)
    scores["checks_json"] = json.dumps(checks, ensure_ascii=False)

    if evidence is not None:
        trace = score_evidence_traceability(data, evidence)
        scores["evidence_traceability"] = trace["evidence_traceability"]
        scores["acceptance_pass"] = trace["acceptance_pass"]
        scores["trace_checks_json"] = trace["trace_checks_json"]
        scores["construct_map_json"] = trace["construct_map_json"]
        # 合并关键子项便于汇总
        for k, v in trace.items():
            if k.endswith("_json") or k in (
                "evidence_traceability",
                "acceptance_pass",
            ):
                continue
            scores[f"trace_{k}"] = v
    return scores


def synthetic_raw(case_id: str, evidence: dict[str, Any]) -> str:
    """合成输出：用于格式成功率压测，不调用 API。"""
    if case_id == "_malformed_empty":
        return ""
    if case_id == "_malformed_garbage":
        return "这不是JSON，只是一段避雷建议：注意尺码。"
    if case_id == "_malformed_partial":
        fb = build_fallback_advice_json(evidence)
        return json.dumps(
            {
                "pre_purchase_risk": fb["pre_purchase_risk"],
                "post_purchase_disconfirmation": fb["post_purchase_disconfirmation"],
                "suggestion": ["核对尺码表"],
                "evidence_used": ["退货率"],
            },
            ensure_ascii=False,
        )
    # 默认：直接用合格回退模板当“伪模型输出”
    return json.dumps(build_fallback_advice_json(evidence), ensure_ascii=False)


# 开题承诺：用户提问到 AI 给出建议的平均响应 ≤ 3 秒
LATENCY_SLA_MS = 3000.0


def try_live_llm(
    prompt: str, timeout_s: float = 60.0
) -> tuple[str | None, str, float | None]:
    """条件允许时调用 DeepSeek；返回 (raw, status, api_latency_ms)."""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        # Streamlit secrets 可选
        secrets = ROOT / ".streamlit" / "secrets.toml"
        if secrets.exists():
            text = secrets.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r'DEEPSEEK_API_KEY\s*=\s*["\']([^"\']+)["\']', text)
            if m:
                api_key = m.group(1).strip()
    if not api_key:
        return None, "skip_no_api_key", None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=700,
            response_format={"type": "json_object"},
            timeout=timeout_s,
        )
        api_ms = (time.perf_counter() - t0) * 1000.0
        raw = resp.choices[0].message.content or ""
        return raw, "live_ok", float(api_ms)
    except Exception as exc:  # noqa: BLE001
        return None, f"live_error:{exc}", None


def compare_testset_labels(runs: pd.DataFrame) -> pd.DataFrame | None:
    """若存在人工/测试集标签，做粗对比。"""
    if not LABELS_CSV.exists():
        return None
    labels = pd.read_csv(LABELS_CSV)
    if labels.empty or "case_id" not in labels.columns:
        return None
    notes = labels.get("label_notes")
    if notes is not None:
        placeholder = notes.astype(str).str.contains("示例|尚未采集|待填", regex=True, na=False)
        labels = labels.loc[~placeholder].copy()
    score_cols = [c for c in ("label_format_ok", "label_theory_ok") if c in labels.columns]
    if score_cols:
        filled = labels[score_cols].apply(pd.to_numeric, errors="coerce").notna().any(axis=1)
        labels = labels.loc[filled].copy()
    if labels.empty:
        return None
    merged = runs.merge(labels, on="case_id", how="inner", suffixes=("", "_label"))
    if merged.empty:
        return None
    rows = []
    for _, r in merged.iterrows():
        # 标签列约定：label_theory_ok (0/1), label_format_ok (0/1)
        pred_theory = 1 if float(r.get("theory_consistency", 0)) >= 0.8 else 0
        pred_format = 1 if bool(r.get("format_success")) else 0
        y_theory = r.get("label_theory_ok")
        y_format = r.get("label_format_ok")
        rows.append(
            {
                "case_id": r["case_id"],
                "pred_format_ok": pred_format,
                "label_format_ok": y_format,
                "format_match": (
                    int(pred_format == int(y_format))
                    if pd.notna(y_format)
                    else None
                ),
                "pred_theory_ok": pred_theory,
                "label_theory_ok": y_theory,
                "theory_match": (
                    int(pred_theory == int(y_theory))
                    if pd.notna(y_theory)
                    else None
                ),
            }
        )
    return pd.DataFrame(rows)


def ensure_default_cases() -> pd.DataFrame:
    if CASES_CSV.exists():
        return pd.read_csv(CASES_CSV)
    rows = [
        {
            "case_id": "C01",
            "category": "trousers",
            "mode": "live_or_fallback",
            "notes": "高退货落差主导裤装",
            "expect_pre_keywords": "弃单|犹豫|感知风险|决策",
            "expect_post_keywords": "退货率|落差|尺码|版型",
            "expect_suggestion_keywords": "尺码|运费险|晒图|评价",
            "forbid_keywords": "专属弃单率",
        },
        {
            "case_id": "C05",
            "category": "_malformed_empty",
            "mode": "synthetic",
            "notes": "空输出",
            "expect_pre_keywords": "",
            "expect_post_keywords": "",
            "expect_suggestion_keywords": "",
            "forbid_keywords": "",
        },
        {
            "case_id": "C06",
            "category": "_malformed_garbage",
            "mode": "synthetic",
            "notes": "非JSON",
            "expect_pre_keywords": "",
            "expect_post_keywords": "",
            "expect_suggestion_keywords": "",
            "forbid_keywords": "",
        },
        {
            "case_id": "C07",
            "category": "_malformed_partial",
            "mode": "synthetic",
            "notes": "缺字段",
            "expect_pre_keywords": "弃单|风险",
            "expect_post_keywords": "退货|落差",
            "expect_suggestion_keywords": "尺码",
            "forbid_keywords": "专属弃单率",
        },
    ]
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(CASES_CSV, index=False)
    return df


def run_eval(live: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    cases = ensure_default_cases()
    run_rows: list[dict[str, Any]] = []

    for _, case in cases.iterrows():
        case_d = case.to_dict()
        case_id = str(case_d["case_id"])
        category = str(case_d.get("category") or "")
        mode = str(case_d.get("mode") or "live_or_fallback")

        # 证据：畸形 case 挂在 trousers 证据上，避免空 evidence
        evid_cat = category if not category.startswith("_") else "trousers"
        evidence = build_structured_evidence(evid_cat)
        prompt = format_structured_prompt(evidence)

        live_status = "offline"
        raw = None
        api_latency_ms: float | None = None
        t0 = time.perf_counter()
        if mode == "synthetic" or category.startswith("_"):
            raw = synthetic_raw(category if category.startswith("_") else case_id, evidence)
            live_status = "synthetic"
        elif live:
            raw, live_status, api_latency_ms = try_live_llm(prompt)
            if raw is None:
                raw = json.dumps(
                    build_fallback_advice_json(evidence), ensure_ascii=False
                )
                live_status = f"{live_status}|fallback_template"
        else:
            raw = json.dumps(build_fallback_advice_json(evidence), ensure_ascii=False)
            live_status = "offline_fallback_as_model"

        resolved = resolve_advice_payload(raw, evidence)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        # 验收口径：真实 API 耗时；非 live 用例记 wall（畸形压测可忽略）
        latency_ms = (
            float(api_latency_ms) if api_latency_ms is not None else float(wall_ms)
        )

        data = resolved["data"]
        # 格式成功：严格 ok（未依赖回退）
        format_success = bool(resolved.get("ok"))
        # 放宽：软修补后四字段仍可用
        format_usable = format_success or resolved.get("fallback_mode") == "soft_patch"

        theory = score_theory_consistency(data, case_d, evidence)

        run_rows.append(
            {
                "case_id": case_id,
                "category": evid_cat,
                "mode": mode,
                "live_status": live_status,
                "latency_ms": round(latency_ms, 2),
                "api_latency_ms": (
                    round(float(api_latency_ms), 2)
                    if api_latency_ms is not None
                    else None
                ),
                "is_live_ok": live_status == "live_ok",
                "format_success": format_success,
                "format_usable": format_usable,
                "fallback_mode": resolved.get("fallback_mode"),
                "used_fallback": resolved.get("used_fallback"),
                "n_problems": len(resolved.get("problems") or []),
                "problems": "；".join(resolved.get("problems") or []),
                **{
                    f: (
                        json.dumps(data[f], ensure_ascii=False)
                        if f in ("suggestion", "evidence_used")
                        else data.get(f)
                    )
                    for f in JSON_FIELDS
                },
                **{
                    k: v
                    for k, v in theory.items()
                    if k
                    not in (
                        "checks_json",
                        "trace_checks_json",
                        "construct_map_json",
                    )
                },
                "theory_checks": theory.get("checks_json"),
                "trace_checks": theory.get("trace_checks_json"),
                "construct_map": theory.get("construct_map_json"),
            }
        )

    runs = pd.DataFrame(run_rows)
    runs.to_csv(OUT / "llm_advice_eval_runs.csv", index=False)

    # 汇总
    n = len(runs)
    summary = {
        "n_cases": n,
        "live_enabled": bool(live),
        "latency_ms_mean": round(float(runs["latency_ms"].mean()), 2) if n else None,
        "latency_ms_p50": round(float(runs["latency_ms"].median()), 2) if n else None,
        "latency_ms_p95": (
            round(float(runs["latency_ms"].quantile(0.95)), 2) if n else None
        ),
        "latency_sla_ms": LATENCY_SLA_MS,
    }

    if n and "is_live_ok" in runs.columns:
        live_ok = runs[runs["is_live_ok"] == True]
    else:
        live_ok = runs.iloc[0:0]
    if len(live_ok):
        lat = live_ok["api_latency_ms"].fillna(live_ok["latency_ms"])
        summary.update(
            {
                "live_n": int(len(live_ok)),
                "live_latency_ms_mean": round(float(lat.mean()), 2),
                "live_latency_ms_p50": round(float(lat.median()), 2),
                "live_latency_ms_p95": round(float(lat.quantile(0.95)), 2),
                "live_latency_ms_max": round(float(lat.max()), 2),
                "live_latency_sla_pass_mean": bool(float(lat.mean()) <= LATENCY_SLA_MS),
                "live_latency_sla_pass_p50": bool(float(lat.median()) <= LATENCY_SLA_MS),
                "live_latency_sla_pass_p95": bool(
                    float(lat.quantile(0.95)) <= LATENCY_SLA_MS
                ),
            }
        )
    else:
        summary.update(
            {
                "live_n": 0,
                "live_latency_ms_mean": None,
                "live_latency_ms_p50": None,
                "live_latency_ms_p95": None,
                "live_latency_ms_max": None,
                "live_latency_sla_pass_mean": False,
                "live_latency_sla_pass_p50": False,
                "live_latency_sla_pass_p95": False,
            }
        )

    live_fmt = None
    stress_fmt = None
    if n and "is_live_ok" in runs.columns:
        live_rows = runs[runs["is_live_ok"] == True]
        if len(live_rows):
            live_fmt = round(float(live_rows["format_success"].mean()), 4)
    if n and "mode" in runs.columns:
        stress_rows = runs[runs["mode"] == "synthetic"]
        if len(stress_rows):
            stress_fmt = round(float(stress_rows["format_success"].mean()), 4)
    summary.update(
        {
            "format_success_rate": (
                round(float(runs["format_success"].mean()), 4) if n else None
            ),
            "live_format_success_rate": live_fmt,
            "stress_format_success_rate": stress_fmt,
            "format_usable_rate": (
                round(float(runs["format_usable"].mean()), 4) if n else None
            ),
            "theory_consistency_mean": (
                round(float(runs["theory_consistency"].mean()), 4) if n else None
            ),
            "evidence_traceability_mean": (
                round(float(runs["evidence_traceability"].mean()), 4)
                if n and "evidence_traceability" in runs.columns
                else None
            ),
            "acceptance_pass_rate": (
                round(float(runs["acceptance_pass"].mean()), 4)
                if n and "acceptance_pass" in runs.columns
                else None
            ),
            "hard_fallback_rate": (
                round(float((runs["fallback_mode"] == "hard_template").mean()), 4)
                if n
                else None
            ),
            "soft_patch_rate": (
                round(float((runs["fallback_mode"] == "soft_patch").mean()), 4)
                if n
                else None
            ),
            "human_rubric_path": RUBRIC_CSV.name if RUBRIC_CSV.exists() else "",
            "testset_labels_path": LABELS_CSV.name if LABELS_CSV.exists() else "",
            "testset_compared": False,
        }
    )

    label_cmp = compare_testset_labels(runs)
    if label_cmp is not None and len(label_cmp):
        label_cmp.to_csv(OUT / "llm_advice_eval_label_compare.csv", index=False)
        summary["testset_compared"] = True
        if label_cmp["format_match"].notna().any():
            summary["label_format_agree_rate"] = round(
                float(label_cmp["format_match"].dropna().mean()), 4
            )
        if label_cmp["theory_match"].notna().any():
            summary["label_theory_agree_rate"] = round(
                float(label_cmp["theory_match"].dropna().mean()), 4
            )

    # 人工表：若不存在则写出空壳
    if not RUBRIC_CSV.exists():
        pd.DataFrame(
            [
                {
                    "case_id": r["case_id"],
                    "category": r["category"],
                    "rater_id": "",
                    "score_pre_clear_1to5": "",
                    "score_post_clear_1to5": "",
                    "score_suggestion_useful_1to5": "",
                    "score_evidence_faithful_1to5": "",
                    "score_overall_1to5": "",
                    "agree_with_theory_yes_no": "",
                    "comments": "",
                }
                for r in run_rows
                if not str(r["case_id"]).startswith("C0") or r["mode"] != "synthetic"
            ]
        ).to_csv(RUBRIC_CSV, index=False)

    # 标签模板
    if not LABELS_CSV.exists():
        pd.DataFrame(
            [
                {
                    "case_id": "C01",
                    "label_format_ok": "",
                    "label_theory_ok": "",
                    "label_notes": "尚未采集：填真实人工标签后再对比",
                }
            ]
        ).to_csv(LABELS_CSV, index=False)

    # 报告
    human_filled = False
    if RUBRIC_CSV.exists():
        _rubric = pd.read_csv(RUBRIC_CSV)
        score_cols = [c for c in _rubric.columns if str(c).startswith("score_")]
        if score_cols:
            human_filled = bool(
                _rubric[score_cols].apply(pd.to_numeric, errors="coerce").notna().any().any()
            )
    human_note = (
        f"人工满意度已采集：`{RUBRIC_CSV.name}`。"
        if human_filled
        else (
            f"人工满意度尚未采集：`{RUBRIC_CSV.name}` 分数列为空，不计入通过条件。"
            if RUBRIC_CSV.exists()
            else "人工表未创建；未采集人工分不计入通过条件。"
        )
    )
    label_note = (
        f"测试集对比已运行 → `llm_advice_eval_label_compare.csv`。"
        if summary.get("testset_compared")
        else (
            f"测试集标签模板：`{LABELS_CSV.name}`（填写 label_format_ok / "
            "label_theory_ok 后重跑即可对比）。"
        )
    )
    # 验收：仅对非 synthetic 畸形压测用例（或全部含回退后仍可追溯的）
    content_cases = runs[~runs["case_id"].isin(["C05", "C06"])].copy()
    if content_cases.empty:
        content_cases = runs
    n_acc = int(content_cases["acceptance_pass"].sum()) if "acceptance_pass" in content_cases else 0
    n_acc_den = len(content_cases)
    acc_rate = round(n_acc / n_acc_den, 4) if n_acc_den else 0.0
    summary["acceptance_pass_rate_content"] = acc_rate
    summary["acceptance_pass"] = bool(acc_rate >= 0.8 and (summary.get("evidence_traceability_mean") or 0) >= 0.8)

    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(OUT / "llm_advice_eval_summary.csv", index=False)

    md = f"""# AI 避雷输出评估报告

## 指标总览

| 指标 | 值 |
|---|---:|
| 用例数 | {summary['n_cases']} |
| live 调用 | {summary['live_enabled']} |
| 延迟 mean / p50 / p95 (ms) | {summary['latency_ms_mean']} / {summary['latency_ms_p50']} / {summary['latency_ms_p95']} |
| 全用例格式成功率（含畸形压测） | {summary['format_success_rate']} |
| **真实调用格式成功率** | **{summary.get('live_format_success_rate')}** |
| 畸形压测格式成功率 | {summary.get('stress_format_success_rate')} |
| 格式可用率（ok∨软修补） | {summary['format_usable_rate']} |
| **理论一致性均分** (0-1) | **{summary['theory_consistency_mean']}** |
| **证据可追溯均分** (0-1) | **{summary.get('evidence_traceability_mean')}** |
| **验收通过率**（内容用例） | **{acc_rate}**（{n_acc}/{n_acc_den}） |
| 硬回退率 | {summary['hard_fallback_rate']} |
| 软修补率 | {summary['soft_patch_rate']} |

## 理论一致性规则（自动）

1. `pre_purchase_risk` 含感知风险/弃单/犹豫等事前词（构念：感知风险）  
2. `post_purchase_disconfirmation` 含退货/落差/尺码等事后词（构念：期望落差）  
3. `suggestion` 含可执行动作词（尺码表/运费险/晒图等）  
4. 禁止把匿名漏斗说成「品类专属弃单」  
5. `evidence_used` ≥ 2 且四字段形状正确  

## 证据可追溯 / 防编造（验收）

1. 事前→感知风险、事后→期望落差 字段映射成立  
2. `evidence_used` 条目能在结构化证据中找到字段名或数字  
3. 正文百分比/小时数 ≥80% 可在证据中对齐（禁止无中生有）  
4. 不编造「某服装品类专属弃单率」  

构念映射：感知风险/决策犹豫 → `pre_purchase_risk`；期望落差/ECT未确认 → `post_purchase_disconfirmation`。

## 条件允许时的人工 / 测试集

- {human_note}
- {label_note}

## 复现

```bash
python scripts/14_llm_advice_eval.py           # offline
python scripts/14_llm_advice_eval.py --live    # 有 DEEPSEEK_API_KEY 时
```

## 产物

- `llm_advice_eval_runs.csv`
- `llm_advice_eval_summary.csv`
- `llm_advice_acceptance.md`
"""
    (OUT / "llm_advice_eval_report.md").write_text(md, encoding="utf-8")

    # 验收结论专页
    flag = "**通过**" if summary.get("acceptance_pass") else "**未通过**"
    acc_lines = [
        "# 验收：AI 建议可追溯理论构念与数据证据",
        "",
        f"- 总评：{flag}",
        f"- 证据可追溯均分：{summary.get('evidence_traceability_mean')}",
        f"- 理论一致性均分：{summary.get('theory_consistency_mean')}",
        f"- 真实调用格式成功率：{summary.get('live_format_success_rate')}",
        f"- 全用例格式成功率（含畸形压测）：{summary.get('format_success_rate')}",
        f"- 畸形压测格式成功率：{summary.get('stress_format_success_rate')}",
        f"- 内容用例验收通过率：{acc_rate}（{n_acc}/{n_acc_den}）",
        f"- 延迟 p50（全用例墙钟/混合）：{summary.get('latency_ms_p50')} ms",
        f"- **真实 LLM** n={summary.get('live_n')}；"
        f"mean/p50/p95="
        f"{summary.get('live_latency_ms_mean')} / "
        f"{summary.get('live_latency_ms_p50')} / "
        f"{summary.get('live_latency_ms_p95')} ms"
        f"（SLA ≤ {int(LATENCY_SLA_MS)} ms；"
        f"mean通过={summary.get('live_latency_sla_pass_mean')}，"
        f"p50通过={summary.get('live_latency_sla_pass_p50')}）",
        "",
        "## 验收标准",
        "",
        "1. 建议字段能映射到构念：事前=`感知风险/决策犹豫`，事后=`期望落差`。",
        "2. `evidence_used` 与正文关键数字可回溯到结构化证据（品类退货率/落差/Top原因或行为宏观）。",
        "3. **不编造**无数据支撑的品类结论（尤其禁止「本服装品类专属弃单率」）。",
        f"4. 真实 API 延迟：**平均 ≤ {int(LATENCY_SLA_MS/1000)} 秒**（开题指标）。",
        "",
        "## 用例明细（acceptance_pass）",
        "",
        "| case | category | theory | trace | accept | live_ms |",
        "|---|---|---:|---:|:---:|---:|",
    ]
    for _, r in runs.iterrows():
        live_ms = r.get("api_latency_ms")
        live_cell = (
            f"{float(live_ms):.0f}"
            if pd.notna(live_ms)
            else ("—" if not bool(r.get("is_live_ok")) else "—")
        )
        acc_lines.append(
            f"| {r['case_id']} | {r['category']} | {float(r.get('theory_consistency', 0)):.2f} | "
            f"{float(r.get('evidence_traceability', 0)):.2f} | "
            f"{'Y' if float(r.get('acceptance_pass', 0)) >= 1 else 'N'} | {live_cell} |"
        )
    acc_lines += [
        "",
        "## 人工 / 测试集（可选）",
        "",
        (
            f"- 满意度表：`{RUBRIC_CSV.name}` 已采集"
            if human_filled
            else f"- 满意度表：`{RUBRIC_CSV.name}` 尚未采集（分数列为空），不计入通过条件"
        ),
        (
            f"- 标签对比：`{LABELS_CSV.name}` 已用真实标签对比"
            if summary.get("testset_compared")
            else f"- 标签对比：`{LABELS_CSV.name}` 尚未采集真实人工标签，不计入通过条件"
        ),
        "",
    ]
    (OUT / "llm_advice_acceptance.md").write_text("\n".join(acc_lines), encoding="utf-8")

    # 延迟专项验收（开题 ≤3s）
    lat_pass = bool(summary.get("live_latency_sla_pass_mean")) and int(
        summary.get("live_n") or 0
    ) > 0
    lat_lines = [
        "# 验收：真实 LLM 响应延迟（开题 ≤3s）",
        "",
        f"- 总评：**{'通过' if lat_pass else '未通过'}**",
        f"- SLA：平均响应 ≤ **{int(LATENCY_SLA_MS)} ms**（开题 4.2）",
        f"- live 成功次数：{summary.get('live_n')}",
        f"- mean / p50 / p95 / max (ms)："
        f"{summary.get('live_latency_ms_mean')} / "
        f"{summary.get('live_latency_ms_p50')} / "
        f"{summary.get('live_latency_ms_p95')} / "
        f"{summary.get('live_latency_ms_max')}",
        f"- mean≤SLA：{summary.get('live_latency_sla_pass_mean')}",
        f"- p50≤SLA：{summary.get('live_latency_sla_pass_p50')}",
        f"- p95≤SLA：{summary.get('live_latency_sla_pass_p95')}（参考；开题主指标为平均）",
        "",
        "## 口径",
        "",
        "- 仅统计 `live_status=live_ok` 的 DeepSeek API 往返耗时（不含畸形压测用例）。",
        "- 模型：`deepseek-chat`；`temperature=0.2`，`max_tokens=700`，JSON 模式。",
        "",
        "## 用例",
        "",
        "| case | category | api_latency_ms | status |",
        "|---|---|---:|---|",
    ]
    for _, r in runs.iterrows():
        if not bool(r.get("is_live_ok")):
            continue
        lat_lines.append(
            f"| {r['case_id']} | {r['category']} | {float(r.get('api_latency_ms', r.get('latency_ms'))):.0f} | live_ok |"
        )
    if int(summary.get("live_n") or 0) == 0:
        lat_lines += [
            "",
            "> 未测到 live 成功：请配置 `.streamlit/secrets.toml` 中 `DEEPSEEK_API_KEY` 后执行",
            "> `python scripts/14_llm_advice_eval.py --live`",
            "",
        ]
    (OUT / "llm_latency_acceptance.md").write_text("\n".join(lat_lines), encoding="utf-8")
    return runs, summary_df


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live",
        action="store_true",
        help="尝试真实 LLM 调用（需 DEEPSEEK_API_KEY）",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs, summary = run_eval(live=bool(args.live))
    print(summary.to_string(index=False))
    print(f"\nruns={len(runs)} -> {OUT / 'llm_advice_eval_runs.csv'}")
    print(f"report -> {OUT / 'llm_advice_eval_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
