"""
只读审计：行为漏斗表 + data/raw 退货数据 + 品类映射对齐情况。

不修改任何业务代码 / 上游数据。
输出:
  - 终端打印
  - outputs/tables/data_audit_summary.md
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
RAW = ROOT / "data" / "raw"
OUT_MD = TABLES / "data_audit_summary.md"

FUNNEL_CSV = TABLES / "category_funnel.csv"
TOP30_CSV = TABLES / "high_cart_low_buy_top30.csv"

BUY_SMALL_THRESHOLD = 30
FRONTEND_CATEGORIES = ("女装", "男装", "鞋靴", "美妆", "数码")

RETURN_NAME_HINTS = (
    "return",
    "refund",
    "退货",
    "退款",
    "售后",
)
RETURN_COL_HINTS = (
    "return_reason",
    "refund_reason",
    "退货原因",
    "退款原因",
    "reason",
)
CATEGORY_COL_HINTS = (
    "category",
    "category_name",
    "category_id",
    "品类",
    "类目",
    "cate",
)
REASON_COL_HINTS = (
    "return_reason",
    "refund_reason",
    "退货原因",
    "退款原因",
    "reason",
    "原因",
)
NAME_COL_HINTS = (
    "category_name",
    "cate_name",
    "name",
    "品类名",
    "类目名",
    "中文",
)
MAPPING_NAME_HINTS = (
    "map",
    "mapping",
    "dict",
    "lookup",
    "映射",
    "品类",
    "category",
)


def section(title: str) -> str:
    line = f"\n{'=' * 72}\n{title}\n{'=' * 72}"
    print(line)
    return line + "\n"


def md_escape_cell(x: object) -> str:
    s = "" if pd.isna(x) else str(x)
    return s.replace("|", "\\|").replace("\n", " ")


def df_preview_md(df: pd.DataFrame, n: int = 5) -> str:
    head = df.head(n)
    cols = [md_escape_cell(c) for c in head.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in head.iterrows():
        lines.append("| " + " | ".join(md_escape_cell(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def quantiles_series(s: pd.Series, name: str) -> pd.DataFrame:
    qs = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    vals = s.quantile(qs)
    out = pd.DataFrame(
        {
            "metric": name,
            "q": [f"p{int(q * 100)}" for q in qs],
            "value": vals.values,
        }
    )
    return out


def pick_column(columns: list[str], hints: tuple[str, ...]) -> str | None:
    lower_map = {c: str(c).lower() for c in columns}
    # exact / substring preference by hint order
    for hint in hints:
        h = hint.lower()
        for c, low in lower_map.items():
            if low == h:
                return c
        for c, low in lower_map.items():
            if h in low:
                return c
    return None


def missing_rate(df: pd.DataFrame) -> pd.Series:
    return (df.isna().mean() * 100).round(4)


def looks_like_return_csv(path: Path) -> bool:
    name = path.name.lower()
    if any(h.lower() in name for h in RETURN_NAME_HINTS):
        return True
    # light header sniff
    try:
        head = pd.read_csv(path, nrows=0, encoding="utf-8")
    except Exception:
        try:
            head = pd.read_csv(path, nrows=0, encoding="gbk")
        except Exception:
            return False
    cols = [str(c).lower() for c in head.columns]
    return any(any(h.lower() in c for h in RETURN_COL_HINTS) for c in cols)


def read_csv_flexible(path: Path) -> pd.DataFrame:
    last_err: Exception | None = None
    for enc in ("utf-8", "utf-8-sig", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except Exception as e:  # noqa: BLE001 — audit must keep going
            last_err = e
    raise RuntimeError(f"无法读取 {path}: {last_err}")


def audit_funnel_tables() -> dict:
    md: list[str] = []
    md.append(section("1. 行为漏斗表审计"))

    result: dict = {
        "funnel_n_categories": None,
        "has_category_name": False,
        "top30_small_buy": [],
        "quantiles": None,
    }

    for label, path in (
        ("category_funnel.csv", FUNNEL_CSV),
        ("high_cart_low_buy_top30.csv", TOP30_CSV),
    ):
        if not path.exists():
            msg = f"[缺失] {path}"
            print(msg)
            md.append(f"- **缺失**: `{path}`\n")
            continue

        df = pd.read_csv(path)
        name_cols = [
            c
            for c in df.columns
            if any(h in str(c).lower() for h in ("name", "品类", "类目", "中文"))
            or str(c).lower() in {"category_name", "cate_name"}
        ]
        has_name = len(name_cols) > 0
        result["has_category_name"] = result["has_category_name"] or has_name

        print(f"\n--- {label} ---")
        print(f"path: {path}")
        print(f"shape: {df.shape}")
        print(f"columns: {list(df.columns)}")
        print("head(5):")
        print(df.head(5).to_string(index=False))
        if has_name:
            print(f"品类名称列: {name_cols}")
        else:
            print("品类名称列: 无 — 仅有 category_id（纯数字 ID），无 category_name / 中文品类名列")

        md.append(f"### `{label}`\n")
        md.append(f"- path: `{path}`\n")
        md.append(f"- shape: `{df.shape[0]}` 行 × `{df.shape[1]}` 列\n")
        md.append(f"- columns: `{list(df.columns)}`\n")
        if has_name:
            md.append(f"- 品类名称列: `{name_cols}`\n")
        else:
            md.append(
                "- 品类名称列: **无** — 只有 `category_id`（纯数字），"
                "没有 `category_name` / 中文品类名列\n"
            )
        md.append("\n前 5 行:\n\n")
        md.append(df_preview_md(df, 5) + "\n")

        if label == "category_funnel.csv":
            result["funnel_n_categories"] = int(df["category_id"].nunique())
            q_frames = []
            for col in ("cart", "buy", "cart_to_buy_rate"):
                if col not in df.columns:
                    print(f"[警告] 缺少列 {col}")
                    md.append(f"- 警告: 缺少列 `{col}`\n")
                    continue
                qdf = quantiles_series(df[col].dropna(), col)
                q_frames.append(qdf)
                print(f"\n分位数 — {col}:")
                print(qdf.to_string(index=False))
            if q_frames:
                result["quantiles"] = pd.concat(q_frames, ignore_index=True)
                md.append("\n#### cart / buy / cart_to_buy_rate 分位数\n\n")
                md.append(df_preview_md(result["quantiles"], n=len(result["quantiles"])) + "\n")

        if label == "high_cart_low_buy_top30.csv":
            need = {"category_id", "cart", "buy"}
            if need.issubset(df.columns):
                marked = df.copy()
                marked["buy_too_small"] = marked["buy"] < BUY_SMALL_THRESHOLD
                result["top30_small_buy"] = marked.loc[
                    marked["buy_too_small"], "category_id"
                ].tolist()
                n_small = int(marked["buy_too_small"].sum())
                print(
                    f"\ntop30 buy 样本量检查 (阈值={BUY_SMALL_THRESHOLD}): "
                    f"{n_small}/{len(marked)} 个品类 buy 过小"
                )
                print(
                    marked[
                        ["category_id", "cart", "buy", "cart_to_buy_rate", "buy_too_small"]
                    ].to_string(index=False)
                )
                md.append(
                    f"\n#### top30 cart / buy 样本量（buy < {BUY_SMALL_THRESHOLD} 标记为过小）\n\n"
                )
                md.append(
                    df_preview_md(
                        marked[
                            [
                                "category_id",
                                "cart",
                                "buy",
                                "cart_to_buy_rate",
                                "buy_too_small",
                            ]
                        ],
                        n=len(marked),
                    )
                    + "\n"
                )
                md.append(
                    f"\n- buy 过小品类数: **{n_small}/{len(marked)}**"
                    f"（category_id = `{result['top30_small_buy']}`）\n"
                )
            else:
                print(f"[警告] top30 缺少必要列: {need - set(df.columns)}")

    return {"md": "".join(md), "meta": result}


def audit_return_datasets() -> dict:
    md: list[str] = []
    md.append(section("2. data/raw 退货数据集自动发现"))

    found: list[Path] = []
    if RAW.exists():
        for p in sorted(RAW.rglob("*.csv")):
            if p.name == "UserBehavior.csv":
                continue
            if looks_like_return_csv(p):
                found.append(p)
    else:
        print(f"[缺失] raw 目录不存在: {RAW}")
        md.append(f"- raw 目录不存在: `{RAW}`\n")

    print(f"搜索目录: {RAW}")
    print(f"候选退货 CSV 数量: {len(found)}")
    md.append(f"- 搜索目录: `{RAW}`\n")
    md.append(f"- 候选退货 CSV 数量: **{len(found)}**\n")

    return_meta: dict = {
        "files": [],
        "categories_present": {k: False for k in FRONTEND_CATEGORIES},
        "all_category_values": {},
        "reason_top30": None,
    }

    if not found:
        msg = (
            "未在 data/raw/ 下发现退货相关 CSV"
            "（文件名/列名未命中 return/refund/退货/退款/return_reason 等提示）。"
        )
        print(msg)
        md.append(f"- **{msg}**\n")
        md.append(
            "- 因此无法输出退货侧 category unique、是否含女装/男装/鞋靴/美妆/数码、"
            "以及 return_reason Top30。\n"
        )
        return {"md": "".join(md), "meta": return_meta}

    for path in found:
        print(f"\n--- 退货文件: {path.name} ---")
        df = read_csv_flexible(path)
        miss = missing_rate(df)
        print(f"rows: {len(df)}")
        print(f"columns: {list(df.columns)}")
        print("missing_rate_(%):")
        print(miss.to_string())

        md.append(f"\n### `{path.name}`\n")
        md.append(f"- path: `{path}`\n")
        md.append(f"- rows: **{len(df)}**\n")
        md.append(f"- columns: `{list(df.columns)}`\n")
        md.append("\n缺失率 (%):\n\n")
        miss_df = miss.reset_index()
        miss_df.columns = ["column", "missing_pct"]
        md.append(df_preview_md(miss_df, n=len(miss_df)) + "\n")

        cat_col = pick_column(list(df.columns), CATEGORY_COL_HINTS)
        reason_col = pick_column(list(df.columns), REASON_COL_HINTS)

        file_info = {
            "name": path.name,
            "rows": len(df),
            "columns": list(df.columns),
            "category_col": cat_col,
            "reason_col": reason_col,
        }

        if cat_col is None:
            print("品类字段: 未识别到 category / 品类 等列")
            md.append("- 品类字段: **未识别**\n")
        else:
            vc = df[cat_col].astype("string").fillna("<NA>").value_counts(dropna=False)
            print(f"品类字段: {cat_col}")
            print("unique 值及频数:")
            print(vc.to_string())
            md.append(f"- 品类字段: `{cat_col}`\n")
            md.append(f"- unique 数: **{vc.shape[0]}**\n")
            cat_freq = vc.reset_index()
            cat_freq.columns = [cat_col, "count"]
            md.append("\n品类 unique 及频数:\n\n")
            md.append(df_preview_md(cat_freq, n=len(cat_freq)) + "\n")

            values_lower = {str(v).lower(): str(v) for v in vc.index.tolist()}
            present = {}
            for front in FRONTEND_CATEGORIES:
                hit = any(front.lower() in k or k == front.lower() for k in values_lower)
                # also allow exact token match after stripping
                hit = hit or any(front == str(v) for v in vc.index.tolist())
                present[front] = hit
                return_meta["categories_present"][front] = (
                    return_meta["categories_present"][front] or hit
                )
            print("前端关注品类是否出现:")
            for k, v in present.items():
                print(f"  - {k}: {'是' if v else '否'}")
            md.append("\n是否包含前端关注品类:\n")
            for k, v in present.items():
                md.append(f"- {k}: **{'是' if v else '否'}**\n")
            return_meta["all_category_values"][path.name] = cat_freq

        if reason_col is None:
            print("退货原因字段: 未识别")
            md.append("- 退货原因字段: **未识别**\n")
        else:
            top = (
                df[reason_col]
                .astype("string")
                .fillna("<NA>")
                .value_counts(dropna=False)
                .head(30)
                .reset_index()
            )
            top.columns = [reason_col, "count"]
            return_meta["reason_top30"] = top
            print(f"退货原因字段: {reason_col}")
            print("原始 Top 30:")
            print(top.to_string(index=False))
            md.append(f"- 退货原因字段: `{reason_col}`\n")
            md.append("\nreturn_reason（或类似字段）原始 Top 30:\n\n")
            md.append(df_preview_md(top, n=len(top)) + "\n")

        return_meta["files"].append(file_info)

    return {"md": "".join(md), "meta": return_meta}


def find_mapping_tables(behavior_ids: set[int]) -> dict:
    md: list[str] = []
    md.append(section("3. 行为侧 ID 形态与品类映射对齐"))

    print("行为数据 category_id 形态: 纯数字 BIGINT ID（见 funnel 表），无名称列。")
    md.append(
        "- 行为侧 `category_id`: **纯数字 ID**（BIGINT），"
        "漏斗表中无 `category_name` / 中文名列。\n"
    )

    # 项目内搜索可能的映射表（排除 venv / 输出噪音）
    skip_parts = {".venv", "__pycache__", ".git", "site-packages", "node_modules"}
    candidates: list[Path] = []
    for pattern in ("*.csv", "*.tsv", "*.json", "*.xlsx"):
        for p in ROOT.rglob(pattern):
            if any(part in skip_parts for part in p.parts):
                continue
            if TABLES in p.parents or p.parent == TABLES:
                # 允许显式映射输出，但默认跳过本次审计产物
                if p.name.startswith("data_audit") or p.name in {
                    "category_funnel.csv",
                    "high_cart_low_buy_top30.csv",
                    "behavior_type_dist.csv",
                    "row_count.csv",
                    "schema.csv",
                    "category_id_unique.csv",
                }:
                    continue
            name_l = p.name.lower()
            if any(h in name_l for h in MAPPING_NAME_HINTS):
                candidates.append(p)

    # 去重并限制检查数量
    uniq: list[Path] = []
    seen = set()
    for p in candidates:
        key = str(p.resolve())
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)

    print(f"疑似映射文件候选数: {len(uniq)}")
    md.append(f"- 疑似映射文件候选数: **{len(uniq)}**\n")

    mapping_hits: list[dict] = []
    for path in uniq[:40]:
        try:
            if path.suffix.lower() in {".csv", ".tsv"}:
                sep = "\t" if path.suffix.lower() == ".tsv" else ","
                df = pd.read_csv(path, sep=sep, nrows=50000, encoding="utf-8")
            elif path.suffix.lower() == ".json":
                obj = pd.read_json(path)
                df = obj if isinstance(obj, pd.DataFrame) else pd.json_normalize(obj)
            elif path.suffix.lower() == ".xlsx":
                df = pd.read_excel(path, nrows=50000)
            else:
                continue
        except Exception:
            continue

        cols = list(df.columns)
        id_col = pick_column(cols, ("category_id", "cate_id", "cid", "类目id", "品类id"))
        name_col = pick_column(cols, NAME_COL_HINTS)
        if id_col is None or name_col is None:
            continue
        if id_col == name_col:
            continue

        try:
            ids = pd.to_numeric(df[id_col], errors="coerce").dropna().astype("int64")
        except Exception:
            continue
        mapped = set(ids.tolist())
        if not mapped:
            continue
        cover = len(mapped & behavior_ids)
        rate = cover / len(behavior_ids) if behavior_ids else 0.0
        hit = {
            "path": str(path.relative_to(ROOT)),
            "id_col": id_col,
            "name_col": name_col,
            "map_rows": int(len(df)),
            "map_unique_ids": int(len(mapped)),
            "overlap_ids": int(cover),
            "coverage_rate": round(rate, 6),
        }
        mapping_hits.append(hit)
        print(
            f"映射命中: {hit['path']} | {id_col}->{name_col} | "
            f"覆盖 {hit['overlap_ids']}/{len(behavior_ids)} "
            f"= {hit['coverage_rate']:.2%}"
        )

    if mapping_hits:
        md.append("\n发现可用/疑似品类映射表:\n\n")
        hit_df = pd.DataFrame(mapping_hits).sort_values(
            "coverage_rate", ascending=False
        )
        md.append(df_preview_md(hit_df, n=len(hit_df)) + "\n")
        best = hit_df.iloc[0]
        md.append(
            f"\n- 最高覆盖率: `{best['path']}` → "
            f"**{best['coverage_rate']:.2%}** "
            f"({best['overlap_ids']}/{len(behavior_ids)})\n"
        )
    else:
        msg = (
            "项目中未发现可用的 category_id→名称 映射表/字典；"
            "无法将行为侧数字品类与退货侧中文品类做细粒度对齐，"
            "目前只能做品类级/宏观级分析（或仅在退货侧中文品类内部分析）。"
        )
        print(msg)
        md.append(f"- **{msg}**\n")

    return {"md": "".join(md), "meta": {"mapping_hits": mapping_hits}}


def build_conclusion(funnel_meta: dict, return_meta: dict, mapping_meta: dict) -> str:
    lines: list[str] = []
    lines.append("\n### 4. 结论与后续建议\n\n")
    # 终端标题只打一次；正文随后统一 print
    print(f"\n{'=' * 72}\n4. 结论与后续建议\n{'=' * 72}")

    n_cat = funnel_meta.get("funnel_n_categories")
    has_name = funnel_meta.get("has_category_name")
    small = funnel_meta.get("top30_small_buy") or []
    ret_files = return_meta.get("files") or []
    present = return_meta.get("categories_present") or {}
    mapping_hits = mapping_meta.get("mapping_hits") or []

    # 行为侧
    lines.append("### 行为侧\n")
    lines.append(
        f"- 覆盖品类数（`category_funnel.csv` 中 unique `category_id`）: **{n_cat}**\n"
    )
    lines.append(
        "- 形态: **只有数字 `category_id`，没有中文品类名**\n"
        if not has_name
        else "- 形态: 含品类名称列\n"
    )
    lines.append(
        f"- top30 中 buy < {BUY_SMALL_THRESHOLD} 的品类数: **{len(small)}**"
        f"（{small}）\n"
    )

    # 退货侧
    lines.append("\n### 退货侧\n")
    if not ret_files:
        lines.append("- **data/raw/ 下未找到退货数据集 CSV**\n")
        lines.append("- 覆盖品类: **无（数据缺失）**\n")
    else:
        names = [f["name"] for f in ret_files]
        lines.append(f"- 找到文件: `{names}`\n")
        covered = [k for k, v in present.items() if v]
        missing = [k for k, v in present.items() if not v]
        lines.append(
            f"- 覆盖到的前端关注品类: **{covered if covered else '无'}**\n"
        )
        lines.append(f"- 未覆盖: **{missing}**\n")

    # 前端选项支撑
    lines.append("\n### 前端品类选项数据支撑\n")
    lines.append("| 前端选项 | 行为侧（数字 ID 漏斗） | 退货侧（中文/原始品类） | 综合 |\n")
    lines.append("| --- | --- | --- | --- |\n")
    for cat in FRONTEND_CATEGORIES:
        behavior_support = (
            "仅有匿名数字品类，无法确认是否含该中文类目"
            if not has_name and not mapping_hits
            else ("可通过映射检查" if mapping_hits else "有名称列可查")
        )
        ret_support = "有" if present.get(cat) else "无（缺退货数据或未出现）"
        if not ret_files and not mapping_hits:
            overall = "无真实细粒度支撑"
        elif present.get(cat) and mapping_hits:
            overall = "两侧可对齐支撑"
        elif present.get(cat):
            overall = "仅退货侧有；行为侧难对齐"
        else:
            overall = "当前无可靠支撑"
        lines.append(
            f"| {cat} | {behavior_support} | {ret_support} | **{overall}** |\n"
        )

    # 对齐判断
    lines.append("\n### 对齐判断\n")
    if mapping_hits:
        best = max(mapping_hits, key=lambda x: x["coverage_rate"])
        lines.append(
            f"- 已找到映射表 `{best['path']}`，覆盖率 "
            f"**{best['coverage_rate']:.2%}**。\n"
        )
        if ret_files:
            lines.append("- 具备做「多品类事前漏斗 + 部分品类事后归因」的基础。\n")
        else:
            lines.append("- 虽有映射，但退货数据缺失，事后归因仍无法落地。\n")
    else:
        lines.append(
            "- **无品类映射表** → 行为数字 ID 与退货中文品类 **无法细粒度对齐**，"
            "只能做品类级/宏观级分析，或在单侧数据内分析。\n"
        )

    # 建议
    lines.append("\n### 建议路径\n")
    if not ret_files:
        rec = (
            "当前缺少退货数据，无法做事后归因。"
            "建议先补齐服装/女装退货明细后再评估；"
            "在此之前仅可做「多品类事前漏斗」探索，"
            "**不要**宣称已完成事后归因。"
            "若只能二选一预设叙事：倾向先按 "
            "**「多品类事前漏斗 + 服装/女装事后归因（待数据）」** 设计，"
            "而不是过早收缩为「仅服装极端案例」——"
            "因为行为侧已覆盖约 "
            f"{n_cat} 个数字品类，事前漏斗样本充足；"
            "但事后归因需退货数据与映射到位后才能激活。"
        )
    elif mapping_hits and any(present.values()):
        if present.get("女装") or present.get("男装"):
            rec = (
                "建议采用 **「多品类事前漏斗 + 服装/女装事后归因」**："
                "行为侧做跨品类漏斗对比，退货侧在服装类做原因归因。"
            )
        else:
            rec = (
                "退货侧有品类但未必含服装；建议先核对其实际品类分布，"
                "再决定是否收缩为服装极端案例。"
            )
    elif any(present.values()) and not mapping_hits:
        rec = (
            "退货侧有中文品类、行为侧无映射 → "
            "细粒度对齐困难。更稳妥是 "
            "**「仅服装（或退货侧已有品类）极端案例」** 做事后归因，"
            "事前漏斗仍可多品类展示但需标注「不可与退货细粒度对齐」。"
        )
    else:
        rec = (
            "两侧品类语义无法打通且退货关注类目缺失；"
            "建议暂缓跨源故事线，先补映射或补退货数据。"
        )

    lines.append(f"- {rec}\n")

    text = "".join(lines)
    print(text)
    return text


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    parts: list[str] = []
    parts.append("# 数据与映射只读审计摘要\n\n")
    parts.append(f"- 生成脚本: `scripts/00_audit_data_and_mapping.py`\n")
    parts.append(f"- 项目根目录: `{ROOT}`\n")

    funnel = audit_funnel_tables()
    parts.append(funnel["md"])

    ret = audit_return_datasets()
    parts.append(ret["md"])

    behavior_ids: set[int] = set()
    if FUNNEL_CSV.exists():
        ids = pd.read_csv(FUNNEL_CSV, usecols=["category_id"])["category_id"]
        behavior_ids = set(pd.to_numeric(ids, errors="coerce").dropna().astype("int64"))

    mapping = find_mapping_tables(behavior_ids)
    parts.append(mapping["md"])

    conclusion = build_conclusion(funnel["meta"], ret["meta"], mapping["meta"])
    parts.append(conclusion)

    OUT_MD.write_text("".join(parts), encoding="utf-8")
    section("写入完成")
    print(f"Markdown: {OUT_MD}")


if __name__ == "__main__":
    main()
