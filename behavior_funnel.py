"""
用户行为转化漏斗模块（天池 UserBehavior.csv）

====================================================================
一、数据背景与扫描说明（可直接写进课程报告）
====================================================================
天池电商用户行为数据集 UserBehavior.csv 体积约 3.42GB，行数上亿，
**禁止** ``pd.read_csv`` 全表载入。本模块采用：

1. **DuckDB** ``read_csv`` 流式扫描，在引擎内聚合 ``behavior_type``；
2. 仅把 4 行汇总结果取回 Python，不把明细载入 pandas；
3. 可选 Bernoulli 抽样（``sample_ratio<1``）进一步降负载；默认全量聚合；
4. 捕获文件缺失 / DuckDB 错误，返回友好提示而不让页面崩溃。

因此报告里可以这样写：
「因原始数据集过大（约 3.42GB），使用 DuckDB 直接扫描 CSV 并在库内聚合，
  避免将全表载入 pandas。」

====================================================================
二、字段说明
====================================================================
原始文件无表头，字段依次为：
    user_id, item_id, category_id, behavior_type, timestamp

behavior_type 取值：
    pv   -> 浏览
    cart -> 加购
    fav  -> 收藏
    buy  -> 下单

====================================================================
三、对外函数（可直接在 app.py / Streamlit 中调用）
====================================================================
    sample_behavior_counts(...)      # 分块抽样 + 统计各行为次数
    compute_conversion_rates(...)    # 计算各阶段转化率（表格）
    make_behavior_funnel_figure(...) # 生成 Plotly 漏斗图
    build_behavior_funnel(...)       # 一步到位：抽样 -> 计数 -> 出图

Streamlit 中用法：
    from behavior_funnel import build_behavior_funnel
    fig, meta = build_behavior_funnel()
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(meta["error"])
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# 路径与常量配置（基于当前文件定位，避免依赖运行时工作目录）
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
USER_BEHAVIOR_CANDIDATES = [
    BASE_DIR / "data" / "raw" / "UserBehavior.csv",
    BASE_DIR / "UserBehavior.csv",
]
USER_BEHAVIOR_CSV = next(
    (p for p in USER_BEHAVIOR_CANDIDATES if p.exists()),
    USER_BEHAVIOR_CANDIDATES[0],
)

# 原始文件无表头，这里显式指定字段名
BEHAVIOR_COLUMNS = ["user_id", "item_id", "category_id", "behavior_type", "timestamp"]

# 行为英文 -> 中文
BEHAVIOR_CN: Dict[str, str] = {
    "pv": "浏览",
    "cart": "加购",
    "fav": "收藏",
    "buy": "下单",
}

# 漏斗层级顺序（按需求：浏览 -> 加购 -> 收藏 -> 下单）
FUNNEL_ORDER = ["pv", "cart", "fav", "buy"]

# 默认全量 DuckDB 聚合；sample_ratio<1 时用 Bernoulli 抽样
DEFAULT_SAMPLE_RATIO = 1.0
DEFAULT_CHUNK_SIZE = 1_000_000  # 保留参数兼容旧调用，DuckDB 路径忽略


def resolve_user_behavior_csv(csv_path: str | Path | None = None) -> Path:
    if csv_path is not None:
        path = Path(csv_path)
        if path.exists():
            return path
        raise FileNotFoundError(f"未找到用户行为数据文件：{path}")
    for p in USER_BEHAVIOR_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "未找到 UserBehavior.csv，已尝试：\n  - "
        + "\n  - ".join(str(p) for p in USER_BEHAVIOR_CANDIDATES)
    )


def sample_behavior_counts(
    csv_path: str | Path | None = None,
    sample_ratio: float = DEFAULT_SAMPLE_RATIO,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    用 DuckDB 直接扫描 UserBehavior.csv，库内聚合行为次数（不载入 pandas 全表）。

    :param csv_path: CSV 路径；默认自动探测 data/raw 与项目根
    :param sample_ratio: 1.0=全量聚合；(0,1) 为 Bernoulli 抽样比例
    :param chunk_size: 兼容旧 API，DuckDB 路径未使用
    :param random_state: 抽样种子（仅 sample_ratio<1 时生效）
    :return: counts / raw_counts / total_rows / sampled_rows / sample_ratio / engine
    """
    _ = chunk_size  # 兼容签名
    path = resolve_user_behavior_csv(csv_path)

    if not (0 < sample_ratio <= 1):
        raise ValueError("sample_ratio 必须位于 (0, 1] 区间内。")

    csv_posix = path.as_posix()
    con = duckdb.connect()
    try:
        # 只投影 behavior_type，降低扫描带宽
        base_scan = f"""
            SELECT column3::VARCHAR AS behavior_type
            FROM read_csv(
                '{csv_posix}',
                header = false,
                columns = {{
                    'column0': 'BIGINT',
                    'column1': 'BIGINT',
                    'column2': 'BIGINT',
                    'column3': 'VARCHAR',
                    'column4': 'BIGINT'
                }},
                delim = ',',
                auto_detect = false,
                parallel = true
            )
        """
        if sample_ratio < 1.0:
            # 抽样模式：先全量行数，再 Bernoulli 聚合（两次扫描）
            con.execute(f"SELECT setseed({(random_state % 10000) / 10000.0})")
            total_rows = int(
                con.execute(f"SELECT COUNT(*) FROM ({base_scan})").fetchone()[0]
            )
            pct = sample_ratio * 100.0
            rows = con.execute(
                f"""
                SELECT behavior_type, COUNT(*)::BIGINT AS cnt
                FROM ({base_scan}) AS t
                USING SAMPLE {pct}% (bernoulli)
                GROUP BY behavior_type
                """
            ).fetchall()
            sampled_rows = int(sum(r[1] for r in rows))
        else:
            # 全量：单次扫描同时得到分布与总行数
            rows = con.execute(
                f"""
                SELECT behavior_type, COUNT(*)::BIGINT AS cnt
                FROM ({base_scan})
                GROUP BY behavior_type
                """
            ).fetchall()
            sampled_rows = int(sum(r[1] for r in rows))
            total_rows = sampled_rows
    finally:
        con.close()

    raw_counts: Dict[str, int] = {behavior: 0 for behavior in FUNNEL_ORDER}
    for behavior_type, cnt in rows:
        key = str(behavior_type).strip().lower()
        if key in raw_counts:
            raw_counts[key] = int(cnt)

    counts: Dict[str, int] = {
        BEHAVIOR_CN[behavior]: raw_counts[behavior] for behavior in FUNNEL_ORDER
    }
    actual_ratio = (sampled_rows / total_rows) if total_rows else 0.0

    return {
        "counts": counts,
        "raw_counts": raw_counts,
        "total_rows": total_rows,
        "sampled_rows": sampled_rows,
        "sample_ratio": actual_ratio,
        "engine": "duckdb",
        "csv_path": str(path),
    }


def compute_conversion_rates(counts: Dict[str, int]) -> pd.DataFrame:
    """
    根据各阶段行为次数计算转化率，返回可直接展示的表格。

    - 相对首层转化率 = 当前层 / 浏览层
    - 相对上一层转化率 = 当前层 / 上一层
    """
    stages = [BEHAVIOR_CN[behavior] for behavior in FUNNEL_ORDER]
    values = [int(counts.get(stage, 0)) for stage in stages]

    first_value = values[0] if values else 0
    rows = []
    for i, (stage, value) in enumerate(zip(stages, values)):
        if i == 0:
            previous_rate = 1.0
        else:
            previous_value = values[i - 1]
            previous_rate = (value / previous_value) if previous_value else 0.0

        to_first_rate = (value / first_value) if first_value else 0.0
        rows.append(
            {
                "阶段": stage,
                "次数": value,
                "相对首层转化率": f"{to_first_rate:.2%}",
                "相对上一层转化率": f"{previous_rate:.2%}",
            }
        )
    return pd.DataFrame(rows)


def make_behavior_funnel_figure(
    counts: Dict[str, int],
    title: str = "用户行为转化漏斗（DuckDB 全量扫描）",
) -> go.Figure:
    """
    根据行为计数生成 Plotly 漏斗图。

    :param counts: {中文行为: 次数}，如 {"浏览": 100, "加购": 30, ...}
    :param title: 图表标题
    :return: plotly.graph_objects.Figure，可直接 st.plotly_chart(fig) 展示
    """
    stages = [BEHAVIOR_CN[behavior] for behavior in FUNNEL_ORDER]
    values = [int(counts.get(stage, 0)) for stage in stages]

    if not any(values):
        raise ValueError("各阶段行为次数均为 0，无法绘制漏斗图。")

    funnel_df = pd.DataFrame({"阶段": stages, "次数": values})

    fig = px.funnel(
        funnel_df,
        x="次数",
        y="阶段",
        title=title,
    )
    # 显示具体次数 + 相对首层（浏览）的百分比
    fig.update_traces(textinfo="value+percent initial")
    fig.update_layout(
        height=480,
        margin=dict(l=90, r=40, t=70, b=40),
    )
    return fig


def user_behavior_csv_available(csv_path: str | Path | None = None) -> bool:
    """本地/云端是否存在可用的 UserBehavior.csv（约 3GB，Cloud 通常没有）。"""
    try:
        resolve_user_behavior_csv(csv_path)
        return True
    except FileNotFoundError:
        return False


def load_offline_macro_funnel(
    tables_dir: str | Path | None = None,
) -> Dict[str, object]:
    """
    Cloud 降级：从已入库的 ``stage1_sor_macro_funnel.csv`` 还原宏观漏斗计数。
    该表由本地 DuckDB 全量聚合落盘，数字与全量扫描一致。
    """
    root = Path(__file__).resolve().parent
    path = Path(tables_dir) if tables_dir else root / "outputs" / "tables"
    csv_path = path / "stage1_sor_macro_funnel.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"未找到离线宏观漏斗表：{csv_path}（Cloud 降级需要该文件入库）"
        )
    df = pd.read_csv(csv_path)
    if "stage_en" not in df.columns or "count" not in df.columns:
        raise ValueError(f"{csv_path.name} 缺少 stage_en/count 列")

    raw_counts: Dict[str, int] = {behavior: 0 for behavior in FUNNEL_ORDER}
    for _, row in df.iterrows():
        key = str(row["stage_en"]).strip().lower()
        if key in raw_counts:
            raw_counts[key] = int(row["count"])

    counts: Dict[str, int] = {
        BEHAVIOR_CN[behavior]: raw_counts[behavior] for behavior in FUNNEL_ORDER
    }
    total = int(sum(raw_counts.values()))
    return {
        "counts": counts,
        "raw_counts": raw_counts,
        "total_rows": total,
        "sampled_rows": total,
        "sample_ratio": 1.0,
        "engine": "offline_aggregate",
        "csv_path": str(csv_path),
        "degraded": True,
        "error": None,
    }


def build_behavior_funnel(
    csv_path: str | Path = USER_BEHAVIOR_CSV,
    sample_ratio: float = DEFAULT_SAMPLE_RATIO,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    random_state: int = 42,
    title: Optional[str] = None,
    allow_offline_fallback: bool = True,
) -> Tuple[Optional[go.Figure], Dict[str, object]]:
    """
    一步到位：DuckDB 扫描 -> 统计行为次数 -> 生成 Plotly 漏斗图。

    Cloud 无 ``UserBehavior.csv`` 时，若 ``allow_offline_fallback=True``，
    自动改用 ``outputs/tables/stage1_sor_macro_funnel.csv``（不崩溃、不空页）。

    返回 ``(fig, meta)``；失败时 ``fig`` 为 None，``meta["error"]`` 为错误提示。
    """
    meta: Dict[str, object] = {
        "counts": {},
        "raw_counts": {},
        "total_rows": 0,
        "sampled_rows": 0,
        "sample_ratio": 0.0,
        "engine": None,
        "degraded": False,
        "error": None,
    }

    try:
        info = sample_behavior_counts(
            csv_path=csv_path,
            sample_ratio=sample_ratio,
            chunk_size=chunk_size,
            random_state=random_state,
        )
        meta.update(info)
        meta["degraded"] = False

        if title is None:
            if float(info["sample_ratio"]) >= 0.999:
                title = "用户行为转化漏斗（DuckDB 全量扫描）"
            else:
                title = f"用户行为转化漏斗（DuckDB 抽样 {info['sample_ratio']:.1%}）"

        fig = make_behavior_funnel_figure(info["counts"], title=title)
        return fig, meta

    except FileNotFoundError as exc:
        if allow_offline_fallback:
            try:
                info = load_offline_macro_funnel()
                meta.update(info)
                fig = make_behavior_funnel_figure(
                    info["counts"],
                    title=title
                    or "用户行为转化漏斗（Cloud 降级 · 离线全量汇总）",
                )
                return fig, meta
            except Exception as offline_exc:  # noqa: BLE001
                meta["error"] = (
                    f"{exc}；离线降级也失败：{offline_exc}"
                )
                return None, meta
        meta["error"] = str(exc)
        return None, meta
    except MemoryError:
        meta["error"] = "内存不足：请将 sample_ratio 调小后重试（DuckDB Bernoulli 抽样）。"
        return None, meta
    except ValueError as exc:
        meta["error"] = f"参数或数据异常：{exc}"
        return None, meta
    except Exception as exc:  # 兜底捕获，避免页面因未知错误崩溃
        meta["error"] = f"读取或绘制用户行为漏斗失败：{exc}"
        return None, meta


def main() -> None:
    """命令行演示：DuckDB 扫描并保存漏斗图到 output/behavior_funnel.html。"""
    fig, meta = build_behavior_funnel()

    if fig is None:
        print("生成失败：", meta.get("error"))
        return

    print(f"引擎：{meta.get('engine')}")
    print(f"CSV：{meta.get('csv_path')}")
    print(f"扫描总行数：{meta['total_rows']:,}")
    print(f"聚合行数：{meta['sampled_rows']:,}（比例 {meta['sample_ratio']:.2%}）")
    print("\n各阶段行为次数与转化率：")
    print(compute_conversion_rates(meta["counts"]).to_string(index=False))

    output_dir = BASE_DIR / "output"
    output_dir.mkdir(exist_ok=True)
    out_path = output_dir / "behavior_funnel.html"
    fig.write_html(str(out_path))
    print(f"\n漏斗图已保存：{out_path}")


if __name__ == "__main__":
    main()
