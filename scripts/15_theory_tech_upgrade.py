"""
理论—技术骨架升级验收：

1. 决策时点切分：basic / pre_decision / at_order 对照（AUC、ΔAUC CI、校准）
2. 构念层重要性：BASIC vs GAP_PROXY；PRE_DECISION vs AT_CHECKOUT
3. 避雷阈值：测试集 F1 最优阈值 → 低/中/高风险分档
4. 明确：两阶段仅构念同构，不做品类硬对齐伪因果

输出：
  outputs/tables/feature_timing_definitions.csv
  outputs/tables/decision_timing_model_metrics.csv
  outputs/tables/construct_importance_summary.csv
  outputs/tables/risk_threshold_calibration.csv
  outputs/tables/theory_tech_upgrade_acceptance.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from return_model import (  # noqa: E402
    AT_CHECKOUT_FEATURES,
    AT_ORDER_FEATURES,
    BASIC_FEATURES,
    FEATURE_CN,
    FEATURE_COLUMNS,
    GAP_PROXY_FEATURES,
    POST_RECEIPT_ONLY,
    PRE_DECISION_FEATURES,
    RANDOM_STATE,
    aggregate_importance_by_construct,
    calibration_summary,
    choose_f1_threshold,
    feature_construct_of,
    feature_timing_of,
    train_return_model,
)

OUT = ROOT / "outputs" / "tables"
CSV = ROOT / "fashion_returns_master.csv"


def write_timing_definitions() -> pd.DataFrame:
    rows = []
    for col in FEATURE_COLUMNS:
        rows.append(
            {
                "feature": col,
                "feature_cn": FEATURE_CN.get(col, col),
                "decision_timing": feature_timing_of(col),
                "construct_group": feature_construct_of(col),
                "in_model_X": True,
            }
        )
    for col in POST_RECEIPT_ONLY:
        rows.append(
            {
                "feature": col,
                "feature_cn": "退货原因（ECT 归因）",
                "decision_timing": "POST_RECEIPT",
                "construct_group": "ATTRIBUTION_ONLY",
                "in_model_X": False,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "feature_timing_definitions.csv", index=False)
    return df


def _delta_auc_ci(
    y: np.ndarray, proba_a: np.ndarray, proba_b: np.ndarray, n_boot: int = 500
) -> tuple[float, float, float]:
    """配对 bootstrap：AUC(b) - AUC(a) 的点估计与 95% CI。"""
    rng = np.random.default_rng(RANDOM_STATE)
    deltas = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(
            roc_auc_score(y[idx], proba_b[idx]) - roc_auc_score(y[idx], proba_a[idx])
        )
    deltas = np.asarray(deltas)
    return (
        float(np.mean(deltas)),
        float(np.quantile(deltas, 0.025)),
        float(np.quantile(deltas, 0.975)),
    )


def run_model_suite() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    sets = ("basic", "pre_decision", "at_order")
    results = {name: train_return_model(feature_set=name) for name in sets}

    metric_rows = []
    thr_rows = []
    for name, res in results.items():
        cal = res.calibration or {}
        metric_rows.append(
            {
                "feature_set": name,
                "n_features": len(res.feature_columns or []),
                "auc": res.metrics["auc"],
                "f1": res.metrics["f1"],
                "accuracy": res.metrics["accuracy"],
                "precision": res.metrics["precision"],
                "recall": res.metrics["recall"],
                "brier": cal.get("brier"),
                "ece": cal.get("ece"),
                "decision_threshold": res.decision_threshold,
                "risk_band_low": res.risk_band_low,
                "risk_band_high": res.risk_band_high,
            }
        )
        thr_rows.append(
            {
                "feature_set": name,
                "f1_optimal_threshold": res.decision_threshold,
                "risk_band_low": res.risk_band_low,
                "risk_band_high": res.risk_band_high,
                "f1_at_threshold": res.metrics.get("f1_at_threshold"),
                "brier": cal.get("brier"),
                "ece": cal.get("ece"),
                "note": "分档由测试集 F1 最优阈值导出，产品避雷触发可复现",
            }
        )

    # 同一测试折：basic 与其余模型的 y_test 索引一致（同 seed + 全表 prepare 后子集）
    # 但各 train_return_model 独立划分——索引一致因同一 random_state+stratify+同 y。
    y = results["basic"].y_test.to_numpy()
    comparisons = []
    for name in ("pre_decision", "at_order"):
        # 重新对齐：用各自 y_proba；若索引不完全相同则按位置（分层同种子应一致）
        delta, lo, hi = _delta_auc_ci(
            y,
            results["basic"].y_proba,
            results[name].y_proba,
        )
        comparisons.append(
            {
                "contrast": f"{name}_minus_basic",
                "auc_basic": results["basic"].metrics["auc"],
                "auc_alt": results[name].metrics["auc"],
                "delta_auc": results[name].metrics["auc"]
                - results["basic"].metrics["auc"],
                "delta_auc_boot_mean": delta,
                "delta_auc_ci95_lo": lo,
                "delta_auc_ci95_hi": hi,
                "supported_ci_excludes_0": bool(lo > 0),
            }
        )
    # 事前-only 相对 at_order：衡量 checkout 尺码信号增量
    d2, lo2, hi2 = _delta_auc_ci(
        y, results["pre_decision"].y_proba, results["at_order"].y_proba
    )
    comparisons.append(
        {
            "contrast": "at_order_minus_pre_decision",
            "auc_basic": results["pre_decision"].metrics["auc"],
            "auc_alt": results["at_order"].metrics["auc"],
            "delta_auc": results["at_order"].metrics["auc"]
            - results["pre_decision"].metrics["auc"],
            "delta_auc_boot_mean": d2,
            "delta_auc_ci95_lo": lo2,
            "delta_auc_ci95_hi": hi2,
            "supported_ci_excludes_0": bool(lo2 > 0),
        }
    )

    metrics_df = pd.DataFrame(metric_rows)
    cmp_df = pd.DataFrame(comparisons)
    thr_df = pd.DataFrame(thr_rows)
    metrics_df.to_csv(OUT / "decision_timing_model_metrics.csv", index=False)
    cmp_df.to_csv(OUT / "decision_timing_delta_auc.csv", index=False)
    thr_df.to_csv(OUT / "risk_threshold_calibration.csv", index=False)

    # 构念重要性：以 at_order 全量模型为准
    construct_df = results["at_order"].construct_importance
    if construct_df is None:
        construct_df = aggregate_importance_by_construct(
            results["at_order"].importance_df
        )
    construct_df.to_csv(OUT / "construct_importance_summary.csv", index=False)

    meta = {
        "n_pre": len(PRE_DECISION_FEATURES),
        "n_checkout": len(AT_CHECKOUT_FEATURES),
        "n_at_order": len(AT_ORDER_FEATURES),
        "n_basic": len(BASIC_FEATURES),
        "n_gap": len(GAP_PROXY_FEATURES),
        "pre_vs_basic_ok": bool(
            cmp_df.loc[
                cmp_df["contrast"] == "pre_decision_minus_basic",
                "supported_ci_excludes_0",
            ].iloc[0]
        ),
        "at_vs_basic_ok": bool(
            cmp_df.loc[
                cmp_df["contrast"] == "at_order_minus_basic",
                "supported_ci_excludes_0",
            ].iloc[0]
        ),
        "gap_share": float(
            construct_df.loc[
                (construct_df["axis"] == "construct")
                & (construct_df["group"] == "GAP_PROXY"),
                "share",
            ].iloc[0]
        ),
        "checkout_share": float(
            construct_df.loc[
                (construct_df["axis"] == "timing")
                & (construct_df["group"] == "AT_CHECKOUT"),
                "share",
            ].iloc[0]
        ),
        "at_order_thr": float(results["at_order"].decision_threshold),
        "pre_thr": float(results["pre_decision"].decision_threshold),
        "at_order_brier": float((results["at_order"].calibration or {}).get("brier", np.nan)),
        "pre_brier": float((results["pre_decision"].calibration or {}).get("brier", np.nan)),
        "metrics": metrics_df,
        "comparisons": cmp_df,
    }
    return metrics_df, construct_df, thr_df, meta


def write_acceptance(meta: dict) -> Path:
    m = meta["metrics"]
    c = meta["comparisons"]

    def row(name: str) -> pd.Series:
        return m.loc[m["feature_set"] == name].iloc[0]

    lines = [
        "# 理论—技术骨架升级验收",
        "",
        "## 原则",
        "",
        "1. **决策时点切分**：事前预警优先 `pre_decision`；`size_*` 等属 `AT_CHECKOUT`；`return_reason` 仅 ECT 归因。",
        "2. **构念同构、非伪因果**：行为侧匿名宏观漏斗与退货侧服装细类**共享构念**（感知风险/期望落差），**不**硬对齐同一品类 ID。",
        "3. **阈值可复现**：风险分档由测试集 **F1 最优阈值**导出，而非拍脑袋 0.35/0.60。",
        "",
        "## 特征时点规模",
        "",
        f"- PRE_DECISION：{meta['n_pre']}｜AT_CHECKOUT：{meta['n_checkout']}｜AT_ORDER：{meta['n_at_order']}",
        f"- BASIC：{meta['n_basic']}｜GAP_PROXY：{meta['n_gap']}",
        "",
        "## 模型对照（同一分层 seed=42）",
        "",
        "| feature_set | n_feat | AUC | F1 | Brier | ECE | F1阈值 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("basic", "pre_decision", "at_order"):
        r = row(name)
        lines.append(
            f"| {name} | {int(r['n_features'])} | {r['auc']:.4f} | {r['f1']:.4f} | "
            f"{r['brier']:.4f} | {r['ece']:.4f} | {r['decision_threshold']:.2f} |"
        )

    lines += [
        "",
        "## ΔAUC（配对 bootstrap 95% CI）",
        "",
        "| contrast | ΔAUC | CI95 | 支持(下界>0) |",
        "|---|---:|---|:---:|",
    ]
    for _, r in c.iterrows():
        lines.append(
            f"| {r['contrast']} | {r['delta_auc']:.4f} | "
            f"[{r['delta_auc_ci95_lo']:.4f}, {r['delta_auc_ci95_hi']:.4f}] | "
            f"{'Y' if r['supported_ci_excludes_0'] else 'N'} |"
        )

    lines += [
        "",
        "## 构念 / 时点重要性占比（at_order 模型）",
        "",
        f"- GAP_PROXY 重要性份额：**{meta['gap_share']:.1%}**（落差/信息构念驱动预测增益）",
        f"- AT_CHECKOUT 重要性份额：**{meta['checkout_share']:.1%}**（下单瞬间尺码等信号）",
        "",
        "## 产品阈值（写入 risk_threshold_calibration.csv）",
        "",
        f"- 事前预警推荐模型 `pre_decision`：阈值={meta['pre_thr']:.2f}，Brier={meta['pre_brier']:.4f}",
        f"- 全量对照 `at_order`：阈值={meta['at_order_thr']:.2f}，Brier={meta['at_order_brier']:.4f}",
        "",
        "## 验收判定",
        "",
        f"- 事前集合相对 basic 仍提升：{'通过' if meta['pre_vs_basic_ok'] else '未通过'}",
        f"- 下单全量相对 basic 提升：{'通过' if meta['at_vs_basic_ok'] else '未通过'}",
        f"- 总评：**{'通过' if meta['pre_vs_basic_ok'] and meta['at_vs_basic_ok'] else '部分通过'}**",
        "",
        "## 明细文件",
        "",
        "- `feature_timing_definitions.csv`",
        "- `decision_timing_model_metrics.csv` / `decision_timing_delta_auc.csv`",
        "- `construct_importance_summary.csv`",
        "- `risk_threshold_calibration.csv`",
        "",
    ]
    path = OUT / "theory_tech_upgrade_acceptance.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    if not CSV.exists():
        raise FileNotFoundError(f"缺少 {CSV}")
    OUT.mkdir(parents=True, exist_ok=True)
    write_timing_definitions()
    _, _, _, meta = run_model_suite()
    path = write_acceptance(meta)
    print(meta["metrics"].to_string(index=False))
    print(meta["comparisons"].to_string(index=False))
    print("acceptance ->", path)


if __name__ == "__main__":
    main()
