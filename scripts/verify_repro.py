"""一键核对：主表哈希、默认路径/对照 AUC、公开 provenance。"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import return_model as rm  # noqa: E402


REQUIRED = [
    "fashion_returns_master.csv",
    "data_dictionary.csv",
    "data/brand_lexicon.csv",
    "outputs/tables/fashion_returns_provenance.md",
    "outputs/tables/model_comparison_metrics.csv",
    "outputs/tables/model_acceptance_verdict.md",
    "outputs/tables/decision_timing_model_metrics.csv",
    "outputs/tables/user_level_conversion_stats.csv",
]


def main() -> int:
    ok = True
    print("== 文件存在 ==")
    for rel in REQUIRED:
        p = ROOT / rel
        exists = p.exists()
        print(f"  [{'OK' if exists else 'MISS'}] {rel}")
        ok = ok and exists

    csv_path = ROOT / "fashion_returns_master.csv"
    print("\n== 主表 SHA-256 ==")
    if csv_path.exists():
        digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        match = digest == rm.EXPECTED_CSV_SHA256
        print(f"  size={csv_path.stat().st_size}")
        print(f"  actual={digest}")
        print(f"  expect={rm.EXPECTED_CSV_SHA256}")
        print(f"  [{'OK' if match else 'FAIL'}] hash")
        ok = ok and match
    else:
        ok = False

    print("\n== 默认路径 pre_decision ==")
    timing_path = ROOT / "outputs" / "tables" / "decision_timing_model_metrics.csv"
    if timing_path.exists():
        timing = pd.read_csv(timing_path)
        pre = timing.loc[timing["feature_set"] == "pre_decision"]
        if pre.empty:
            print("  [FAIL] missing pre_decision row")
            ok = False
        else:
            auc = float(pre.iloc[0]["auc"])
            prec = float(pre.iloc[0]["precision"])
            rec = float(pre.iloc[0]["recall"])
            auc_ok = 0.70 <= auc <= 0.74
            print(f"  [{'OK' if auc_ok else 'FAIL'}] pre_decision auc={auc:.4f} in [0.70,0.74]")
            print(f"  precision={prec:.4f} recall={rec:.4f} (高风险不等于会退)")
            ok = ok and auc_ok
    else:
        ok = False

    cmp_path = ROOT / "outputs" / "tables" / "model_comparison_metrics.csv"
    print("\n== 全特征对照 AUC 区间 ==")
    if cmp_path.exists():
        df = pd.read_csv(cmp_path)
        for model, lo, hi in (
            ("logistic_regression", 0.82, 0.85),
            ("random_forest", 0.82, 0.85),
        ):
            row = df.loc[df["model"] == model]
            if row.empty:
                print(f"  [FAIL] missing {model}")
                ok = False
                continue
            auc = float(row.iloc[0]["auc"])
            good = lo <= auc <= hi
            print(f"  [{'OK' if good else 'FAIL'}] {model} auc={auc:.4f} in [{lo},{hi}]")
            ok = ok and good
        print(f"  RF_N_ESTIMATORS={rm.RF_N_ESTIMATORS} (Cloud/本地应统一)")
    else:
        ok = False

    print("\n== 公开 provenance ==")
    prov = ROOT / "outputs" / "tables" / "fashion_returns_provenance.md"
    if prov.exists():
        text = prov.read_text(encoding="utf-8")
        no_local = "C:\\Users\\" not in text and "C:/Users/" not in text
        declared = "教学订单表" in text
        print(f"  [{'OK' if no_local else 'FAIL'}] 无本机用户目录")
        print(f"  [{'OK' if declared else 'FAIL'}] 含教学表声明")
        ok = ok and no_local and declared
    else:
        ok = False

    print("\n" + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
