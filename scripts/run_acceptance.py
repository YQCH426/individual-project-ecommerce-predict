"""一键提示：验收流水线脚本入口（按依赖顺序打印命令，默认不重跑重计算）。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PIPELINE = [
    "scripts/06_leakage_safe_split.py",
    "scripts/07_model_comparison.py",
    "scripts/08_feature_ablation.py",
    "scripts/09_rf_importance_acceptance.py",
    "scripts/15_theory_tech_upgrade.py",
    "scripts/02_test_hypotheses.py",
    "scripts/17_build_attribute_slices.py",
    "scripts/verify_repro.py",
]


def main() -> None:
    print("验收相关脚本（需在项目根、已装依赖下按需执行）：\n")
    for rel in PIPELINE:
        p = ROOT / rel
        mark = "OK" if p.exists() else "MISS"
        print(f"  [{mark}] python {rel}")
    print("\n轻量核对（CI 同款）：")
    print("  python scripts/verify_repro.py")
    print("  python -m pytest tests/ -q")


if __name__ == "__main__":
    main()
