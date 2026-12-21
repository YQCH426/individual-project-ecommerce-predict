"""
固定分层 train/test 划分 + 标签泄漏审计。

规则：
  - random_state=42，stratify=returned，test_size=0.2
  - 特征白名单 = return_model.FEATURE_COLUMNS
  - 严格排除 DROP_COLUMNS = returned / return_reason / order_id

输出：
  outputs/tables/model_split_summary.csv
  outputs/tables/model_feature_whitelist.csv
  outputs/tables/model_leakage_audit.csv
  outputs/tables/model_split_indices.csv
  outputs/tables/model_leakage_safe_split.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from return_model import (  # noqa: E402
    DROP_COLUMNS,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    assert_no_label_leakage,
    load_returns_dataset,
    make_stratified_split,
    prepare_features,
)

CSV = ROOT / "fashion_returns_master.csv"
OUT = ROOT / "outputs" / "tables"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_returns_dataset(CSV)
    X, y = prepare_features(df)
    assert_no_label_leakage(X)

    X_tr, X_te, y_tr, y_te = make_stratified_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # 索引（相对清洗后 df 行号；prepare 未改行序）
    # train_test_split 保留原 index
    idx_tr = X_tr.index.to_series().astype(int)
    idx_te = X_te.index.to_series().astype(int)
    indices = pd.concat(
        [
            pd.DataFrame({"split": "train", "row_index": idx_tr}),
            pd.DataFrame({"split": "test", "row_index": idx_te}),
        ],
        ignore_index=True,
    )
    indices.to_csv(OUT / "model_split_indices.csv", index=False)

    summary = pd.DataFrame(
        [
            {
                "split": "all",
                "n": int(len(y)),
                "n_returned": int(y.sum()),
                "return_rate": float(y.mean()),
            },
            {
                "split": "train",
                "n": int(len(y_tr)),
                "n_returned": int(y_tr.sum()),
                "return_rate": float(y_tr.mean()),
            },
            {
                "split": "test",
                "n": int(len(y_te)),
                "n_returned": int(y_te.sum()),
                "return_rate": float(y_te.mean()),
            },
        ]
    )
    summary["random_state"] = RANDOM_STATE
    summary["test_size"] = TEST_SIZE
    summary["stratify"] = TARGET
    summary.to_csv(OUT / "model_split_summary.csv", index=False)

    whitelist = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "in_X": [c in X.columns for c in FEATURE_COLUMNS],
        }
    )
    whitelist.to_csv(OUT / "model_feature_whitelist.csv", index=False)

    leak_in_X = [c for c in DROP_COLUMNS if c in X.columns]
    leak_in_raw = [c for c in DROP_COLUMNS if c in df.columns]
    audit = pd.DataFrame(
        [
            {
                "check": "DROP_COLUMNS_defined",
                "detail": ",".join(DROP_COLUMNS),
                "pass": True,
            },
            {
                "check": "FEATURE_whitelist_count",
                "detail": str(len(FEATURE_COLUMNS)),
                "pass": len(FEATURE_COLUMNS) == 22,
            },
            {
                "check": "FEATURE_cap_DROP_empty",
                "detail": str(sorted(set(FEATURE_COLUMNS) & set(DROP_COLUMNS))),
                "pass": len(set(FEATURE_COLUMNS) & set(DROP_COLUMNS)) == 0,
            },
            {
                "check": "X_excludes_DROP",
                "detail": f"leak_in_X={leak_in_X}; raw_had={leak_in_raw}",
                "pass": len(leak_in_X) == 0,
            },
            {
                "check": "stratified_rates_close",
                "detail": (
                    f"all={y.mean():.6f}; train={y_tr.mean():.6f}; test={y_te.mean():.6f}"
                ),
                "pass": abs(float(y_tr.mean()) - float(y.mean())) < 0.005
                and abs(float(y_te.mean()) - float(y.mean())) < 0.005,
            },
            {
                "check": "fixed_seed",
                "detail": f"random_state={RANDOM_STATE}; test_size={TEST_SIZE}",
                "pass": RANDOM_STATE == 42,
            },
            {
                "check": "train_test_disjoint",
                "detail": f"overlap={len(set(idx_tr) & set(idx_te))}",
                "pass": len(set(idx_tr) & set(idx_te)) == 0,
            },
        ]
    )
    audit.to_csv(OUT / "model_leakage_audit.csv", index=False)

    all_pass = bool(audit["pass"].all())
    lines = [
        "# 分层划分与防泄漏审计",
        "",
        f"- 随机种子：`{RANDOM_STATE}`；`test_size={TEST_SIZE}`；`stratify={TARGET}`",
        f"- 特征白名单：**{len(FEATURE_COLUMNS)}** 列；剔除：`{', '.join(DROP_COLUMNS)}`",
        f"- 审计全部通过：{'**是**' if all_pass else '**否**'}",
        "",
        "## 划分规模",
        "",
        "| split | n | 退货数 | 退货率 |",
        "|---|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['split']} | {int(r['n']):,} | {int(r['n_returned']):,} | {float(r['return_rate']):.2%} |"
        )
    lines += [
        "",
        "## 防泄漏检查",
        "",
        "| 检查项 | 通过 | 说明 |",
        "|---|:---:|---|",
    ]
    for _, r in audit.iterrows():
        lines.append(
            f"| {r['check']} | {'Y' if r['pass'] else 'N'} | {r['detail']} |"
        )
    lines += [
        "",
        "## 产物",
        "",
        "- `model_split_summary.csv`",
        "- `model_feature_whitelist.csv`",
        "- `model_leakage_audit.csv`",
        "- `model_split_indices.csv`",
        "",
    ]
    (OUT / "model_leakage_safe_split.md").write_text("\n".join(lines), encoding="utf-8")

    print(summary.to_string(index=False))
    print(audit.to_string(index=False))
    print(f"\nall_pass={all_pass}")
    print(f"Wrote under {OUT}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
