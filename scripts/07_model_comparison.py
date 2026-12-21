"""
三类模型对比（同一防泄漏分层划分）：

1. 可解释规则基线（ECT 代理：size_mismatch × ordered_multiple_sizes 组均值概率）
2. 逻辑回归（One-Hot + 标准化）
3. 随机森林（与 return_model 同配置）

划分：random_state=42，stratify=returned，test_size=0.2
特征：FEATURE_COLUMNS；严格排除 returned / return_reason / order_id

输出：
  outputs/tables/model_comparison_metrics.csv
  outputs/tables/model_comparison_rules.md
  outputs/tables/model_comparison_summary.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from return_model import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TEST_SIZE,
    assert_no_label_leakage,
    load_returns_dataset,
    make_stratified_split,
    prepare_features,
)

CSV = ROOT / "fashion_returns_master.csv"
OUT = ROOT / "outputs" / "tables"

RULE_KEYS = ["size_mismatch", "ordered_multiple_sizes"]


class InterpretableRuleBaseline:
    """
    可解释规则基线：仅用尺码落差 × 多码下单 交叉组。

    训练：各组 train 退货率 → 预测概率
    预测：查表；未见组回退全体 train 退货率
    判定：proba >= threshold → 退货
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.group_rates_: dict[tuple[int, int], float] = {}
        self.global_rate_: float = 0.5
        self.table_: pd.DataFrame | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "InterpretableRuleBaseline":
        tmp = X[RULE_KEYS].copy()
        tmp["_y"] = y.to_numpy()
        g = (
            tmp.groupby(RULE_KEYS, as_index=False)
            .agg(n=("_y", "size"), n_returned=("_y", "sum"), return_rate=("_y", "mean"))
            .sort_values(RULE_KEYS)
        )
        self.table_ = g
        self.group_rates_ = {
            (int(r.size_mismatch), int(r.ordered_multiple_sizes)): float(r.return_rate)
            for r in g.itertuples()
        }
        self.global_rate_ = float(y.mean())
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = []
        for row in X[RULE_KEYS].itertuples(index=False):
            key = (int(row[0]), int(row[1]))
            p = self.group_rates_.get(key, self.global_rate_)
            probs.append(p)
        p1 = np.asarray(probs, dtype=float)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)

    def rules_markdown(self) -> str:
        lines = [
            "## 可解释规则基线（组均值概率表）",
            "",
            "仅用 `size_mismatch` × `ordered_multiple_sizes`；"
            "概率 = 该组训练集退货率；`P≥0.5` 判退货。",
            "",
            "| size_mismatch | ordered_multiple_sizes | n_train | 退货率(规则概率) | 判定 |",
            "|---:|---:|---:|---:|:---:|",
        ]
        if self.table_ is None:
            return "\n".join(lines + ["| （未拟合） |", ""])
        for r in self.table_.itertuples():
            pred = "退货" if r.return_rate >= self.threshold else "不退"
            lines.append(
                f"| {int(r.size_mismatch)} | {int(r.ordered_multiple_sizes)} | "
                f"{int(r.n):,} | {float(r.return_rate):.1%} | {pred} |"
            )
        lines.append("")
        lines.append(f"- 未见组回退全体训练集退货率：**{self.global_rate_:.1%}**")
        lines.append("")
        return "\n".join(lines)


def build_logistic() -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        solver="lbfgs",
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def build_rf() -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def eval_model(name: str, y_true, y_pred, y_proba) -> dict:
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_proba)),
        "n_test": int(len(y_true)),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "n_features": len(FEATURE_COLUMNS),
        "leak_cols_excluded": "returned,return_reason,order_id",
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_returns_dataset(CSV)
    X, y = prepare_features(df)
    assert_no_label_leakage(X)
    X_tr, X_te, y_tr, y_te = make_stratified_split(X, y)

    rows = []

    # 1) 规则基线
    rule = InterpretableRuleBaseline(threshold=0.5)
    rule.fit(X_tr, y_tr)
    proba_r = rule.predict_proba(X_te)[:, 1]
    pred_r = rule.predict(X_te)
    rows.append(eval_model("interpretable_rule_baseline", y_te, pred_r, proba_r))

    # 2) 逻辑回归
    lr = build_logistic()
    lr.fit(X_tr, y_tr)
    proba_lr = lr.predict_proba(X_te)[:, 1]
    pred_lr = lr.predict(X_te)
    rows.append(eval_model("logistic_regression", y_te, pred_lr, proba_lr))

    # 3) 随机森林
    rf = build_rf()
    rf.fit(X_tr, y_tr)
    proba_rf = rf.predict_proba(X_te)[:, 1]
    pred_rf = rf.predict(X_te)
    rows.append(eval_model("random_forest", y_te, pred_rf, proba_rf))

    metrics = pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)
    metrics.to_csv(OUT / "model_comparison_metrics.csv", index=False)

    # 规则说明
    (OUT / "model_comparison_rules.md").write_text(
        rule.rules_markdown(), encoding="utf-8"
    )

    best = metrics.iloc[0]
    lines = [
        "# 三类模型对比",
        "",
        f"- 划分：`random_state={RANDOM_STATE}`，`stratify=returned`，`test_size={TEST_SIZE}`",
        f"- 特征：{len(FEATURE_COLUMNS)} 列白名单；排除 `returned` / `return_reason` / `order_id`",
        f"- 测试集 n={int(metrics.iloc[0]['n_test']):,}",
        "",
        "## 测试集指标",
        "",
        "| 模型 | Accuracy | Precision | Recall | F1 | AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    name_cn = {
        "interpretable_rule_baseline": "可解释规则基线",
        "logistic_regression": "逻辑回归",
        "random_forest": "随机森林",
    }
    for _, r in metrics.iterrows():
        lines.append(
            "| {n} | {a:.4f} | {p:.4f} | {r_:.4f} | {f:.4f} | {u:.4f} |".format(
                n=name_cn.get(r["model"], r["model"]),
                a=r["accuracy"],
                p=r["precision"],
                r_=r["recall"],
                f=r["f1"],
                u=r["auc"],
            )
        )
    lines += [
        "",
        f"- **AUC 最优**：{name_cn.get(best['model'], best['model'])}（AUC={best['auc']:.4f}）",
        "",
        "## 模型说明",
        "",
        "1. **可解释规则基线**：`size_mismatch × ordered_multiple_sizes` 组训练集退货率作概率（见 `model_comparison_rules.md`）。",
        "2. **逻辑回归**：类别 One-Hot + 数值标准化，`class_weight=balanced`。",
        "3. **随机森林**：200 树，`class_weight=balanced`，与 `return_model` 同配置。",
        "",
        "## 产物",
        "",
        "- `model_comparison_metrics.csv`",
        "- `model_comparison_rules.md`",
        "",
    ]
    (OUT / "model_comparison_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(metrics[["model", "accuracy", "precision", "recall", "f1", "auc"]].to_string(index=False))
    print(f"\nWrote under {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
