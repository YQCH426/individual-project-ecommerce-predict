"""
特征组消融（固定防泄漏分层划分）。

特征组（与双阶段理论 / H2 对齐）：
  - GAP_PROXY：期望落差 + 信息搜索代理
      fit_type, fabric, size_ordered, size_usual, size_mismatch,
      ordered_multiple_sizes, avg_review_rating, num_reviews,
      reviews_read, size_chart_viewed, model_shown
  - BASIC：其余白名单特征（价格/地区/品类/历史倾向等）

消融配置：
  1. full                         — 全特征
  2. without_gap_proxies          — 去掉期望落差/信息搜索代理组
  3. gap_proxies_only             — 仅用落差代理组
  4. full_minus_size_mismatch     — 全特征去掉最强代理 size_mismatch
  5. gap_minus_size_mismatch      — 仅落差组再去掉 size_mismatch（敏感性）

模型：逻辑回归 + 随机森林（与 07 对比一致）
划分：random_state=42, stratify=returned, test_size=0.2
排除：returned / return_reason / order_id

输出：
  outputs/tables/feature_group_definitions.csv
  outputs/tables/feature_ablation_metrics.csv
  outputs/tables/feature_ablation_summary.md
"""

from __future__ import annotations

import sys
from pathlib import Path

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

# ---------------------------------------------------------------------------
# 特征组定义
# ---------------------------------------------------------------------------
GAP_PROXY_CAT = ["fit_type", "fabric"]
GAP_PROXY_NUM = [
    "size_ordered",
    "size_usual",
    "size_mismatch",
    "ordered_multiple_sizes",
    "avg_review_rating",
    "num_reviews",
    "reviews_read",
    "size_chart_viewed",
    "model_shown",
]
GAP_PROXY = GAP_PROXY_CAT + GAP_PROXY_NUM
BASIC = [c for c in FEATURE_COLUMNS if c not in GAP_PROXY]

# 断言分组覆盖且不泄漏
assert set(BASIC) | set(GAP_PROXY) == set(FEATURE_COLUMNS)
assert not (set(BASIC) & set(GAP_PROXY))
assert "size_mismatch" in GAP_PROXY
assert "returned" not in FEATURE_COLUMNS


def _split_cat_num(cols: list[str]) -> tuple[list[str], list[str]]:
    cat = [c for c in cols if c in CATEGORICAL_FEATURES]
    num = [c for c in cols if c in NUMERIC_FEATURES]
    unknown = [c for c in cols if c not in FEATURE_COLUMNS]
    if unknown:
        raise ValueError(f"未知特征（不在白名单）：{unknown}")
    return cat, num


def build_model(model_name: str, cols: list[str]) -> Pipeline:
    cat, num = _split_cat_num(cols)
    transformers = []
    if cat:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat)
        )
    if num:
        if model_name == "logistic_regression":
            transformers.append(("num", StandardScaler(), num))
        else:
            transformers.append(("num", "passthrough", num))
    if not transformers:
        raise ValueError("特征集为空，无法建模型")

    pre = ColumnTransformer(transformers)
    if model_name == "logistic_regression":
        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            solver="lbfgs",
        )
    elif model_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        raise ValueError(model_name)
    return Pipeline([("pre", pre), ("clf", clf)])


ABLATIONS: list[dict] = [
    {
        "ablation_id": "full",
        "label_cn": "全特征",
        "features": list(FEATURE_COLUMNS),
        "note": "22 列白名单全开",
    },
    {
        "ablation_id": "without_gap_proxies",
        "label_cn": "去掉期望落差/信息搜索代理组",
        "features": list(BASIC),
        "note": "仅 BASIC（价格/地区/品类/历史等）",
    },
    {
        "ablation_id": "gap_proxies_only",
        "label_cn": "仅用落差代理组",
        "features": list(GAP_PROXY),
        "note": "仅 GAP_PROXY（尺码/版型/面料/信息搜索）",
    },
    {
        "ablation_id": "full_minus_size_mismatch",
        "label_cn": "全特征去掉 size_mismatch",
        "features": [c for c in FEATURE_COLUMNS if c != "size_mismatch"],
        "note": "回应“用结果预测结果”：剔除最强落差代理",
    },
    {
        "ablation_id": "gap_minus_size_mismatch",
        "label_cn": "落差组去掉 size_mismatch",
        "features": [c for c in GAP_PROXY if c != "size_mismatch"],
        "note": "落差组内再剔除 size_mismatch 的敏感性",
    },
]


def eval_one(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_proba)),
    }


def write_group_defs() -> pd.DataFrame:
    rows = []
    for c in FEATURE_COLUMNS:
        if c in GAP_PROXY:
            grp = "GAP_PROXY"
            role = "期望落差/信息搜索代理"
        else:
            grp = "BASIC"
            role = "基础交易/画像特征"
        rows.append(
            {
                "feature": c,
                "feature_group": grp,
                "role": role,
                "is_size_mismatch": c == "size_mismatch",
                "dtype_role": "categorical" if c in CATEGORICAL_FEATURES else "numeric",
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "feature_group_definitions.csv", index=False)
    return out


def write_summary(metrics: pd.DataFrame) -> None:
    # 以 RF 的 full 为参照写 ΔAUC
    lines = [
        "# 特征组消融报告",
        "",
        f"- 划分：`random_state={RANDOM_STATE}`，`stratify=returned`，`test_size={TEST_SIZE}`",
        "- 防泄漏：排除 `returned` / `return_reason` / `order_id`",
        "- **说明**：`size_mismatch=|size_ordered−size_usual|` 为下单时可观测代理，"
        "不是 `return_reason`；去掉它用于回应“用结果预测结果”的质疑。",
        "",
        "## 特征组",
        "",
        f"- **GAP_PROXY**（n={len(GAP_PROXY)}）：{', '.join(GAP_PROXY)}",
        f"- **BASIC**（n={len(BASIC)}）：{', '.join(BASIC)}",
        "",
        "## 测试集指标",
        "",
        "| 消融 | 模型 | n_feat | Accuracy | Precision | Recall | F1 | AUC | ΔAUC vs full |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    ref = {}
    for model in metrics["model"].unique():
        sub = metrics[(metrics["model"] == model) & (metrics["ablation_id"] == "full")]
        if len(sub):
            ref[model] = float(sub.iloc[0]["auc"])

    for _, r in metrics.iterrows():
        base = ref.get(r["model"])
        d = float(r["auc"]) - base if base is not None else float("nan")
        lines.append(
            "| {lab} | {m} | {nf} | {a:.4f} | {p:.4f} | {rc:.4f} | {f:.4f} | {u:.4f} | {d:+.4f} |".format(
                lab=r["label_cn"],
                m=r["model"],
                nf=int(r["n_features"]),
                a=r["accuracy"],
                p=r["precision"],
                rc=r["recall"],
                f=r["f1"],
                u=r["auc"],
                d=d,
            )
        )

    # 关键结论（RF）
    rf = metrics[metrics["model"] == "random_forest"].set_index("ablation_id")
    lines += ["", "## 结论要点（以随机森林为例）", ""]
    if {"full", "without_gap_proxies", "gap_proxies_only"} <= set(rf.index):
        auc_full = float(rf.loc["full", "auc"])
        auc_no = float(rf.loc["without_gap_proxies", "auc"])
        auc_gap = float(rf.loc["gap_proxies_only", "auc"])
        lines.append(
            f"- 去掉落差/信息搜索代理组：AUC {auc_full:.4f} → {auc_no:.4f}（Δ={auc_no - auc_full:+.4f}）"
        )
        lines.append(
            f"- 仅用落差代理组：AUC={auc_gap:.4f}（相对 full Δ={auc_gap - auc_full:+.4f}）"
        )
    if "full_minus_size_mismatch" in rf.index:
        auc_drop = float(rf.loc["full_minus_size_mismatch", "auc"])
        lines.append(
            f"- 去掉 `size_mismatch` 后 AUC={auc_drop:.4f}"
            f"（Δ={auc_drop - float(rf.loc['full', 'auc']):+.4f}）；"
            "若仍显著高于无代理组，则绩效不只依赖该单列。"
        )
    lines += [
        "",
        "## 产物",
        "",
        "- `feature_group_definitions.csv`",
        "- `feature_ablation_metrics.csv`",
        "",
    ]
    (OUT / "feature_ablation_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    write_group_defs()

    df = load_returns_dataset(CSV)
    X, y = prepare_features(df)
    assert_no_label_leakage(X)
    X_tr, X_te, y_tr, y_te = make_stratified_split(X, y)

    rows = []
    for cfg in ABLATIONS:
        cols = cfg["features"]
        assert not (set(cols) & {"returned", "return_reason", "order_id"})
        for model_name in ("logistic_regression", "random_forest"):
            pipe = build_model(model_name, cols)
            pipe.fit(X_tr[cols], y_tr)
            proba = pipe.predict_proba(X_te[cols])[:, 1]
            pred = pipe.predict(X_te[cols])
            m = eval_one(y_te, pred, proba)
            rows.append(
                {
                    "ablation_id": cfg["ablation_id"],
                    "label_cn": cfg["label_cn"],
                    "note": cfg["note"],
                    "model": model_name,
                    "n_features": len(cols),
                    "features": ";".join(cols),
                    **m,
                    "random_state": RANDOM_STATE,
                    "test_size": TEST_SIZE,
                }
            )
            print(
                f"{cfg['ablation_id']:28s} {model_name:22s} "
                f"AUC={m['auc']:.4f} F1={m['f1']:.4f}"
            )

    metrics = pd.DataFrame(rows)
    # 稳定排序
    order = {c["ablation_id"]: i for i, c in enumerate(ABLATIONS)}
    metrics["_o"] = metrics["ablation_id"].map(order)
    metrics = metrics.sort_values(["_o", "model"]).drop(columns="_o").reset_index(drop=True)
    metrics.to_csv(OUT / "feature_ablation_metrics.csv", index=False)
    write_summary(metrics)
    print(f"\nWrote under {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
