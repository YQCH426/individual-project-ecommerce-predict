"""可复现回归：验收表 AUC 区间、缓存哈希拒载。"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_acceptance_auc_bands():
    path = ROOT / "outputs" / "tables" / "model_comparison_metrics.csv"
    assert path.exists()
    df = pd.read_csv(path)
    for model, lo, hi in (
        ("logistic_regression", 0.82, 0.85),
        ("random_forest", 0.82, 0.85),
    ):
        row = df.loc[df["model"] == model]
        assert not row.empty, model
        auc = float(row.iloc[0]["auc"])
        assert lo <= auc <= hi, f"{model} auc={auc}"


def test_acceptance_split_meta():
    path = ROOT / "outputs" / "tables" / "model_comparison_metrics.csv"
    df = pd.read_csv(path)
    row = df.loc[df["model"] == "random_forest"].iloc[0]
    assert int(row["random_state"]) == 42
    assert float(row["test_size"]) == 0.2
    assert int(row["n_features"]) == 22


def test_rf_n_estimators_unified():
    import return_model as rm

    assert rm.RF_N_ESTIMATORS == 200


def test_cache_rejects_wrong_csv_hash(tmp_path: Path):
    import return_model as rm

    # 写入假缓存；真实 CSV 哈希校验应使加载返回 None
    fake = tmp_path / "rf_pre_decision_n200_rs42_deadbeef.joblib"
    joblib.dump(
        {
            "version": 2,
            "csv_sha256": "0" * 64,
            "n_estimators": 200,
            "random_state": 42,
            "result": object(),
        },
        fake,
    )
    loaded = rm.load_return_model_result(
        feature_set="pre_decision",
        n_estimators=200,
        path=fake,
        csv_path=ROOT / "fashion_returns_master.csv",
    )
    assert loaded is None
