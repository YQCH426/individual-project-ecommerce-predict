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


def test_pre_decision_timing_table_is_product_default():
    path = ROOT / "outputs" / "tables" / "decision_timing_model_metrics.csv"
    assert path.exists()
    df = pd.read_csv(path)
    pre = df.loc[df["feature_set"] == "pre_decision"]
    assert not pre.empty
    auc = float(pre.iloc[0]["auc"])
    prec = float(pre.iloc[0]["precision"])
    rec = float(pre.iloc[0]["recall"])
    assert 0.70 <= auc <= 0.74
    assert 0.35 <= prec <= 0.45
    assert 0.72 <= rec <= 0.82


def test_user_level_abandon_is_primary_metric():
    path = ROOT / "outputs" / "tables" / "user_level_conversion_stats.csv"
    assert path.exists()
    row = pd.read_csv(path).iloc[0]
    abandon = float(row["cart_abandon_rate"])
    assert 0.51 <= abandon <= 0.53


def test_pre_decision_retrain_auc_near_table():
    import return_model as rm

    csv_path = ROOT / "fashion_returns_master.csv"
    if not csv_path.exists():
        pytest.skip("no fashion csv")
    result = rm.train_return_model(
        csv_path=csv_path,
        feature_set="pre_decision",
        n_estimators=rm.RF_N_ESTIMATORS,
        random_state=42,
    )
    table = pd.read_csv(ROOT / "outputs" / "tables" / "decision_timing_model_metrics.csv")
    expected = float(table.loc[table["feature_set"] == "pre_decision", "auc"].iloc[0])
    auc = float(result.metrics["auc"])
    assert abs(auc - expected) <= 0.015, f"retrained auc={auc:.4f} vs table {expected:.4f}"
    assert result.feature_set == "pre_decision"
    assert "size_mismatch" not in (result.feature_columns or [])


def test_acceptance_split_meta():
    path = ROOT / "outputs" / "tables" / "model_comparison_metrics.csv"
    df = pd.read_csv(path)
    row = df.loc[df["model"] == "random_forest"].iloc[0]
    assert int(row["random_state"]) == 42
    assert float(row["test_size"]) == 0.2
    assert int(row["n_features"]) == 22


def test_placeholder_llm_labels_are_not_treated_as_collected(tmp_path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "llm_eval", ROOT / "scripts" / "14_llm_advice_eval.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "case_id,label_format_ok,label_theory_ok,label_notes\n"
        "C01,,,尚未采集：填真实人工标签后再对比\n",
        encoding="utf-8",
    )
    mod.LABELS_CSV = labels
    runs = pd.DataFrame(
        [{"case_id": "C01", "theory_consistency": 1.0, "format_success": True}]
    )
    assert mod.compare_testset_labels(runs) is None
    rubric = tmp_path / "rubric.csv"
    rubric.write_text(
        "case_id,score_overall_1to5\nC01,\n",
        encoding="utf-8",
    )
    scores = pd.read_csv(rubric)["score_overall_1to5"]
    assert not pd.to_numeric(scores, errors="coerce").notna().any()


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
