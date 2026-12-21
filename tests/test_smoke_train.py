"""CI 冒烟：小森林在 pre_decision 上可训，AUC 落在合理下限之上。"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_pre_decision_auc_floor():
    import return_model as rm

    csv_path = ROOT / "fashion_returns_master.csv"
    if not csv_path.exists():
        pytest.skip("no fashion csv")
    # 冒烟用较少树，只验证可训且明显高于随机
    result = rm.train_return_model(
        csv_path=csv_path,
        feature_set="pre_decision",
        n_estimators=30,
        random_state=42,
    )
    assert result.metrics["auc"] >= 0.65
    assert "size_mismatch" not in (result.feature_columns or [])
