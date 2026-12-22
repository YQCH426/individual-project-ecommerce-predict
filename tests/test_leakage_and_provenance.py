"""关键单测：泄漏列、主表哈希、品类推断。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_feature_columns_exclude_leakage():
    import return_model as rm

    leak = set(rm.DROP_COLUMNS) & set(rm.FEATURE_COLUMNS)
    assert not leak, f"FEATURE_COLUMNS 含泄漏字段：{leak}"
    assert "return_reason" in rm.DROP_COLUMNS
    assert "order_id" in rm.DROP_COLUMNS


def test_fashion_csv_sha256_matches_provenance():
    csv_path = ROOT / "fashion_returns_master.csv"
    assert csv_path.exists(), "缺少 fashion_returns_master.csv"
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    import return_model as rm

    assert digest == rm.EXPECTED_CSV_SHA256
    assert csv_path.stat().st_size == 5_381_133


def test_official_source_records_kaggle_download_page():
    url_file = ROOT / "data" / "OFFICIAL_SOURCE.url.txt"
    provenance = ROOT / "outputs" / "tables" / "fashion_returns_provenance.md"
    expected = "https://www.kaggle.com/datasets/sergionefedov/will-this-order-come-back"
    assert expected in url_file.read_text(encoding="utf-8")
    text = provenance.read_text(encoding="utf-8")
    assert expected in text
    assert "11038515" in text
    assert "418ca35aa9687163825d6e3f4e2431e823f3e14e11fb9bf78c53f81cd1dd2dbd" in text
    assert "教学订单表" in text
    assert "C:\\Users\\" not in text
    assert "C:/Users/" not in text


def test_pre_decision_excludes_size_mismatch():
    import return_model as rm

    assert "size_mismatch" not in rm.PRE_DECISION_FEATURES
    assert "size_mismatch" in rm.AT_ORDER_FEATURES


def test_infer_category_lingerie_from_notes():
    from prompt_evidence import infer_category_from_text

    assert infer_category_from_text("想买一件内衣套装") == "lingerie"


def test_premium_from_price_uses_cny_bands():
    from prompt_evidence import premium_from_price

    hi = premium_from_price(899, category="dress", currency="CNY")
    lo = premium_from_price(39, category="dress", currency="CNY")
    assert hi.get("is_premium") == 1
    assert lo.get("is_premium") == 0
