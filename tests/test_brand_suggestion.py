"""品牌知识库：可建议，但解析时不得静默写入 is_premium。"""

from __future__ import annotations

from prompt_evidence import match_brand_suggestion, parse_product_query


def test_lululemon_suggestion_does_not_auto_premium():
    parsed = parse_product_query("想买 lululemon define 上衣")
    assert parsed.get("is_premium") is None
    sug = parsed.get("brand_suggestion") or match_brand_suggestion("lululemon")
    assert sug is not None
    assert sug.get("tier_hint") in (0, 1)
    assert "专属" not in (sug.get("checklist_cn") or "") or "非" in (
        sug.get("checklist_cn") or ""
    )


def test_wool_still_parses_fabric():
    parsed = parse_product_query("羊毛修身针织衫")
    assert parsed.get("fabric") == "wool"
    assert parsed.get("fit_type") == "slim"
