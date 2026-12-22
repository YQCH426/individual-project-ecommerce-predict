"""研究主线：理论阶段链文案（非订单级因果）。"""

STAGE_CHAIN_MD = """
```text
② 天池宏观行为     →  下单前「犹豫 / 感知风险」（用户级弃购约 52%；事件级次数仅对照）
        ↓ 构念衔接（样本不对齐，禁止 join 成同一 SKU）
①③ 服装退货主表   →  下单后「期望落差」（尺码/评价 → 退货；默认 pre_decision≈0.72）
        ↓ 对照扩展（品类树仍不同）
⑤ REES46 可读品类 →  换品类看漏斗形态差异（不解释①的退货率）
```
"""

STAGE_CHAIN_CAPTION = "一条「研究叙事链」，不是同一批订单的因果链。"


def render_stage_chain(st_module) -> None:
    st_module.subheader("研究主线：理论阶段链（非订单级因果）")
    st_module.markdown(STAGE_CHAIN_MD)
    st_module.caption(STAGE_CHAIN_CAPTION)
