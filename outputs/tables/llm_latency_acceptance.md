# 验收：真实 LLM 响应延迟（开题 ≤3s）

- 总评：**通过**
- SLA：平均响应 ≤ **3000 ms**（开题 4.2）
- live 成功次数：4
- mean / p50 / p95 / max (ms)：1907.54 / 1933.78 / 2076.61 / 2081.42
- mean≤SLA：True
- p50≤SLA：True
- p95≤SLA：True（参考；开题主指标为平均）

## 口径

- 仅统计 `live_status=live_ok` 的 DeepSeek API 往返耗时（不含畸形压测用例）。
- 模型：`deepseek-chat`；`temperature=0.2`，`max_tokens=700`，JSON 模式。

## 用例

| case | category | api_latency_ms | status |
|---|---|---:|---|
| C01 | trousers | 2081 | live_ok |
| C02 | shoes | 1681 | live_ok |
| C03 | accessories | 2049 | live_ok |
| C04 | dress | 1818 | live_ok |