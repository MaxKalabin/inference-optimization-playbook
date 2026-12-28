# Prefill and re-reading the prompt

Covers cold input, incremental turns and resident prompt kernels on DeepSeek, GLM, MiniMax, Qwen3.8, Hy4, Inkling, Ling, Qwen4 and Muse-Glimmer.

> **Read when:** the first answer starts late or every turn pays for input again. **Skip when:** the delay is in generation (see [08](08-speculative-decoding.md) and [16](16-long-context-and-kv-quantization.md)). **Ledger tags:** `#prefill` `#reread` `#long-context` `#kernel`.

"Re-read" here means prefill of the new tokens on top of an already processed context. In agent work it is the common case ([11](11-sessions-and-prompt-cache.md)).

## Find the limiting phase

| What the trace shows | Start here |
|---|---|
| Host reads or inter-card waits, stage bubbles, low rows per loaded expert | [07a: Data movement](07a-prefill-data-movement.md). Compare bytes per fresh token, staging and pipeline overlap. |
| The GPU stays busy, but attention, dequantization or many tiny launches dominate | [07b: Kernels](07b-prefill-kernels.md). Inspect the selected path for each tensor and shape. |
| Unchanged history comes back as fresh input | [11: Prefix restore](11-sessions-and-prompt-cache.md). Confirm the hit before optimizing a re-read. |

## Transfer checklist

1. Start with unique input. Log restored and fresh counts, first-token latency and prompt time separately.
2. Keep the model loaded. Repeat a short suffix at depth, then run the same suffix after eviction.
3. Follow the largest exposed wait into 07a or 07b. Retest through the service with the original output budget.
