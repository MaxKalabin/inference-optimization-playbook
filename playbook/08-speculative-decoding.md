# Speculative decoding

Covers Qwen4, Flash-Next, DeepSeek, GLM, MiniMax, Hy4, Ling, Inkling, Muse-Glimmer, MiniCPM5 and Qwen3. Offload, resident models and batch tests have different controls.

> **Read when:** a drafter is available, acceptance falls at depth or verify changes tokens. **Skip when:** the model spends its time on cold input (see [07](07-prefill.md)). **Ledger tags:** `#drafter` `#decode` `#kv` `#quality-risk`.

A drafter proposes a continuation, the target model checks it as a batch ("verify"). Useful speed is the sum of emitted tokens divided by the sum of drafter time, verify time and the rest of the step. The count of correct first proposals alone does not give this result.

## Where acceptance is lost

- [08a: Round cost and policy](08a-round-cost-and-policy.md). Start here if the IDs match. Count full rounds at filled depth. On Qwen4, raising the cutoff improved acceptance but reduced throughput. A Potts tree beat a tuned independent tree by much less than it beat serial generation.
- [08b: Verify and rollback](08b-verify-and-rollback.md). Start here if the same seed diverges after rejection, restore or a change in width. Compare the accepted prefix and every state it touches. The spec-sass replay tests recovery, not draft acceptance.

## Qwen4, DFlash2 at depth, 2026-12-28 (`SD-21`)

1 RTX 3090 at 300 W, GSQ-RCO `IQ3_XXS`, BF16 PLE, Q8/INT8 KV, 262,144 window, 6 proposals at confidence 0.35, 256 greedy outputs. ABBA, 2 runs per arm, Strata v0.2.43 vs Tundra v0.2.0. The 192-token point shows both repeats. The [case](../cases/qwen4-35b-a3b.md) separates sampling from greedy.

| Filled tokens | Accepted, Tundra | Strata tok/s | Tundra tok/s |
|---|---|---|---|
| 192 | 65.35% | 276.63-276.88 | 274.74-274.81 |
| 38,800 | 59.15% | 223.87 | 223.09 |
| 65,600 | 61.47% | 228.48 | 227.60 |
| 131,072 | 60.26% | 221.29 | 220.67 |
| 200,000 | 51.74% | 185.35 | 184.88 |

Acceptance fell overall, not at every step. There is no matched draft-off arm in this curve. At 65,600, confidence 0.50 raised acceptance to 68.67% but slowed Tundra to 212.59 tok/s. Compare emitted tokens per millisecond, not the fraction accepted. For the round-count vs kernel-cost decomposition see [08a](08a-round-cost-and-policy.md) (`SD-22`), and for the KV sweep see [16](16-long-context-and-kv-quantization.md).

The vLLM n-gram loss at 4-8 streams (`SD-14`) is not a rule for batching. The Strata batch numbers (`SD-20`) are a working configuration, not a batched on/off result.

## Transfer checklist

1. Test plain and drafted generation at each populated depth with identical weights, K/V, input and placement. Hold draft memory reserved for one plain control, then release it for a second.
2. Log accepted/proposed, emitted/round, draft, verify and rollback ms, and free tok/s. Separate copy edits, fresh code, prose, language, sampling and concurrency.
3. If speed drops, split extra rounds from cost per round. If IDs differ, stop and replay the first differing position, including turn 2.
