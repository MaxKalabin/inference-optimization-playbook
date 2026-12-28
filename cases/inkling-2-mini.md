# Inkling 2 Mini

Measured on November 21, 2026 with Maya, Unsloth UD-Q4_K_XL, one RTX 3090 at 300 W and 8-channel DDR4-2133. The GPU uses PCIe 3.0 x16. The 24 physical MoE layers hold 128 experts each and select 8 per token. The middle 12 layers execute 3 times, giving 48 visits per token. The vocabulary has 200,058 entries. Eight global attention visits retain every input position, the other 40 use the model's sliding window. The resident vision encoder shares the same GPU.

Tags: `#looped #decode #kernel #kv #long-context #drafter`

| Experiment | Result |
|---|---|
| Delay physical commitment of global KV | All 3,072 experts fit at short depth with a 1,048,576-token limit. Eager allocation at the same limit left 285 slots. [Placement](../playbook/03-expert-profile-and-placement.md) |
| Two signed-byte activation limbs for NVFP4 | Short greedy decode reached 120.29 tok/s. Mean KL at fixed FP16 KV was 0.00003746 over 199 positions. With FP8 KV the two-limb profile solved 71/96 paired GSM8K questions, versus 73/96 with scalar experts. [Quants](../playbook/09-quants.md) |
| Selected CPU layers at deep context | At 1,048,064 synthetic KV positions, GPU staging 10.55 tok/s, exact arithmetic on 24 EPYC threads for selected layers 18.13. [CPU placement](../playbook/06-cpu-and-ram.md) |
| Signed-half lookup with the scalar reduction | 112.62-112.83 to 116.33-116.60 tok/s in paired short Python continuations. [Quantized products](../playbook/09-quants.md) |
| Copy proposals checked by the target | 488.9 tok/s on a 509-token Python edit, 113.4 on fresh prose and 113.6 on fresh code. [Speculation](../playbook/08a-round-cost-and-policy.md) |

The scalar-expert serving profile retained all 200,058 logits byte for byte across 795 forced positions on five histories. On the 96-question arithmetic panel the old and new services agreed on which questions they solved. Three generated explanations changed wording. All three invoked batched suffix verification.

## The resident engine (maya-ik2 r5, same day)

| Experiment | Result |
|---|---|
| Every expert in VRAM, a token as one CUDA graph, 1,404 → 781 launches | 57 (llama.cpp) → 112 tok/s. [Placement](../playbook/03-expert-profile-and-placement.md) |
| Token attention on tensor cores from the cache | 65K deep 53 → 84 tok/s with FP8 KV |
| NVFP4 experts on tensor cores, 2 FP16 limbs | 121.2 → 127.2 tok/s, GSM8K 74/96. [Quants](../playbook/09-quants.md) |
| Attention residuals grouped, loop messages batched | +2.5% and +0.8%, bit-exact |
| Image encoder on the CPU | 344K context with images |
| Prefill: FP8 flash tiles, cuBLAS loop gates, short prompts by groups | 2,742 tok/s at 4K, 12-token turn 56 ms. [Prefill](../playbook/07b-prefill-kernels.md) |
| DSpark windows 4-8 | acceptance and window cost in [Speculation](../playbook/08a-round-cost-and-policy.md); not shipped in this Maya build |

Final, one RTX 3090, FP8 KV, 344K window: decode 128.7 / 124.2 / 105.6 / 90.6 / 62.3 tok/s after 47 / 4K / 64K / 128K / 340K tokens, prefill 2,742 / 2,361 / 2,079 / 1,473. Engine: [Maya](https://github.com/alesha-pro/maya-inkling-mini/tree/262540e4).

## December 2026: native GSQ-RCO and Tundra

2026-12-27, 1 RTX 3090 at 300 W, 131K configured, FP8 KV. Maya `262540e4` vs Tundra path `3a0fa1488`. Each row uses the same pack across engines. Rates in tok/s, peak in MiB with DSpark.

| Pack / engine | Prefill 2K / 8K | Plain prose / code | DSpark + lookup prose / code | Peak |
|---|---|---|---|---|
| IQ3_XXS / Maya | 2,582.6 / 2,625.0 | 128.5 / 128.5 | 134.0 / 148.4 | 15,074 |
| IQ3_XXS / Tundra | 2,716.5 / 2,633.4 | 130.8 / 130.7 | 151.4 / 155.6 | 13,680 |
| IQ2_S / Maya | 2,588.5 / 2,639.0 | 133.4 / 133.3 | 152.1 / 156.8 | 13,654 |
| IQ2_S / Tundra | 2,728.9 / 2,645.3 | 134.9 / 134.8 | 157.9 / 165.2 | 12,228 |

The old [DSpark estimate](../playbook/08a-round-cost-and-policy.md) (`SD-16`) was not this runner. The new path used [native IQ1_M](../playbook/07b-prefill-kernels.md), planar Q8_0, lookup and [width-invariant verify](../playbook/08b-verify-and-rollback.md). The first verify implementation failed. The corrected one matched 640/640 IDs.

### A 12 GiB cap changes the decision, 2026-12-28

[Release](https://github.com/alesha-pro/Tundra/tree/707f71c93) vs Strata v0.2.43, `IQ3_XXS`, 1 RTX 3090 with 12,288 MiB reserved by a test allocation. In the completed 64K plain series, Strata / Tundra auto / Tundra Q4 KV at 65,000 tokens gave 16.47 / 18.05 / 83.48 decode but 1,265.62 / 987.54 / 1,030.65 prefill tok/s. At 40,960, loading the draft erased the plain Q4 advantage. Use the [depth test](../playbook/16-long-context-and-kv-quantization.md) before enabling it.

`IQ3_S` weighs 10.64 GiB vs 9.22 for `IQ3_XXS` and 7.82 for `IQ2_S`. [Compact dispatch](../playbook/14-benchmarking-and-traps.md) depends on runtime capability, not just compiled code. No physical Ada or A100 rate follows from that check. Guard equal-size FP16 and BF16 [snapshots](../playbook/11-sessions-and-prompt-cache.md).
