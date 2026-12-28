# Pruning, merging and changing the computation graph

Covers GLM-5.3-Flash, Qwen3.6-35B-A3B, Laguna S 2.1 117B, MiniMax-M3.1-Flash, Qwen3.8-27B, Inkling, Qwen4, Qwen3-8B and Muse-Glimmer.

> **Read when:** a change drops experts, repeats layers, swaps task weights or steers reasoning. **Skip when:** only storage precision changes (see [09](09-quants.md)). **Ledger tags:** `#pruning` `#looped` `#quality-risk`.

The question that always comes up: if VRAM is short, why not drop the cold experts?

## How to score importance

- **Pick frequency is a bad importance metric.** For GLM the correlation of frequency with an honest REAP score (`mean(router weight × ‖expert output‖)` over the tokens where the expert was picked) was -0.22.
- **"Router weight × input norm"** is a good cheap substitute for REAP (correlation 0.947). You do not need to run the experts again.
- The REAP ranking is stable: correlation between halves of the data 0.994, overlap of the "keep 108" set 0.946.

## What the experiments gave

| Experiment | Result |
|---|---|
| GLM-5.3-Flash: keep 108 of 288 experts (-62.5%) by REAP | 19-22 of 25 tasks vs 4-9 for frequency and random selection. But we did not trust the model. The pruned build on 4 cards gave 10.8 tok/s. A month later the full model on another engine ran at 79 tok/s at 2 bits (fully in VRAM) and 43 tok/s at 3 bits (with offload to RAM). Engines, power limit and speculation differ (the full model had MTP length 1), so this is a reference point, not a clean comparison |
| GLM: the router is forbidden to pick experts outside VRAM (pruning on the fly) | KL to BF16 0.372 with 34% forbidden and 0.650 with 50%, vs 0.047 for the full 3.05 and 0.121 for 2.05. Forbidding a third of the experts is worse than losing a bit on all of them |
| GLM: REAM (merge removed experts into the remaining ones) vs REAP | layer output error 0.449 vs 0.146 for plain removal (1 layer, 991 positions, the metric is layer output, not model quality). Mean cosine between experts 0.016: they are almost orthogonal, there is nothing to merge |
| Qwen3.6-35B-A3B: half of the experts by a code calibration | HumanEval+ 146/164, same as the full Q4 and much better than the full Q2 (121/164). Prefill +25.7%, **decode +1.6%** |
| Laguna S 2.1 117B: REAP 50% | lost to the plain Q2 of the full model (HumanEval+ 119 vs 138) |
| MiniMax: skip RAM experts with a small routing weight | at threshold 0.45 top-1 98.9%, KL 0.0049. The quality gate was not passed |
| MiniMax: top-3 and top-2 instead of top-4 | NLL +46% and up to +250%, rejected |
| Qwen3.8-27B dense → MoE by slicing the FFN without training | GSM8K 83% → 5%. Neuron firing frequency is the wrong metric: 19.6% of "rare" neurons carried 20.9% of the energy |

## Conclusion

- Removing experts saves memory, not decode time, as long as the model fits (top-k is the same). It gives time only if it removes offload completely.
- Naive cuts (by "not in VRAM" or by frequency) break quality harder than losing a bit.
- REAP vs fewer bits: lost once (Laguna, a general task set), won once (Qwen3.6, code only). On wide MoEs and a narrow task you can remove half of the experts almost for free, but test on every domain that will be in the work ([03](03-expert-profile-and-placement.md): vision experts).
- **Our default recommendation: when VRAM is short, keep all experts in RAM and change the bits. Consider pruning only for a narrow task and with a check on every domain.** If RAM is enough, offload is almost always cheaper in quality.

## What changes besides the file size? (December 2026)

### Count logical visits before adding a loop

[Inkling](../cases/inkling-2-mini.md) is native: 24 physical layers, the middle 12 visited 3 times, 48 visits, separate global and sliding states. Placement depends on visits per byte (`MS-13`), not just physical layer count. Forcing 16 of Qwen4's 40 layers through 3 passes would mean 72 visits, including 54 recurrent and 18 sparse visits (calc). That is not a measured speedup. Compare a normal pass, repeat with and without carried state, and a normal pass with an equal compute budget. Keep state per visit and score completion, not just depth.

### Qwen4 task cartridges, B200, 2026-12-28 (`QP-32..33`)

Keep the full low-bit model as the alternative. I scored greedy generations with MTP off and 16,384 slots. Agent score is the equal mean of tools, code and repair. These are practical alternatives, not matched bytes or runtimes.

| Representation | Agent score | Executable scenes /16 |
|---|---|---|
| Full UD-IQ2_XXS | 85.0% | 5 |
| Full UD-IQ1_S | 85.6% | 5 |
| 64 whole experts, Q4_K union | 20.6% | 0 |
| 25% channels, Q4_K union | 32.2% | 0 |
| 25% channels, Q4_K mixed | 59.4% | 0 |

All 27 compact variants missed the scene gate. Mixed donors helped repair, but donor count changed too. The transposed channel path expanded to BF16 before GEMM. Its fixed-stream replay is not packed serving speed. I would not build the kernel until quality beats the full low-bit control.

After 28 distillation updates, dev KL on the 64-expert model went 4.00157 -> 3.84388 -> 4.02150 after Q4_K repack. The channel path gave 2.38833 -> 2.22306 -> 2.39103. Even a no-training repack changed over 83% of the last 12 layers' down blocks. Test the shipped pack and keep a no-op repack control. Try a separate adapter before folding it again.

### Muse-Glimmer, B200 only, 2026-12-27 to 2026-12-28

- **Depth (`QP-34`).** Removing 12 of 39 sliding layers, healing and quantizing to INT4 gave KL 0.348126 vs 0.891628 for a protected hybrid at equal text payload (12.002 GiB, calc). Both missed the BF16 reference. Timing used dense BF16 after dequantization. It cannot establish packed throughput. Retest only after quality recovery.
- **Specialists (`QP-40`).** BF16 rank-32 adapters, greedy low effort: mean tokens 458.2 base, 1,935.0 math, 1,703.8 code, 524.4 concise. Forward specialists suppressed termination. Merging amplified aligned changes. Retry with matched update norms and a grader that rejects unfinished reasoning.
- **Reasoning length (`QP-35`).** vLLM 0.36.0, 380 sampled requests per arm at `xhigh`, cap 32,768. Weights were unpacked to BF16. An additive direction only in the reasoning channel after 1,024 tokens cut Q4_K_M mean length 4,623 -> 2,514. Macro 94.3 -> 94.6% had an interval spanning zero. On `IQ2_XS` macro fell 93.4 -> 91.3% and AIME 90.8 -> 80.8%. Mean KL 0.191 missed the planned 0.08 limit. Not a default or a packed latency result. Repeat on math with lower strength, fixed budgets and full generation.

### Change weights without another matmul (Qwen3-8B, December 2026, `AG-24`)

On EPYC 7642, BF16 CPU, page-mapped adapters over 8 layers took 54.963 ms to attach, 38.244 to switch and 23.522 to restore. Restored logits matched exactly. Held-out SQL / math scored 83.3 / 95.8% vs 91.7 / 100% for rank-8 LoRA. The CPU used 4 KiB pages. RTX 3090 VMM granularity was 2 MiB. Retest a coarser trained layout rather than quoting a GPU gain.

## Transfer checklist

1. Does the model fit in RAM + VRAM at some quant? Then offload first, pruning last.
2. If you prune: score with REAP or "router weight × input norm", never with frequency.
3. Calibrate and test on every input type of the real load, including images, tables and other languages.
4. Compare against the full model at fewer bits with the same memory footprint. That is the real competitor.
5. Do not expect decode speed from pruning unless it removes offload.
