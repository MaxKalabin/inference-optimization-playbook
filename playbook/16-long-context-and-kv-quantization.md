# Long context and KV quantization

Covers Qwen4, Inkling 2 Mini, Hy4.1-Flash, Mistral-5-Nano and Muse-Glimmer on RTX 3090 with Tundra, Strata and REXL3. The B200 codec checks below are separate.

> **Read when:** a model fits at startup but slows down or runs out of memory as the prompt grows. **Skip when:** a repeated turn reads the same prefix again (see [11](11-sessions-and-prompt-cache.md)). **Ledger tags:** `#kv` `#long-context` `#quant`.

## Configured window vs filled depth

A server that accepts `--max-context 262144` has not necessarily allocated that many slots, much less read that many tokens. Record the requested limit, effective limit, positions already populated, fresh tokens read now, restored positions and output room. A 256K limit with 192 input tokens is a short test. A prompt of 262,048 in that same window leaves 96 positions (calc).

I test a unique cold prompt first. Then I hold the input IDs fixed, change only the format, and run greedy with drafting disabled. A second comparison lets the planner spend freed bytes on experts or a drafter. It answers a different question. A cap on a 24 GB RTX 3090 changes capacity, not bandwidth, SM count or driver overhead.

### Qwen4, the workspace sets the limit, 2026-12-17 (`PL-30`)

REXL3 v0.1.4, SAGE 3.89 bpw, 1 RTX 3090, 17.71 GiB GPU weights and a 38.15 GiB host table. The 5 GiB reserve prevented even a 32K window. With prefill chunks at most 512, I cut the reserve to 1,152 MiB. Serial BF16 KV reached 197,888 configured and 197,857 populated. Two cards tested separately found their needles. At 210,432 graph capture failed, and at 262,144 allocation failed. The runner rejected Q4 KV. Do not infer a working Q4 path from a command-line option.

## What grows with each token

For ordinary attention, sum this over layers and live sequences (calc):

`stored positions x KV heads x (K width x bytes/K element + V width x bytes/V element)`

Add scales, offsets, padding, page tables and index storage. A ring stops growing at its width. A latent cache may store one compressed vector and a separate index. Recurrent state often has a fixed cost per sequence. Count independent state per logical visit, not just physical weights. Count shared pages once until copy-on-write splits them.

Per GPU, subtract weights, fixed buffers, graph workspace, live KV, draft state, projector, snapshots and safety margin. Record virtual reservation, committed pages, populated rows, pinned host spill and process and device peaks separately. Reusable scratch is not two allocations. Convert the remaining budget into [expert slots](03-expert-profile-and-placement.md).

- **Qwen4, Tundra v0.2.0.** The 10 QSA layers use 20,480 B/token at FP16 or BF16, 10,560 at FP8 or Q8 and 5,760 at Q4. This excludes the index and 30 GDN layers. A smaller ring does not shrink all 3.
- **Inkling 2 Mini.** The 8 global visits grow, 40 local visits wrap at 1,536. Global storage for 262,144 slots (calc): FP16 8 GiB, FP8 4.125, Q8 4.25, Q4 2.25. Lazy commitment let short turns keep the experts (`PL-14`). The [host-layer test](06-cpu-and-ram.md) used a synthetic tail (`MS-13`), not a filled 1M request.
- **Nano.** In the Tundra `sm_86` runner the index changes precision too. BF16 -> Q4 at 262,144 slots saved 2,070 MiB (`PL-28`). The portable path kept a BF16 index and needed 1,224 MiB for Q4 instead of 810. Compare actual layouts, not option names.

## Q4, Q8 and the reference at the same depth

### Filled requests, 2026-12-17 to 2026-12-28

Rates are tok/s on 1 RTX 3090 per run. A dash alone means not recorded. Window / filled / fresh uses `all` only for a fresh input. A group of values in a cell follows the format order. Peaks are MiB, not cache payload. For the 256K Qwen4 sweep the log gives a depth label, not an exact input count. I keep that label rather than treating it as 262,144 fresh tokens.

| Model / engine / hardware | Window / filled / fresh | K / V format | Peak MiB per GPU / slots | Cold prefill / TTFT | Plain / drafted decode | Quality / decision |
|---|---|---|---|---|---|---|
| Qwen4 SAGE, REXL3, 24 GB | 197,888 / 197,857 / all | BF16 / BF16 | 23,986 | 2,239.2-2,250.2 / 87.929-88.360 s | - / - | 2 needles, 31 positions left (calc) |
| Qwen4 IQ3_XXS, Tundra v0.2.0, 300 W | 262,144 / 38,800 / - | FP16, Q8, Q4 for both | 21,316 / 21,860 / 20,660 | 4,365.53 / 6,415.24 / 5,402.47; TTFT - | - / 252.14, 222.05, 217.52 | (1 run) per format, `QP-23` |
| Same sweep, 300 W | 262,144 / 256K / - | FP16, Q8, Q4 for both | 21,316 / 21,860 / 20,660 | 3,691.37 / 4,792.77 / 4,220.40; TTFT - | - / 197.17, 191.65, 226.27 | (1 run) per format, no quality ranking |
| Inkling IQ3_XXS, Tundra v0.2.0, 12 GiB cap | 64K / 40,960 / - | auto FP8 vs Q4 | total includes 12,288 balloon | 1,104.95 vs 1,102.00 / - | 53.86 vs 93.77 / - | 2 runs, compare plain only |
| Same capped path | 64K / 65,000 / - | auto FP8 vs Q4 | same cap | 987.54 vs 1,030.65 / - | 18.05 vs 83.48 / - | Check expert slots before drafting |
| Hy4.1 Maya-S, Tundra, 24 GB | 262,144 / 262,048 / all | Q4 latent | - / 178 primary | 1,082.7 / - | - / 9.68 | 96 outputs (1 run), failed KL gate |
| Muse IQ3_XXS, Strata `bf172658f`, 12 GiB target | 256K / 260,656 / all | K8 / V4 | 11,760 | 1,474 / - | 54.9 / - | 6/6 facts, serial |
| Same pack and input, 16 GiB target | 256K / 260,656 / all | INT8 / INT8 | 14,102 | 1,509 / - | - / 210.9 | 6/6 facts, DFlash2 |
| Muse IQ3_XXS, Strata v0.2.43 vs Tundra v0.2.0, 300 W | 256K / 256,000 / - | runner presets | 21,792 vs 14,172 | 1,040.18 vs 1,397.60 / - | - / 47.12 vs 66.54 | 128 outputs, 2 runs per arm, bundle (`AG-30`) |

### Single-run KV format probes, 2026-12-28

Each comparison here is **(1 run)** per format on a 24 GB RTX 3090, Tundra v0.2.0. These are not the ABBA release pairs. Compare only within a line.

- **Inkling IQ3_XXS, plain, 65K.** FP16 / BF16 / FP8 / Q8 / Q4: 84.14 / 84.67 / 78.03 / 83.21 / 83.96 tok/s at 14,390 / 14,390 / 13,250 / 13,284 / 12,592 MiB. Q4 did not show the large speed gain seen when experts were displaced under the cap.
- **Muse IQ3_XXS, DFlash2, 131K.** Auto / FP16 / FP8 / Q4: 99.12 / 56.63 / 45.81 / 82.99 tok/s, with 2.90 / 2.52 / 2.14 / 2.43 emissions per round. Smaller peak did not predict the winner.
- **Qwen4 IQ3_XXS, DFlash2, 256K panel.** BF16 and FP8 gave 219.67 and 189.41 tok/s with 67.89% and 54.10% acceptance. Compare with the other 3 formats above, not with the separate 200,000-token series.

### What the controls change

- **Qwen4 (`QP-23`).** DFlash2 acceptance at the deeper sweep point was 58.12 / 61.76 / 64.75%. The shallow order reversed. Missing plain controls and changing continuations rule out a kernel ranking. The earlier Strata [bundle](08b-verify-and-rollback.md) (`SD-20`) proved coexistence, not Q4 KV accuracy.
- **Inkling (`QP-21`, `PL-29`).** In a separate ABBA at the same 12 GiB cap, FP8 -> Q4 took 40,960 plain decode from 63.5 to 95.3 and 16,384 DSpark from 36.0 to 52.4. In the release comparison above, Strata plain gave 45.59 and 16.47 at 40,960 and 65,000. Loading DSpark cost so many slots that the 40,960 Tundra drafted modes fell to 14.13-14.75. At 512, Q4 with DSpark gave 244.44. These are different runs, not a single curve.
- **Hy4.1 (`QP-22`).** On 1 card, FP16 / FP8 / Q8 / Q4 pinned KV was 3,456 / 1,728 / 1,776 / 912 MiB. GPU KV fell from 657.2 to 173.5 MiB across the endpoints. The long Q4 run still transferred 2,101,248,000 bytes from the host. Against FP16 on 5,760 positions, Q8 / BF16 / FP8 / Q4 KL was 0.0515 / 0.0523 / 0.1765 / 0.3706. None passed this test's 0.01 gate. Matching 576/576 plain and DFly tokens within Q4 did not make Q4 equal to FP16. A separate TP2 check put Q4 KV at 947.6 MiB on device with no pinned spill, vs FP16 at 3,132.2 MiB plus 576 MiB pinned. Keep the reference until protected latent components pass.
- **Muse (`QP-24`).** Direct INT8 tensor-core attention avoided BF16 expansion. The asymmetric pack spent 5,512 B/token vs 6,968 for INT8. Across the optimized builds, 12 GiB target serial rose from 46.9 to 54.9 and 16 GiB drafted from 121 to 210.9. Do not divide the two endpoints to estimate a drafter gain. Under the smaller budget, even `IQ2_XS` with draft needed 12,116 MiB vs 11,796 usable at 256K. It fit at 128K.

## When saving memory does not save time

On [Ling at 32K](09-quants.md) (`PL-24`), INT8 saved 102 MiB. Decode stayed flat and 3/4 greedy hashes changed. On Muse (`PL-35`), simply raising capacity made the attention splitter use blocks of 2,048. At 4,088 tokens the FP8 round rose from 26.66 to 29.93 ms. Only 10 CTAs fed 82 SMs. Fixed 256-row chunks and an ordered FP32 fold restored 26.55 ms and width parity across bucket boundaries.

On Qwen2.5-7B BF16, 1 RTX 3090, 2026-12-20 (`QP-38`), Distance-KV at 64K kept 52.1% of the bytes against a 50% target. Decode rose from 24.09 to 29.34 tok/s, but simple sink plus recent reached 34.67. Single-needle recall fell from an already poor 2/16 to 0/16. I rejected it. For hard resets where block zero disappears see [11](11-sessions-and-prompt-cache.md) (`AG-23`).

### B200 only, December 2026: use a fused control

Qwen3-32B BF16, 32,768 prose prefix, batch 8, 8 warmup steps, 3 x 256 timed steps without EOS stopping (`QP-37`). These are aggregate rates. Resident GiB include KV, buffers and codec after warmup, not total device peak. The separate thinking-on tool check used 50 tasks.

- **BF16 SDPA:** 215.77 tok/s, 64.562 GiB, 47/50 tools.
- **MSLK INT4:** 156.46 tok/s, 18.158 GiB, 45/50. Split-K fused unpack with attention, not the new-vector write.
- **KVBits, 3,600 steps:** 64.80 tok/s, 2.305 GiB, 40/50. Further reasoning training gave 36/50. In an earlier harness KVBits beat unfused INT4 at 80.17 vs 25.48 aggregate tok/s. At batch 1 and 8K it used more memory, 0.81 vs 0.55 GiB. Do not compare those speeds to the fused series.
- **DEFECT Q16:** 34.36 tok/s, 9.563 GiB, 46/50. V was INT2, 16 denotes metadata. I would retest it only for memory pressure with a fused path, correct padding and per-row positions.

Muse, llama.cpp `b13729` on B200 (`QP-29`): change only 13 global layers at 32K, keep 39 sliding layers FP16. FP16 -> Q4_0 removed 299 MiB of payload but dropped 94.2 -> 67.2 tok/s (micro, 10 warm steps, microbatch 512). Separate sampled macro score fell 91.95 -> 90.42%. Do not combine this with the [ternary sizing test](09-quants.md) or claim a 12 GB card fit.

## Transfer checklist

1. Log the real window after fallback. Fill short, intermediate and near-edge requests with room for the same output. Record fresh and restored counts.
2. Trace committed MiB per GPU, host traffic and slots at each depth. Separate fixed state, rings, snapshots and per-position growth.
3. Sweep supported K and V formats with the same inputs, weights, placement and chunk. Compare plain first, then draft on with the same reservation.
4. Let the planner spend freed capacity in a separate run. Find the first tested depth that changes the decision, or report that none did.
5. Run [fixed-history and application checks](15-quality-and-release-gates.md) at depth and after restore. Report TTFT, worst rolling decode, acceptance and failures separately.
