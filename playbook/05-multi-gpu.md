# Several GPUs: layer split, TP, EP and the exchange between cards

Covers Qwen3.8-Flash-Next, GLM-5.3-Flash, DeepSeek V4/V4.1 Flash, MiniMax-M3.1-Flash, Hy4 Flash, Ling-3.2-air, Hy4.1-Flash, Mistral-5-Nano, Muse-Glimmer and a 280B MoE (2.3 bpw), on 1-4x RTX 3090 with PCIe 3.0, P2P on and without NVLink.

> **Read when:** there are 2 or more cards. **Skip when:** there is 1 card. **Ledger tags:** `#multi-gpu` `#layer-split` `#tp` `#ep`.

## Layer split (pipeline by layers)

The early Strata and Maya setups for DeepSeek, GLM and MiniMax used this layout. Layers are cut into contiguous pieces, the last card holds the head and the drafter. There is 1 hop between cards per token and no all-reduce. The main property for offload: **every card holds its own experts and pulls misses over its own PCIe link**.

The downside: in decode the cards work strictly in turn. On MiniMax, by nsys, 2 or more cards were busy at the same time 0% of the time. The extra VRAM goes almost entirely to experts.

Qwen Flash-Next in Strata, decode by number of cards (UD-IQ4_XS, 16K essay, RAM 4 channels NPS2):

| Cards | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Decode, tok/s | 90-93 | 121-130 | 127-129 | 118-129 |
| Prefill 64K, tok/s | 1,930 | 3,390 | 3,850 | 4,080 |

The second card gives +31-38%: on 2 cards hits are 92-95% vs 74-79% on 1, and the CPU computes much less (2-3 ms of a window vs 9-12). On 8 RAM channels 1 card got 8-18% faster and 2 cards did not change, so the gain from the second card there is smaller, about +15-24%. The third and fourth cards add nothing to decode: every stage is one more transfer and misses are already rare. Only prefill on long prompts grows.

A mode where the layers are on 1 card and the other cards are "helpers" for experts was 25-30% worse than layer split (77 vs 105 tok/s on 2 cards, on IQ3_S and the old Strata 0.1.40).

Idle cards in the pipeline can be used:

- by speculation: DFlash2 on 3+ stages runs as a pipeline, neighbor tokens of the window on different cards ([08](08-speculative-decoding.md));
- by MTP with 2 parts of the pipeline: the first half of the cards already computes the next position;
- by expert parallel in prefill ([07a](07a-prefill-data-movement.md)).

### 4-GPU resident stage pipelining bug and fix (Ling-3.2-air, 2026-11-25, `PF-21`)

On 4x RTX 3090 with 100% of Ling-3.2-air's 20,480 experts resident in VRAM, skipping the prefill stage-pipe activation buffer (`pf_pipe_x`) because no host-to-device expert eviction was needed forced `use_stage_pipe = false`. That serialized all 4 GPU stages and made 4 cards slower than 2 cards on 32K prompts (`2,230` vs `2,486 tok/s`). Allocating a dedicated `32 MiB/GPU` `pf_pipe_x` buffer for `ngpu >= 2` regardless of offload restored pipelined `P = 2,048`-token macro-blocks across 4 GPUs: 32K FP16-KV prefill jumped from **`2,230` to `5,439 tok/s`** (`2.44x`, `6.02 s`; `2.14x` faster than 2x 3090's `2,543 tok/s`, [07a](07a-prefill-data-movement.md)).

## Tensor parallel (TP)

| Case | Result |
|---|---|
| GLM, everything in VRAM (2.05 bpw) | layer split 48.3 → TP4 66-68 tok/s. TP wins when there is no offload |
| GLM, prefill in TP | limited by all-reduce through the host (26-29 ms per tensor, ~70% of the pass). Our own card-to-card exchange over P2P in 2 rounds: prefill 961 → 1,447 tok/s |
| GLM, decode in TP with the same P2P exchange | -6% (63.4 vs 67.7): the stock transport takes 8 µs per call, and everyone waits for the slowest rank |
| DeepSeek, TP=2 with P2P | decode +7%, but reading a 344K prompt is 2.2x slower, EP does not work under TP, 6,170 experts in VRAM instead of 7,352. Dropped |
| MiniMax, TP only for attention | decode +3-10%, prefill -4.8% (the P2P gather of weights used the same PCIe as the expert stream). Left behind a flag |
| Hy4 Flash, 4 cards, layer split instead of TP | decode with MTP was 25-35% slower than TP. 2 microbatches in prefill also slowed the pass, and a multithreaded variant diverged from the reference |

Why TP combines badly with offload: a miss on any rank is on the path of every layer, and everyone waits for the slowest one. Stock exllamav3 forbids expert offload in TP completely, we had to write our own RAM tier for TP.

The rule from the first 4 models: **if the model is fully in VRAM, TP. If experts are offloaded, layer split.**

Hy4 Flash gave one counterexample. In upstream Maya v1.1.69, with a CPU lane serving the missing experts, TP under partial placement beat the layer-by-layer fallback (see "TP with partial placement" below). That is 1 model on 1 engine version, so test it on yours.

### PCIe 3.0 TP=4 collective wall vs pipeline split (280B MoE, 2026-11-26, `MG-19`, `PF-22`)

On 4x RTX 3090 over PCIe 3.0 without NVLink (280B MoE at 2.3 bpw), decode and long prefill pull in opposite directions:

| Phase / length | `--tp 4` (tok/s) | `--tp 1` layer pipeline (tok/s) | Winner and why |
|---|---:|---:|---|
| Plain decode | **69.6** | 51.8 | `--tp 4` (`1.35x`): all 4 GPUs read active weights concurrently |
| Speculative decode | **96.7** | 62.9 | `--tp 4` (`1.54x`): concurrent weight reads amortize verify |
| 8K prefill | 1,939 | **3,816** | `--tp 1` (`1.97x`): avoids ~172 TP collectives/chunk (~32.6 GB cross-bus moves) and 4x dense GEMM replication |
| 32K prefill | 1,931 | **4,759** | `--tp 1` (`2.46x`): pipeline keeps every PCIe 3.0 cross-hop linear instead of all-reducing every layer |

Treat TP=4 as the decode/interactive choice and `--tp 1` layer-pipeline as the long-prefill choice when PCIe 3.0 lacks NVLink.

### Engine-native TP is a choice per pack (Hy4.1-Flash, 2026-12-26, `MG-21..22`)

Layer split hands whole layers to a rank. EP assigns experts and exchanges work. Native TP shards dense and MoE products and the vocabulary head inside the runner, with graph-captured P2P collectives. Probe both directions as in `MG-20`. If the link falls back to host staging, start a new series. Do not call a 1-card offload path TP.

[Hy4.1](../cases/hy4.1-flash.md), 300 W per RTX 3090, PCIe 3.0, NVMe Engram, DFly2.1 Q8_0 K=7 plus suffix. Compare Strata `760b98a60` with the native build `da2b0576b`, not with the earlier Hy4 model. Rates are tok/s, EP -> native. The builds changed scheduling too.

| Pack / ranks | 32K prefill | 256K prefill | 129 -> 128 decode | 256K decode |
|---|---|---|---|---|
| XS / 2 | 1,182.08 -> 1,035.09 | 1,071.77 -> 859.72 | 128.81 -> 132.59 | 138.81 -> 120.05 |
| XS / 4 | 1,970.79 -> 1,838.02 | 1,860.02 -> 1,337.27 | 115.01 -> 152.40 | 159.99 -> 91.65 |
| S / 2 | 1,104.69 -> 1,052.02 | 1,003.14 -> 958.19 | 94.94 -> 91.20 | 53.91 -> 49.50 |
| Q3_K / 4 | 1,069.65 -> 2,096.39 | 951.77 -> 1,744.22 | 85.70 -> 124.95 | 117.15 -> 172.54 |

The 40.57 GiB XS trunk already fit on 2 cards. The 85.69 GiB Q3_K trunk had 0 CPU picks on 4 native ranks, 81/100 accepted and a worst 32-token window of 128.11 tok/s. Keep EP for the deep XS workload, test TP first for resident Q3_K. The EP checks matched 97/97 IDs across widths, not across engines. The paired record does not give per-rank peaks or client TTFT. Do not derive either from trunk size or prompt rate.

The offloaded DeepSeek result (`MG-04`), partial Hy4 win (`MG-06`) and resident 280B decode win (`MG-19`) are different controls. Even the 280B winner lost prefill (`PF-22`). Price exposed exchanges per step, then per chunk.

### Separate the residency transition (Mistral-5-Nano, 2026-12-18, `MG-23..24`)

On [Nano](../cases/mistral-5-nano.md) Strata `1654c3e0c`, warm p2048 MTP-3 rose from 73.50 to 140.11 to 177.88 tok/s on 1/2/3 cards. Capping 3 cards at 11 GiB each restored misses and cut that to 126.43. Restore slots before blaming the third link.

In a separate resident TP4 build (`6f2cbef58`), replicating the shared expert cut trunk reductions from 72 to 44. A 2-hop P2P butterfly, reduce-scatter/all-gather, Q6 dense matrices and full-step graphs changed together. At p2048, historical BF16 layer split -> new build gave ~800 -> 5,418.9 prefill and ~62.9 -> 213.69 plain decode. MTP-3 reached 296.66 tok/s. Peak with MTP was 17,439 / 17,324 / 16,799 / 16,799 MiB. Plain vs MTP matched 2,448/2,448 IDs. Different warmups and arithmetic make this an engine comparison, not a TP multiplier.

### Stop adding ranks when the target stops moving (December 2026)

- **Flash-Next (`MG-25`).** Tundra v0.1.0, `UD-IQ4_XS`, RAM offload, 16K fresh code, DFlash2. On 1/2/3/4 cards decode was 122.3 / 158.8 / 164.8 / 165.2 tok/s. Two cards delivered 96% of the 4-card rate (calc). The [prefill curve](../cases/qwen3.8-flash-next.md) still favored 4.
- **Muse (`MG-26`).** Strata packed INT4, DFlash2, 9,216-token retrieval, 1 card A8 -> 4 ranks mixed BF16: TTFT 5.558 -> 3.411 s, decode 267.58 -> 486.41 tok/s. Changing projection inputs avoided reductions and rescued code generation ([09](09-quants.md)). This is a single request, not batch throughput.

## Expert parallel (EP)

| Where | Result | Why |
|---|---|---|
| llama.cpp, DeepSeek V4 fully in VRAM | prefill +20.9%, decode -34% | +345 µs per MoE layer: host sync, the launch ladder of 4 subgraphs, imbalance. The all-reduce itself is 28-36 µs |
| Maya, DeepSeek with offload, prefill only (our patch) | re-read of 1.5K -42%, 4K -9 to -13%, turns -13.6% | while the owner card computes its layers, the 3 other cards pull part of its cold experts from RAM over their own links and compute them |

Details on EP in prefill are in [07a](07a-prefill-data-movement.md).

## The exchange between GPUs in TP (Hy4 Flash)

**Symptom.** On 4 cards about 30% of decode kernel time went to all-reduce. For 1 token the messages are tiny. The tail waited for flags to appear on the neighbors. In batch prefill the message sizes and the options for overlap are different.

| Change | Result on Hy4 | What to transfer |
|---|---|---|
| In decode, send 2 BF16 values and the step number as one 8-byte word. The receiver sees ready data by the step number | Verify of 1 position: 12.64 → 11.22 ms. MTP K=2 on code: 145.3 → 153.0-153.6 tok/s, on Russian: 129.0 → 135.5-136.1. Decomposing the tail of the reduction saved about another 2.5% of T=1 time in a separate test | Time latency at the real message size and check the rounding order on all participants. For another topology compare transports again |
| In prefill, pack data locally and send through peer DMA with the same summation order | On the 2K-8K segment the first variant took 1,958.6 to 2,363.5 tok/s. After overlapping the exchange with compute, the candidate gave 2,801.84 tok/s on the full window, minimum block 2,723.13 on a warmed engine | Time separately: copy gaps, independent work, wait time, and a logit comparison. The last number is for the full candidate |
| Larger blocks and more threads in the push, fewer fences, sending to all neighbors at once | More parallelism did not help. One shared fence improved T=1 but hurt T≥2. Just shrinking the format from F32 to BF16 with the old flags did not remove the wait | Test the real verify widths. One short transfer between 2 cards is a poor model of simultaneous writes between 4 |

The first packed query variant computed RoPE differently. Going back to the rotation function of the reference build restored bit parity at the checked positions. When you pack anything for exchange, compare against the reference before you look at speed.

### Direct posted-write 2-hop P2P and startup probing (2026-11-26, `MG-20`)

On 4x RTX 3090 (PCIe 3.0, 280B MoE at 2.3 bpw, TP=4), direct posted-write 2-hop P2P all-reduce paired with CUDA-graphed decode beat host-mapped bounce collectives across both phases: plain decode `~69.6` vs `68.9 tok/s`, speculative verify **`96.7` vs `66.8 tok/s`**, and TP=4 prefill `2,090` vs `979 tok/s`, while falling back cleanly with bit-exact results when P2P is unavailable.

**Startup probe trap:** never trust bare `cudaDeviceCanAccessPeer` plus `cudaDeviceEnablePeerAccess` alone. Broken IOMMU/ACS PCIe topologies can report peer access as enabled and then hang or corrupt data on real writes. Verify bidirectional P2P at load with **both** `cudaMemcpyPeer` and a 1-thread direct posted-write kernel using `__threadfence_system()`, and switch to the host-mapped fallback if either fails.

## Each expert on 1 card (Hy4 Flash, upstream Maya v1.1.69)

One quantized expert had 6 blocks. On 4 GPUs, equal-size slots needed room for 2 blocks on every card, 8 instead of 6. The memory plan assumed ideal division by 4, so loading could end in OOM.

The fix assigns each expert to 1 card in full and counts the real size of the layout. On IQ2 with the same chunk 1,024 and MTP K=2, VRAM use of the group dropped from 79.3 to 65.5 GB and decode grew from 121.8 to 128.1 tok/s. The original layout with another chunk matched itself in top-1 at 89.5% of positions, the new one matched the original at 88.1% on 513 positions.

On another model, first compute the real padding from the tensor shape, the quant block size and the number of devices. [mw00/project-maya#1062](https://github.com/mw00/project-maya/pull/1062)

## TP with partial placement (Hy4 Flash, upstream Maya v1.1.69)

In the original planner, not having VRAM for *all* experts switched execution to layer-by-layer mode. After the change the cards kept computing in parallel and the CPU lane served the missing experts.

On Q3_K at similar residency (71% and 70%), prefill of 57,587 tokens grew from 695-696 to 1,098-1,101 tok/s, decode of short code from 54.7-55.9 to 67.1-68.9.

Two things came up:

- Hyper-connection buffers had to be allocated in advance: `cudaFree` under a shared lock caused a 60-second stall during warmup.
- There were periods when the CPU lane with drafts slowed down about 2x on both builds. The cause was not found. The published series were taken outside those periods.

These numbers describe the port into v1.1.69. [mw00/project-maya#1068](https://github.com/mw00/project-maya/pull/1068)

## Transfer checklist

1. Is the model fully in VRAM at the quant you want? TP. Compare with layer split on your real load anyway.
2. Offloaded: start with layer split. Count how many cards actually improve decode (on Qwen it was 2).
3. TP with offload worked for us in 2 forms: a VRAM cache with high hits (GLM, our exllamav3 fork) and a CPU lane serving the missing experts (Hy4 Flash). Time the slowest rank.
4. Profile the all-reduce separately for decode (tiny messages, latency) and prefill (large messages, overlap). The best transport differs.
5. Count the real padding of expert slots per card before trusting a memory plan.
6. Compare on the same number of requests, the same depth and the same weight placement. A batched server load needs its own test.
