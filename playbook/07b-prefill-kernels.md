# Prefill: kernels

Covers Inkling 2 Mini, Ling-3.2-air, Qwen4-35B-A3B, Muse-Glimmer and sparse attention on Ampere. The B200 and L4 checks use other hardware.

> **Read when:** GPU time dominates prompt processing or a pack selects a slow fallback. **Skip when:** weights arrive late (see [07a](07a-prefill-data-movement.md)). **Ledger tags:** `#prefill` `#kernel` `#quant` `#in-vram`.

## Prefill with every expert in VRAM (Inkling 2 Mini, 2026-11-21)

- The flash prefill kernel reads an FP8 cache: tiles fetched raw with `cp.async`, turned into FP16 in shared memory by a branch-free E4M3 decode.
- A looped model's message gates over a chunk as cuBLAS SGEMMs (from 32 tokens): +24% prefill, 2,500 tok/s at 4K-65K on one RTX 3090 (llama.cpp: 1,052).
- Prompts up to 96 tokens (a chat turn) read each expert once for up to 8 of its tokens instead of decoding it to FP16 for a GEMM: 12 new tokens 118 → 56 ms.
- Remaining cost at 16K, per 2,048-token chunk (721 ms): FP16 copies of NVFP4 experts 107 ms, expert GEMMs ~150, per-expert gather/SwiGLU/scatter launches 73, flash attention 66, dense GEMMs ~150. GEMMs straight over NVFP4 without the copies are the next step.

## Flash-MLA (Ling-3.2-air, 2026-11-24, `PF-18`)

- **Tiled online-softmax Flash-MLA:** replaced `glmd::mla_prompt_wmma` with tiled online-softmax Flash-MLA (`BQ=256, BK=512`), eliminating the O(T^2) score explosion that capped 32K prefill at 211-248 tok/s.

The [combined tests](07a-prefill-data-movement.md) changed tiling, borrowing and pipeline scheduling together. Do not assign the whole 32K gain to attention.

## Ampere (`sm_86`) prefill on a resident GDN + QSA + 4-stream HC MoE (Qwen4-35B-A3B, 2026-12-06, `PF-23..27`)

Two independent prefill passes ran on `Qwen4-35B-A3B` (40 MoE layers x 256 experts, 30 GDN + 10 QSA sparse attention, 4-stream HC) on 1x RTX 3090 (300 W, CUDA 12.8).

### 1. Non-uniform `GSQ-RCO` packs expose missing signed `IQ2/IQ3` down kernels (Strata, `PF-23`, `PF-25`)

Non-uniform `GSQ-RCO-IQ3_XXS` assigns 5 signed low-bit types across expert down projections (`1 IQ2_XXS, 1 IQ2_XS, 4 IQ2_S, 4 IQ3_XXS, 30 IQ3_S`, plus 1 `IQ1_M` gate/up layer). Missing those down kernels caused all 40 layers to fall back to FP16 dequant + GEMM (`502 ms` dequant + `156 ms` gate/up + `179 ms` down out of `1,111 ms` at 2,047 tokens).

Adding all 5 fused INT8 Tensor Core down kernels (`moe_fused_iq.cu`, commit `6328e2f1e`) fused 39/40 layers (dequant dropped `502 -> 23 ms`, standalone down GEMM `179 -> 3 ms`; kernel cosine `1.000000000000`, rel L2 `~8e-8`, 66/66 greedy match). Raising `--prefill` chunk from `512` to `1024` unlocked the second half of the speedup:

| Stack / chunk (`GSQ-RCO-IQ3_XXS`, 1x 3090) | `pp2048` | `pp8192` | `pp16384` | 261K full |
|---|---:|---:|---:|---:|
| Isolated 256K full stack, chunk 512, fusion off -> on | `956 -> 2,142` | `1,465 -> 2,463` | `2,278 -> 2,488` | |
| Isolated 256K full stack, chunk 1024, fusion off -> on | `1,497 -> 2,992` | `1,857 -> 4,594` | `1,923 -> 4,815` | `3,447` (`4,786 MiB` free) |
| Live service (`--prefill 1024`, warm), before -> after | `1,630 -> 4,069` | `2,248 -> 5,021` | | |

**Negative result (`PF-25`):** `cp.async`-staging the down weights inside the already-fused `IQ3_S` INT8 TC kernel (forced 128-row tile microbenchmark) measured `2.063 / 2.289 ms` vs `2.128 / 2.245 ms` for direct loads at 512 / 1,024 tokens. Direct loads stayed with the 64-row production tile (`78,080 B` peak SMEM on `IQ2_S`, inside `sm_86`'s `101,376 B` opt-in limit).

**Quality-gate caveat:** Although greedy continuations matched 66/66, fixed-continuation edit decode with DFlash 2 dipped `-4.4%` (`729 -> 698 tok/s`, `242/302` vs `244/298` accepted drafts; code `+1.8%`, prose `-0.2%`). Changing prompt kernels can nudge speculative acceptance even with identical output text ([15](15-quality-and-release-gates.md)).

### 2. Clean-room Ampere prefill stack: MoE MMA, FP22 dense GEMM, chunked WY GDN, and TC QSA (Maya `qwen4moe`, PR `#1579`, `PF-24`, `PF-26`, `PF-27`)

On `qwen4moe` (`1x RTX 3090`, `--kv q8`, `--prefill-chunk 2048`), profiling exposed 4 separate prefill bottlenecks that had to be fixed together to remove the 8K throughput cliff (`1,460 -> 3,294 tok/s` on `UD-IQ4_XS`, `1,531 -> 3,121` on `GSQ-RCO-IQ3_XXS`):

| Family (`UD-IQ4_XS`, `Q4_PROF=1`) | `main` (`2d09df1a`) | PR `#1579` | Speedup | Mechanism |
|---|---:|---:|---:|---|
| `gemm_group` (2K / 8K) | `546.4` / `1,879 ms` | `137.3` / `452 ms` | `3.98x` / `4.16x` | Double-buffered `cp.async` + `ldmatrix` + `mma.sync.aligned.m16n8k16`, spill-free Stage-1 `X_f16`, SMEM LUT + `__popc` sign parity, hybrid `BM=64/128` across 13 quants (`KL = 0`, 35/35 parity) (`PF-24`) |
| `gemm` (2K / 8K) | `330.2` / `1,321 ms` | `257.1` / `1,000 ms` | `1.28x` / `1.32x` | 512-thread split-precision FP22 `cp.async` + `ldmatrix` + `mma.sync` with L2 output-block grouping (`KL = 0`) (`PF-27`) |
| `hc_mix + hc_comb` (2K) | `63.3 ms` | `38.9 ms` | `1.63x` | Fused 4-stream HC gate/reduction + streamed narrow HC down activation conversion (`KL = 0`) (`PF-27`) |
| `gdn` (2K / 8K) | `118.7` / `417.5 ms` | `64.1` / `213.6 ms` | `1.85x` / `1.95x` | Chunked `C=64` WY parallel Gated DeltaNet prefill (`PF-26`) |
| `qsa_pool` (2K / 8K) | `20.6` / `71.6 ms` | `0.47` / `1.62 ms` | `44x` / `44x` | Parallel QSA pool/tail reduction (`PF-26`) |
| `qsa_select` (2K / 8K) | `26.1` / `142.9 ms` | `0.21` / `6.07 ms` | `127x` / `23.5x` | `mma.sync` indexer scoring + SMEM radix top-k (`PF-26`) |
| `attn` (2K / 8K) | `25.0` / `749.5 ms` | `21.5` / `192.3 ms` | `1.16x` / `3.90x` | Single-sync `mma.sync` dense and union-of-pools sparse QSA attention (`PF-26`) |
| **Total device time (2K)** | **`1,189.3 ms`** | **`579.1 ms`** | **`2.05x`** | `pp2048` `1,705 -> 3,472 tok/s` (`2.04x`), `pp8192` `1,460 -> 3,294 tok/s` (`2.26x`), `--parts-check` `0` diff |

## Which tensors took the fast path? (December 2026)

### Qwen4, mixed-format dispatch, 2026-12-22 (`PF-30..31`)

On 1 RTX 3090, `llm.asm`, GSQ-RCO `IQ3_S`, FP16 KV, MTP off, cold 512-row chunks, I timed 2 successive builds. The first put `Q5_K/Q8_0/Q6_K/Q4_K/IQ4_XS` on tiled integer MMA and widened `IQ3_S` dispatch. The next combined 64x64 routed tiles, 4-warp GQA-8 and WY DeltaNet. A short dense branch mattered at 16 rows.

| Prompt | First change, tok/s | Second change, tok/s | llama.cpp `5ff1de09` in second test |
|---|---|---|---|
| 4K | 154.15 -> 1,758.35 | 1,753.54 -> 3,448.64 | 3,593.10 |
| 8K | 152.88 -> 1,638.95 | 1,636.84 -> 3,385.23 | 3,555.67 |
| 12K | 151.99 -> 1,571.94 | 1,567.94 -> 3,347.20 | 3,552.77 |

The second test used the third ordered value of 4 inputs per length, not the median. The long check matched 780/780 IDs. Faster short decode did not close the prompt gap.

A separate L4 result (ext), `llm.asm` `64dfe63e`, MTP off: integer division before multiplication scheduled 1 CTA for 128 tiles on an 8,192 x 256 `Q6_K` projection. Correcting the grid took p128 from 691.3 to 1,068.8 tok/s (`PF-34`). Check group counts at small K before tuning assembly.

### Inkling and Muse, unpack versus repack, 2026-12-19 to 2026-12-28

- **Inkling 2 Mini (`PF-29`).** In the `IQ2_S` pack, layers 12, 20 and 21 used `IQ1_M`. Converting them to SF4 at load cost 938 MiB. Native DP4A and FP16 tensor-core prefill in Tundra `3a0fa1488` avoided that cost. The full 1-card path reached 2,728.9 vs 2,333.1 tok/s at 2,048. Check [verify parity](08b-verify-and-rollback.md) separately.
- **Muse-Glimmer (`PF-32`).** Strata `bf172658f`, 1 RTX 3090, `IQ3_XXS`, 16 rows (micro): computing signs instead of loading them took 101 -> 79 µs. Fusing SiLU inside GEMM slowed it down. Keep activation packing outside until occupancy and full rounds improve.
- **Muse-Glimmer (`PF-35`).** With `INT4-Q4_K`, FP16 KV, no draft, 4,096 + 128 on 1 card at 350 W, llama.cpp -> Loopy 0.2.0 took TTFT from 2,668.2 to 2,355.9 ms. Plain decode was 45.59 vs 45.18 tok/s. The forced INT8 activation path matched only 4/6 greedy sequences. I stopped before speculative timing.

### Isolated checks, 2026-12-28

On RTX 3090 the Tundra sparse attention test with 32,768 KV rows and 256 queries took 1,081.6 / 3,595.5 / 4,744.6 µs for BF16 / Q8 / Q4 (micro, `PF-36`). For 1 sparse query it took 32.70 / 41.15 / 50.30 µs. Smaller storage did not buy a faster kernel. Time selection and unpack separately.

On B200 only, Qwen3.8-27B NariQ 3.0, `nari-llama.cpp` `c61b2829`, 8,192 tokens in chunks of 512: the branch switch took 3,335.5 -> 3,843.7 tok/s (micro, `PF-33`). Stock gave 3,234.7. Only 17,885 of 24,157 launches used INT8. This says nothing about Ampere decode.

## Transfer checklist

1. Count chosen kernel types and fallback calls by layer, matrix and row count.
2. Match cold token IDs and chunk boundaries. Include a partial last tile and a short continuation at a nonzero offset.
3. Separate the operation trace, uncached prompt and live TTFT. Report scratch, resident slots and decode after the change.
4. Compare fixed-history logits and free output before keeping a faster activation path.
