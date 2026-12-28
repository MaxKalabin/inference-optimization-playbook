# Speculation: verify and rollback

Covers Ling-3.2-air, Qwen4, Inkling 2 Mini, Muse-Glimmer, Qwen3-4B and Qwen3-8B. The B200 hybrid-state check is separate.

> **Read when:** verify width, rejected tails or restored sessions change output. **Skip when:** correctness is established and only policy remains (see [08a](08a-round-cost-and-policy.md)). **Ledger tags:** `#drafter` `#kv` `#kernel` `#quality-risk`.

## MTP on hybrid KDA + MLA with exact state rollback (Ling-3.2-air, 2026-11-24)

**Load and control.** `Ling-3.2-air-R3-test.gguf` (58 GiB), `maya-ling` (`ling32-air`), `blk.42` native MTP (512 experts), INT8 KV, `temp=0`, 256 generated tokens.

**Mechanism:**
- **Exact KDA state and conv rollback (`kda_prep_window`, `kda_rec_window_q8`, `kda_conv_rollback`, `kda_commit_window`):** snapshots `conv_state` before a `W`-token verify (`W <= 4`), writes the speculative recurrent state into `state_tmp` leaving committed `state` untouched, and on `a < W` accepted tokens replays `0..a-1` in-register from untouched `state`. That keeps the recurrent state identical to single-token decode.
- **CUDA-graphed `W=1..4` verify + on-device confidence gate:** captures separate CUDA graphs per window width on `kGpu` (2 GPUs) and uses single-transfer `RoutePackWin` on `kCpu` (1 GPU). Drafts stop on device (`top1_prob_f32` + `argmax_rows_f32`) below `--draft-floor 0.50`, avoiding 157K-vocab D2H copies. Live `--serve` uses lossless rejection sampling (`max(0, p_target - p_draft)`).
- **Adaptive `spec=auto` policy:** `base_k=1, max_k=2` on 2 GPUs (`kGpu`, 97-99% hits) so verify stays fast without doubling cold misses; `base_k=2, max_k=2` with low backoff threshold `be=0.25` on 1 GPU (`kCpu`, 83-88% hits), where verifying `W=3` amortizes CPU-lane RAM reads across threads at nearly flat wall time.

| Setup, workload | `k=0` (tok/s) | `k=2` (tok/s) | `spec=auto` (tok/s) | Acceptance (`auto`) | Gain (`auto` vs `k=0`) |
|---|---:|---:|---:|---:|---|
| 2x 3090 (`kGpu`), EN (cold) | 104.39 | 114.2 | 117.51 | 71.8% (1.97 tok/step) | +12.6% |
| 2x 3090 (`kGpu`), RU (cold) | 109.23 | 124.8 | 128.95 | 75.4% (1.98 tok/step) | +18.1% |
| 2x 3090 (`kGpu`), Code (cold) | 102.68 | 112.1 | 116.75 | 68.2% (1.87 tok/step) | +13.7% |
| 2x 3090 (`kGpu`), Edit (cold) | 107.34 | 125.87 | 122.93 | 73.0% (2.01 tok/step) | +14.5% (+17.3% at `k=2`) |
| 2x 3090 (`kGpu`), 2K prompt (warm) | 120.31 | 141.1 | 143.79 | 78.0% (2.06 tok/step) | +19.5% (+48.7% vs v0 real, +40.7% vs v0 synth) |
| 1x 3090 (`kCpu`), EN (cold) | 82.55 | 111.38 | 109.35 | 70.1% | +32.5% (+34.9% at `k=2`) |
| 1x 3090 (`kCpu`), Code (cold) | 83.96 | 115.15 | 114.28 | 73.3% | +36.1% (+37.1% at `k=2`) |
| 1x 3090 (`kCpu`), Edit (cold) | 76.01 | 107.38 | 106.06 | 75.8% | +39.5% (+41.3% at `k=2`) |
| 1x 3090 (`kCpu`), 2K prompt (warm) | 79.24 | 104.48 | 106.69 | 65.9% | +34.6% |

**Quality and rejected parameter.** Across EN, RU, Code and Edit (`256` tokens each), `--mtp --spec-k 0` matched `--spec-k 1`, `2`, `3`, and `auto` on 256/256 (100.0%) greedy token IDs (with fixed `--expert-vram-gib` or `--mtp` loaded so `blk.42` does not shift expert placement). Two bugs had broken parity and speed before the fix: a conditional `__syncthreads()` inside `if (half == 0)` in `kda_rec_window_q8_kernel` (`first_diff=3..22`), and an off-by-1 RoPE position in `mtp_draft` (fixing it lifted acceptance +5-7%). Rejected: high backoff threshold `be=0.50` on 1 GPU (`k=2`) prematurely paused drafting and dropped `1x_code` from 114.3 to 96.1 tok/s.

In the final PR `#1224` (`0b14d202`) FP16-KV serving profile, `--drafting auto` pairs adaptive `blk.42` MTP with suffix lookup on repeating spans while staying off when `--spec-k 0` is requested (`105.4` and `124.4 tok/s` plain decode on 2x and 4x RTX 3090). All 8/12/16 GB VRAM emulations kept trunk start-plans invariant whether MTP was enabled or disabled.

## Exact speculative verify parity and single-card DFlash 2 (Qwen4-35B-A3B, 2026-12-06, `SD-19..20`)

### 1. Fixing silent speculative divergence under CUDA Graphs (Maya `qwen4moe`, PR `#1579`, `SD-19`)

On stock `qwen4moe` `main` (`2d09df1a`), `--drafting mtp` and `--drafting on` (`mtp+lookup`) diverged from `--drafting off` at tokens 28-152, turning speculation into a hidden numeric change while barely beating plain decode (`UD` `p2048`: `68.6` off vs `70.1` mtp vs `63.7 tok/s` on).

Enforcing fixed per-column reduction order and paired-column weight sharing (`T=1..8`, where `T=2` reads one compressed weight tile for two columns at `1.024-1.130x` the cost of `T=1`) together with resident decode fusion (`PL-25`) fixed both correctness and speed:

- All 12 `--serve` cases (`UD-IQ4_XS` and `GSQ-RCO-IQ3_XXS`, 24 and 2048 prompts, 200 greedy tokens each) produced SHA-256 bit-identical 248,320-logit matrices across `off`, `mtp`, and `on`, passing 48 verify-window checks with 0 CUDA Graph capture errors.
- `UD-IQ4_XS` `p2048` rose from `68.6 / 70.1 / 63.7` to **`108.0` (`off`) / `154.3` (`mtp`) / `176.0 tok/s` (`on`)**.
- `GSQ-RCO-IQ3_XXS` `p2048` rose from `89.8 / 92.1 / 96.5` to **`114.9` (`off`) / `175.0` (`mtp`) / `220.1 tok/s` (`on`)**.

### 2. Single-card DFlash 2 + continuous batching enabled by non-uniform quantization (Strata, `SD-20`)

Shrinking `Qwen4-35B-A3B` from `23.0 GB` (`UD-Q4_K_XL`) to `14.03 GB` (`GSQ-RCO-IQ3_XXS`, better 5-segment PPL `8.369` vs `8.538`) freed ~9 GB on a single 24 GB RTX 3090. That headroom fit all 10,240 experts, full 256K INT8 KV, a `213 MiB` DFlash 2 drafter, and 16-24 continuous batching slots simultaneously while CPU vision (`strata-vision`, `0.59 s`) used `0 MiB` VRAM:

- **Single-stream (1x RTX 3090, DFlash 2):** `265 tok/s` prose, `298` code, `409` JSON, `981` JSON edit, `1,004 tok/s` agentic code edit (`264-952` at 256K).
- **Continuous batching (same binary, no speculation across slots):** `506 tok/s` at 16 slots (INT8 KV) and `550 tok/s` at 24 slots on 1 card, scaling to `1,026 tok/s` on 2x RTX 3090 (`1,072` on `UD-IQ4_XS`).

The batch rates above are aggregate, not a speculation speedup. Keep concurrency fixed for that test.

## Equal rows, equal state (December 2026)

- **Inkling 2 Mini (`SD-23`).** `IQ3_XXS` / `IQ2_S` on 1 RTX 3090. Tundra's early IQ verify took different MoE and sink reductions at widths 1 and 2-8. KL was 0.1871 / 0.2253. Matching the width-1 math, including the BF16 sink at width 8, took it to 0.000215 / 0.000434. Plain and DSpark then matched on 640/640 IDs. The [case](../cases/inkling-2-mini.md) gives the full path, including lookup.
- **Muse (`SD-24`).** Strata `bf172658f`, `IQ3_XXS`, 1 and 2 cards. A masked tile at 2,048 contributed about `5e-26`. Making rows invariant across widths 1-16 restored 5,886/5,886 and 6,094/6,094 bitwise logit checks, and 20/20 cold vs warm seeds instead of 1/20. Retest across every split boundary in [16](16-long-context-and-kv-quantization.md).
- **Qwen3-4B (`SD-28`).** BF16 SDPA, DLite K=7 on 1 RTX 3090 at 350 W (1 run). Serial logits 36.50 and 36.25 tied at 36.25 in block verify. At position 75 the first answer changed, 94/96 IDs matched. I stopped before speed testing. Retry with stable accumulation.
- **Qwen4 (`SD-32`).** On B200 only, Transformers 5.27.1 BF16, the VECD-MoE diagnostic found 13/80 positions with KL at least 0.001 between widths 7 and 1. Cropped GDN convolution differed by up to 3.78125. Varying only the rejected tail affected the compressed indexer, not GDN in that check. Preserve convolution, recurrence, PLE history and index tail independently. This does not diagnose Tundra.

## Can the checker recover the state? (Qwen3-8B, 2026-12-08, `SD-27`)

The spec-sass test speculated on a kernel, not on text. On 2 RTX 3090 cards, batch 8, 64 steps, the conservative, optimized `-O3` and candidate paths gave 210.35, 236.27 and 237.65 aggregate tok/s. The last gap was only 0.58%. The 4,096-square operation took 66.36-67.26 vs 68.4-70.3 µs for `-O3` (micro).

A 4-SM checker beside 78 primary SMs cost 0.317%. It caught an injected fault at step 63. Committing and restoring 43.65 MB took 3.32 and 3.35 ms median. After replay both token and KV hashes matched. Test recovery separately from the throughput claim.

## Transfer checklist

1. Freeze placement, including draft reservations. Compare width 1 with every supported width on identical histories.
2. Hold the accepted prefix fixed, vary only the discarded suffix and cross a page or ring boundary. Compare state before the next token.
3. Check forced logits, free generation and the next restored turn separately. For policy and cost return to [08a](08a-round-cost-and-policy.md).
