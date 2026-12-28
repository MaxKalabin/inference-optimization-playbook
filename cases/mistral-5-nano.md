# Case: Mistral-5-Nano-95B-A7B

Checkpoint `mistralai/NemoChonk-Nano-95B-A7B-Preview`, also called NemoChonk. Strata on 2026-12-18 and Tundra on 2026-12-27 to 2026-12-28. [Rig](README.md): 1-4 RTX 3090 over PCIe 3.0 P2P, EPYC 7642, 8-channel DDR4. The 300 W Tundra runs are separate from the earlier placement series.

Tags: `#offload #cpu-lane #multi-gpu #tp #in-vram #kv #drafter #quant`

## Shape

95.2B total, 6.7B active. 40 fused blocks: 32 Gated Delta Product (GDP) and 8 DSA, 28 MoE layers of 512 experts with 10 picks, 4 dense feed-forward layers. Native MXFP4 experts, wide residual, MTP and a 30-layer Pixtral encoder. The 14,336 trunk experts exclude the draft bank.

## Results by number of cards

Strata `1654c3e0c`, warm 2,048-token prompt, base / MTP-3 in tok/s. The 4-card row is a separate resident TP4 test at `6f2cbef58`, Q6 dense, BF16 prefill wire, 128 outputs. Do not fit a scaling ratio through both series.

| Cards / trunk resident | Prefill | Decode | Where |
|---|---|---|---|
| 1 / 5,124 | 391.28 / 361.86 | 67.73 / 73.50 | [05](../playbook/05-multi-gpu.md) |
| 2 / 11,200 | 1,538.09 / 1,425.03 | 104.40 / 140.11 | `MG-24` |
| 3 / 14,336 | 3,200.52 / 3,128.55 | 129.10 / 177.88 | `MG-24` |
| 3 capped at 11 GiB each / 9,800 | 1,046.76 / 959.75 | 96.34 / 126.43 | `MG-24` |
| 4 / 14,336 | 5,418.9 / 5,408.5 | 213.69 / 296.66 | `MG-23` |

## What worked

At 512 / 8,192 input TP4 gave 228.90 / 203.07 plain and 345.05 / 318.41 MTP-3. Base and verify matched 2,448/2,448 IDs and 104,857,600 FP32 logits. A midpoint needle passed at 16,384. Shared-expert replication removed 28 reductions (calc), but other arithmetic, graph capture and exchange changed too.

The later single-card [Tundra](https://github.com/alesha-pro/Tundra/tree/707f71c93) split used an AVX2 host lane. The [CPU comparison](../playbook/06-cpu-and-ram.md) separates 8 and 92 threads, cold promotion and longer generation. At 262,144 configured, [Q4 KV](../playbook/16-long-context-and-kv-quantization.md) bought 22 more slots per layer on the Ampere path (`PL-28`).

## What did not, or was rolled back

Q4_H64 on GDP exceeded the [KL gate](../playbook/09-quants.md) at both depths. Q4 KV was also lossy, a separate decision. Early CPU launch alone did not improve the BF16 split. The profiler synchronized the path it measured (`AG-27`).

## Lessons that transfer

1. Count trunk and draft residency separately. Cap the extra card to isolate the effect of removing misses.
2. Retest at the actual thread count and output length. Compare the no-draft, draft-loaded and active paths.
3. Keep recurrent projections wide until fixed-history checks pass at depth. Include the first [image](../playbook/12-loading-and-big-tables.md).
