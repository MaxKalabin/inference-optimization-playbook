# Case: Muse-Glimmer-1.5-30B

2026-12-19 to 2026-12-28. Strata packed INT4, Strata GSQ-RCO and Tundra v0.2.0, [1-4 RTX 3090](README.md), EPYC 7642 with 8-channel RAM. The release comparison used 300 W. B200 quality and sizing tests are separate.

Tags: `#dense-ok #1gpu #multi-gpu #tp #kernel #drafter #kv #quant #long-context`

## Shape

52 layers, 39 sliding rings of 2,048 and 13 global layers with 2 KV heads of width 128. Vocabulary 202,048. DFlash2 `Q4_K` uses a 16-position block. Count the projector, input lookup and head separately from the trunk. This is not a routed-expert placement problem.

## Results by number of cards

Greedy, DFlash2, 1 request. Decode columns are a C++ queue (383 input), numerical recurrence (362) and 6-fact extraction (9,216). Prefill is for extraction, in tok/s. The packed INT4 and later `IQ3_XXS` series changed both weights and kernels.

| Cards / Strata build | Prefill | Decode to EOS, tok/s | Where |
|---|---|---|---|
| 1 / INT4 A8 | 1,662 | 236.63 / 300.04 / 267.58 | [05](../playbook/05-multi-gpu.md) |
| 2 / INT4 mixed BF16 | 2,076 | 343.66 / 406.63 / 363.02 | `MG-26` |
| 4 / INT4 mixed BF16 | 2,751 | 393.23 / 541.30 / 486.41 | `MG-26` |
| 1 / `bf172658f` IQ3_XXS | 2,034 | 272.5 / 320.0 / 301.6 | [08a](../playbook/08a-round-cost-and-policy.md) |
| 2 / same | 2,625 | 315.8 / 387.4 / 375.5 | `SD-24` |
| 4 / same | - | 467.9 / 441.8 / 470.0 | `SD-33` |

## What worked

On 1 card the later IQ3 plain control gave 64.6 / 64.3 / 63.6 tok/s. The early `98d284b10` runner gave only 34.62 / 34.56 / 34.56 plain and 140.79 / 180.79 / 165.06 drafted. Keep the build with the number. The [sign kernel](../playbook/07b-prefill-kernels.md) was a microtest, not the cause of the entire difference.

At 260,656 input on 1 card, `IQ3_XXS` with asymmetric KV ran serial at 54.9 tok/s in 11,760 MiB. With INT8 KV and draft it reached 210.9 in 14,102 MiB. Both found 6/6 facts. At the smaller budget `IQ2_XS` with draft fit at 128K (11,676 MiB, 206.7 tok/s), not at 256K. These are budget targets, not physical 12 or 16 GB boards.

### Release comparison, 2026-12-28

Strata v0.2.43 vs [Tundra v0.2.0](https://github.com/alesha-pro/Tundra/tree/707f71c93), `IQ3_XXS` with DFlash2, 1 RTX 3090, ABBA, 2 runs per arm. This panel uses fixed output lengths, not the EOS workloads above. Values are prefill / decode in tok/s.

| Filled -> output | Strata | Tundra | Tundra tokens/round |
|---|---|---|---|
| 8,192 -> 256 | 1,597.81 / 86.13 | 1,909.38 / 104.71 | 2.58 |
| 32,768 -> 256 | 1,504.72 / 66.37 | 1,824.86 / 101.61 | 2.58 |
| 131,072 -> 128 | 1,248.00 / 65.92 | 1,612.24 / 88.75 | 2.54 |
| 256,000 -> 128 | 1,040.18 / 47.12 | 1,397.60 / 66.54 | 2.15 |

## What did not, or was rolled back

The release comparison (`AG-30`) changed the whole runner. Do not attribute it to Q4 KV. A maximum-capacity split slowed short turns until the [ordered fold](../playbook/16-long-context-and-kv-quantization.md) restored width parity. INT8 output and down inputs broke code (`QP-39`). The [ternary fit](../playbook/09-quants.md) missed 8 GiB on B200 even at 166 tokens. [Reasoning control](../playbook/10-pruning-and-merging.md) shortened answers but lost math accuracy on low-bit weights.

## Lessons that transfer

1. Separate the weight type map, input precision, K and V, and runner build.
2. Time full answers and fixed lengths separately. Test real code and image grounding after every precision change.
3. Fill the window before declaring a draft fits. Validate reasoning, not only retrieval.
