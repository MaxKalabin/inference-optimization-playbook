# Case: Tencent Hy4.1-Flash

December 2026, Strata `760b98a60`, native prototype `da2b0576b` on 2026-12-26, then separate Tundra KV tests on 2026-12-28. [Rig](README.md): 1, 2 or 4 RTX 3090, 300 W each, PCIe 3.0 P2P, EPYC 7642, 8-channel DDR4. This is not the earlier [Hy4 Flash](hy4-flash.md).

Tags: `#offload #multi-gpu #ep #tp #big-table #drafter #kv #long-context`

## Shape

42 layers: 30 sliding rings of 512 and 12 full-context DSA/MLA layers. The 59 GiB Engram serves layers 1, 11, 21 and 31. Trunks: Maya-XS-8GB `IQ2_XXS` 40.57 GiB, Maya-S `IQ2_S` 49.3 GiB, AngelSlim `Q3_K` 85.69 GiB. XS fits on 2 cards excluding Engram. The draft is DFly2.1 `Q8_0`, K=7 with suffix lookup.

## Results by number of cards

Strata EP series, means in tok/s. 1 card is the offload baseline. Short decode is 129 -> 128, deep is the 256K panel with 97 outputs. Each of 9 setups retrieved 4/4 ordered keys and matched 97/97 IDs across widths. For the pack comparison I required stable host bandwidth before and after each panel.

| Cards / pack | Prefill 32K / 256K | Decode short / deep | Where |
|---|---|---|---|
| 1 / XS | 1,209.29 / 875.95 | 28.72 / 34.76 | [05](../playbook/05-multi-gpu.md) |
| 2 / XS | 1,182.08 / 1,071.77 | 128.81 / 138.81 | `MG-21` |
| 4 / XS | 1,970.79 / 1,860.02 | 115.01 / 159.99 | `MG-21` |
| 1 / S | 1,137.17 / 1,126.24 | 27.03 / 22.92 | [05](../playbook/05-multi-gpu.md) |
| 2 / S | 1,104.69 / 1,003.14 | 94.94 / 53.91 | `MG-22` |
| 4 / S | 1,928.12 / 1,818.53 | 147.21 / 124.60 | `MG-22` |
| 1 / Q3_K | 369.82 / 847.85 | 18.67 / 25.26 | [05](../playbook/05-multi-gpu.md) |
| 2 / Q3_K | 905.61 / 816.67 | 34.22 / 32.79 | `MG-22` |
| 4 / Q3_K | 1,069.65 / 951.77 | 85.70 / 117.15 | `MG-22` |

## What worked

Native TP4 on Q3_K reached 1,744.22 prefill and 172.54 decode at 256K, vs EP 951.77 and 117.15. The separate `e0a4b2e64` S build reached 2,151 prefill at 32K, 188.4 short code, 63.2 Russian prose and 147.0 deep decode. These are not interchangeable workloads. Direct Engram reads [saved host RAM](../playbook/12-loading-and-big-tables.md).

## What did not, or was rolled back

On XS, 4-rank native TP raised short decode to 152.40 but cut deep decode to 91.65. On 2 cards the deep result was 120.05 vs EP 138.81. In the separate Tundra 1-card S check, Q4 latent KV saved host memory but KL was 0.3706 against FP16 (`QP-22`). [Capacity and quality](../playbook/16-long-context-and-kv-quantization.md) require separate gates.

## Lessons that transfer

1. Compare EP and native TP at the first width where the trunk fits. Record CPU picks and worst windows.
2. Test per-pack quality against the reference, then parity across ranks and across draft modes.
3. Retest the same prompt lengths with the same table placement. See [Tundra v0.2.0](https://github.com/alesha-pro/Tundra/tree/707f71c93) for the later runner.
