# Case: MiniCPM5-15B-A2.5B

2026-12-21, llama.cpp server, [1 RTX 3090](README.md). The server revision and per-run power limit were not recorded. The independent comparison here is DSpark off vs on, not a claim about all 15B models.

Tags: `#1gpu #agent #drafter #decode #reread`

## Shape

15B total, 2.5B active, `Q4_K_M`. I compared plain and DSpark requests on short inputs and about 6K tokens, cold and cached. The task comparison used plain MiniCPM5 and Qwen4 `UD-IQ4_XS` with reasoning on.

## Results by number of cards

Rates in tok/s. Short and long decode pairs are cold / cached.

| Cards / mode | Prefill near 6K | Decode short | Decode near 6K | Startup / peak | Where |
|---|---|---|---|---|---|
| 1 plain | 6,504.66 | 227.49 / 229.03 | 215.77 / 215.80 | 3.21 s / 9,939 MiB | [08a](../playbook/08a-round-cost-and-policy.md) |
| 1 DSpark | 6,229.19 | 270.37 / 288.62 | 197.81 / 234.14 | 4.05 s / 11,383 MiB | `SD-31` |

## What worked

DSpark sped up short requests and the repeated 6K turn. The plain model solved all 5 coding tasks with no parse errors. Its small footprint and fast first read are useful if those are the constraints.

## What did not, or was rolled back

Fresh 6K decode fell with DSpark. I did not run the 5 tasks with the draft. In the [session comparison](../playbook/11-sessions-and-prompt-cache.md) (`AG-22`, 1 run), both plain models solved 5/5. MiniCPM5 used 24,833 completion tokens, 32 turns and 116.08 s. Qwen4 used 4,527 tokens, 22 turns and 41.76 s despite a much slower decoder. The task panel is small.

## Lessons that transfer

1. Time an uncached and a restored turn at the same depth before choosing a drafter.
2. Record solve rate, turns, completion tokens and wall time. Do not multiply a short decoder rate by another model's token count.
