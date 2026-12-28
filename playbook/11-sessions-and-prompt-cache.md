# Sessions, KV and the prompt cache in agent work

Covers DeepSeek V4.1 Flash, MiniMax-M3.1-Flash, Qwen3.8-Flash-Next, Qwen3.5-122B, Hy4 Flash, Ling-3.2-air, Tundra prefix reuse, Qwen3, Qwen4 and MiniCPM5.

> **Read when:** the load is a coding agent or a multi-turn chat. **Skip when:** the load is single-shot batch jobs. **Ledger tags:** `#agent` `#kv`.

## What an agent turn is made of

A live DeepSeek session (295 turns, context up to 279K):

- generation 2,903 s, reading 884 s: **77% / 23%** (81% / 19% on turns above 100K);
- new prompt tokens per turn: median 243, not 4-8K as we thought before;
- 263 of 294 turns continue exactly from `prompt + answer`;
- 4 reads from scratch took 24% of all reading. 2 of them were probably caused by the client changing the start of the prompt.

MiniMax on a replay of real sessions looked the opposite: 87% of time in reading. The cause was slow attention ([07](07-prefill.md)). After the fix the full session got 3.75x faster.

So in agent work the time of a turn is generation and re-read, not cold prefill. The prompt cache and session persistence pay more than speeding up prefill at 128K.

## What pays

| What | Effect |
|---|---|
| Prompt cache in the engine (standard) | appending 2K to 200K: 3.5-3.9 s vs 121 s from scratch (exllamav3) |
| A change at the start of the prompt (system prefix) | 0% in cache, 157 s again. The main enemy of the cache in agents |
| Session files (Strata, a patch for saving slots under layer split) | 120K: restore 7.2 s instead of 34.7 s of cold prefill, the answer is byte for byte. At 55K save 0.5 s, restore 0.7 s |
| Conversation slots in RAM (DeepSeek) | a 32K conversation comes back in 3.7 s instead of ~20 |
| Incremental prompt prep (DeepSeek, server) | the first SSE event cost 1.2-2 s: a special-token regex walked the full prompt every turn. After the fix ~138 ms, turns -14.7% together with RAM copies of borrowed experts |
| Warming the prefix while the person types (Qwen3.5-122B) | TTFT at 8K 4.63 → 0.16 s |

A session file is tied to the engine version, the config and the number of cards: one saved on 2 cards will not restore on 1 or 3.

A trap of hybrid models (DeltaNet/GDN): under sampling the model sometimes emits a non-canonical token split (~1 in 1,000), re-tokenizing the history diverges, and a hybrid cache can only roll back to a checkpoint. The next turn then re-read 30-54K tokens. The fix: compare the common prefix by text, not by tokens.

## Dialog state with several agents (Hy4 Flash)

**The problem.** A repeat A → A is easy to mistake for multi-agent support. With A → B → A, the state of A may already be evicted. On Hy4 a snapshot has to keep in agreement the KV, the sliding window, the MTP state and the position of the last accepted token. With vision, the identity of the input on the image segment also changes.

| Test | Result | What to check |
|---|---|---|
| 2 dialog snapshots in pinned RAM | Returning to A after an independent B restored 26,624 of 27,839 tokens. External TTFT fell from 9.617 to 0.477 s. Creating a large snapshot the first time cost about 0.24 s | The cost of creation, hits and restore, and a continuation with a changed suffix |
| Allocate snapshot memory before the server is ready | Lazy allocation dropped 1 cold block to 2,314.12 tok/s. With a reserve of 6.394 GiB of pinned RAM made in advance, preparation took 1.35 s and all 128 blocks of the new test passed above 2,500 | Count service start, the first large request and the time steps at snapshot boundaries |
| Tie the snapshot grid to the real prefill block | After changing 2,048 to 4,096 the server on 2 GPUs silently stopped saving the needed snapshots. After the fix a return to 44.6K went from 35.8 to 4.1 s, with 40,960 restored | Check the counter of restored tokens at every working block size |
| A short request during a long prefill | A test with priority for the short request cut its TTFT from 8.50 to 1.51 s. For a warmed history of 37,288 tokens: from 21.74 to 1.70 s. The scheduler was tested with the short answer capped at 256 tokens | Also time the delay of the long request, the queue, cancellation, SSE correctness and state preservation. This is a separate scheduling effect |

**Acceptance in the application.** 2 sessions got different tasks with different control strings. Checked: a real tool call, the ID and the return of the result, the final answer after someone else's request, a separate reasoning channel, a repeat with the same seed, and a change of image. The 2 sessions overlapped for 25.385 s, with 1 request waiting in the queue. On 1 card in another series, a return to a history of 94,536 tokens restored 90,112 and took 6.37 s vs 70.43 s for the original request. Both numbers are full request time.

## Host-RAM KDA prefix cache (Ling-3.2-air, 2026-11-24)

On a hybrid linear-attention model (35 KDA layers x 32 heads x 128 x 128 F32 state + conv tails), one full KDA state snapshot is only ~75-76 MiB (`KdaSnapshot`: `conv_state`, `ssm_state`). `maya-ling` keeps a 4-slot host-RAM KDA prefix cache (~300 MiB total) keyed by token prefix.

In a live HTTP end-to-end test on 2x RTX 3090 (32K context, MTP `auto`), Turn 1 (1,490 prompt tokens) took 1.01 s TTFT. Turn 2 (1,517 prompt tokens) restored the matched KDA prefix from RAM in ~6 ms without re-running KDA recurrence, cutting TTFT to 0.21 s (4.8x speedup) with exact recall (`ALPHA-9981`).

For cross-restart persistence, `maya-ling` (`0b14d202`, 2026-11-25) adds bounded, opt-in `.lingrp` restore points keyed by model identity and topology so stale snapshots from another quant or GPU count cannot silently load into a mismatched session.

## What a default cache hit buys (Tundra v0.2.0, 2026-12-28, `AG-16`)

The default is prefix caching on and a 262,144-token target for 7 families. I have live repeat checks for 6 on 1 RTX 3090, not 7 deep-window passes. The [live KV budget](16-long-context-and-kv-quantization.md) is separate from the state retained for another turn.

| Runner | First -> repeat TTFT, ms | Reused |
|---|---|---|
| Qwen4 | 140.9 -> 13.8 | 97.8% |
| Flash-Next | 3,044.4 -> 88.6 | 167/171 |
| Hy4.1 | 3,690 -> 670.5 | 96.6% |
| Muse | 5.8-11.0x shorter | 95.3-99.2% |
| Inkling | 355.5 -> 21.9 | 97.8% |
| Nano | 1,695 -> 91.4 | 98.2% |

`--no-prompt-cache` and the request opt-out `cache_prompt=0` gave 0 public reuse in the checks. Record the budget in bytes and slots. Fill it with B, return to A, then change a suffix before and after the saved boundary. Check eviction, fresh counts and first-token logits against an uncached replay. A fast A -> A hit alone proves none of that.

### Hold a private continuation, not a public prefix (`AG-17`)

Qwen4 `IQ3_XXS`, INT8 KV, 1 card. A reasoning-budget wrap-up used to prefill again in 49,966.9 ms. Tundra `e7695b1cb` kept a single-owner copy-on-write continuation. It reused 247,495 of 247,514 tokens, leaving 19 fresh (calc). The pass took 42.4 ms with no public slots, 41.7 with 6 and 40.6 with 6 and public caching off for the request. Greedy checks matched 64/64 and 32/32. A foreign request or a replay got 0 reuse.

Separate release comparison, 2 runs per arm: 247,432 input + 64 output, then 247,510 input + 32 output. Strata v0.2.43 restored 0 by default and spent 51,218.4 ms on the second prompt. Tundra v0.2.0 restored 247,495, leaving 15 fresh (calc), and spent 31.2 ms. These are server prompt times, not client TTFT. Do not merge the 2 follow-up lengths.

### Equal size is not a cache key (`AG-28`)

Inkling FP16 and BF16 snapshots were both 4,620,392 bytes. Tundra's `CPK2` checks dtype and layout hash. Include model revision, tokenizer/template, topology, K and V formats, loop identity and position policy. Reject a mismatch before restore. Compare the changed suffix with a clean start through turn 2.

## When to pay for compaction

- **Qwen3-4B, 2026-12-20 (`AG-18`).** Transformers BF16, 1 RTX 3090 at 350 W, 3 documents of 16,539 tokens, 20 serial questions each. Warm native cost 2.314 s to build and 192.4 ms/query, 6.163 s total per document. KV-Surgeon 10x cut queries to 139.3 ms but built in 33.253 s, 36.040 s total. Strict matches were 24 vs 25 of 60, letter matches 47 vs 40. Break-even is extra build time divided by query savings: 583 queries for 10x, 1,475 for 5x (calc). Comparing with 51.093 s cold re-prefill hides the warm alternative.
- **Qwen4, 2026-12-09 (`AG-19`).** Strata 0.2.28, `IQ3_XXS`, 8K FP16 snapshot, 168.59 MB. I restored the decoded bytes into the engine. HEVC at QP 19 gave 5.16x, 609.0 ms encode and 569.2 ms decode. Sorted AV1 at CRF 44 gave 12.78x, 34.2 s encode and 916.2 ms decode. Both retained 30/30 facts and 6/6 multi-hop answers, not proof of lossless bytes. AV1 at CRF 48 gave 20.55x and only 3/30 facts. Consider this for cold archives, not live attention.
- **Qwen4, B200 only, December 2026 (`AG-23`).** Transformers BF16, PG-19, hard resets every 4K to 256K. Naive eviction PPL 16.17, pin first 4 positions 14.08, zero-slot ReSink 14.14. Handle recurrent, convolution and early n-gram history together. Rolling with 2,048 recent tokens got worse, 13.66 -> 13.73. Pin when possible. Do not reset when the initial block survives.

## Time a completed task, not a decoder

On 2026-12-21, [MiniCPM5 vs Qwen4](../cases/minicpm5.md) both solved 5/5 on 1 card, yet the faster decoder used 32 turns vs 22 and finished in 116.08 vs 41.76 s (1 run, `AG-22`). On 2026-12-20, Qwen3-8B BF16 on 1 card with DeLoop trained on 149 pairs cut repeats per repair from 2.42 with a guard to 1.625. Solves fell 4/24 -> 3/24 and time rose 2.697 -> 2.798 s (`AG-25`). Repeat on natural sessions before optimizing a proxy.

## Transfer checklist

1. Log a real agent session first: generation vs reading time, new tokens per turn, how many turns continue from `prompt + answer`, how many read from scratch and why.
2. Find what invalidates the prefix in your client (timestamps, reordered tools, a changed system prompt). Fix that before any engine work.
3. Test A → B → A. A repeat of A → A proves little. Read the counter of restored tokens together with the wall time.
4. After any change of the prefill block size, check that snapshots still save and restore.
5. Compare the common prefix by text if the model can emit non-canonical tokenization.
6. Time the first SSE event separately from the engine timings. Server-side prompt prep can cost seconds.
