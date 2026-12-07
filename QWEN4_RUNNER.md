# Qwen4-35B-A3B Metal Runner v0

Single-sequence, text-only runner for the packed Unsloth MLX 4-bit checkpoint on Apple Silicon. The executable uses Foundation, Metal and Accelerate, not Python, MLX or llama.cpp. Python is only used for offline tooling and tests.

From the project root on the Mac mini, build with Xcode and its Metal toolchain:

```sh
sh tools/build_qwen4.sh
build/qwen4-runner --prompt '用中文写一段不少于一百字的短文，介绍月球的特点。只输出正文。' --tokens 32
```

The tokenizer reads `models/Qwen4-35B-A3B-MLX-4bit/tokenizer.json`. Normal inference uses `packed/qwen4-35b-a3b-sym-q3/` if installed, otherwise `packed/qwen4-35b-a3b-mlx-4bit/`. `--pack DIR` overrides this choice. `--context` caps prompt plus generation (default and maximum: 131,072 tokens). KV storage grows on demand. It stays FP32 through 2,048 tokens and uses 4-bit pages beyond that. `--fp32-kv` keeps KV in FP32 and limits the context to 32,768 tokens.

## Decode scheduling

Ordinary decode and [MTP verification](QWEN4_MTP.md) share one scheduler at every context length: 40 router waits and one logits wait. It overlaps shared and cached expert work with disk reads, and fuses routed gate/up/SwiGLU and Hyper-Connections residual/RMSNorm without removing their BF16 rounding points.

Each of the ten QSA layers uses dense GQA through 2,048 tokens. For longer prefixes, the indexer keeps up to 512 complete four-token blocks plus the incomplete tail. The first key omission is at 2,052 tokens.

## Expert cache

The default expert cache budget is 5,500 MB, with or without MTP. Use `--expert-cache-mb` to tune it; `0` disables the cache and `F_NOCACHE`. `--profile-decode` reports device time, logical read volume, read/GPU overlap, and synchronization separately. Raw wait time is not additive.

- `--prefill-seed` fills empty Decode slots from the last suitable Prefill group, ranking experts by routed frequency in its last 128 tokens. A tiny tail does not displace the preceding full group. No resident expert is evicted or aged, and no extra expert read is issued. Use `--prefill-seed-per-layer N` to limit copying or `--no-prefill-seed` to disable it. Copying 5.36 GB took 0.75 s on the M4 in one 2,049-token replay and lost end-to-end despite improving Decode hit rate.
- `--prefix-warm-per-layer N` lets a single background worker prewarm up to `N` saved IDs per layer when restoring a snapshot, unless the new suffix is already selected to seed. It issues **additional SSD reads**; its byte count, elapsed time and exposed wait before Decode are reported separately. Use a new snapshot path to get hints if a fully matched old snapshot has none. A short replay can read more in total with this option.
- `--expert-cache-policy global` is an experimental pooled LRU at the same byte budget. It permits any layer to use free slots in any buffer page. Test it independently of seeding and snapshot warm; `layered` selects the fixed per-layer cache.

Layered caching remains the default; copying and warm reads are opt-in. On one 2,049-token replay, `--prefill-seed-per-layer 32` cut the first Decode step from 517 to 320 ms and reduced the first 16 steps' reads from 3.34 to 2.66 GB. Process wall time barely changed. Global LRU improved Decode by 1.7–4.1% on two short prompts, with effectively no hit-rate change on the 16-step 2,049-token replay. See `tools/test_qwen4_cache_seed.py` and `tools/test_qwen4_cache_policy.py` for the A/B tests.

## Experimental compact routed experts

3.25 bits per weight is the quality default when that pack is installed. To generate it, build the latest Metal library and requantize your existing pack locally (NumPy is only required by the offline packer):

```sh
.venv-golden/bin/python tools/pack_qwen4.py \
  --requantize-from-pack packed/qwen4-35b-a3b-mlx-4bit \
  --expert-bits 3 --output packed/qwen4-35b-a3b-sym-q3
sh tools/build_qwen4.sh
build/qwen4-runner --prompt 'Explain tides.' --tokens 32
```

Only routed gate, up and down projections are requantized. Each group of 64 stores one BF16 scale and a symmetric mid-rise code with no stored bias. `resident.bin` and `engram.bin` are shared on the same filesystem by hard link; treat them as immutable. Expert slots are 1,277,952 bytes (3.25 bpw) or 884,736 bytes (2.25 bpw), versus 1,900,544 bytes in the original pack. Both compact formats are lossy. To select the speed tier explicitly, generate with `--expert-bits 2 --output packed/qwen4-35b-a3b-sym-q2` and run with `--pack packed/qwen4-35b-a3b-sym-q2`. Use `--pack packed/qwen4-35b-a3b-mlx-4bit` for original expert weights. Add `--no-prefill-half --fp32-kv` for the reference compute modes as well.

Large-cache measurements are opt-in (`--expert-cache-mb 9000` or `9500`, `--context 4096` or less, without MTP, seeding or prewarm). Above 6,500 MB the runner requires a system `iogpu.wired_limit_mb` of at least 14,336, and stops if macOS reports memory pressure. This does not guarantee safe or faster execution. `--preload-experts` is a cold-start experiment for a layered compact cache that fits all experts. It reads them **before** the first generated token, and does not imply zero system page faults or zero swap.

On the M4 16 GB test host, in one 96-step forced code replay at a 5,500 MB cache, affine ran at 7.55–7.69 tok/s, 3.25 bpw at 9.29–9.66 tok/s, and 2.25 bpw at 13.83–14.54 tok/s. On a second forced JSON replay the same formats reached 6.05, 7.66 and 10.21 tok/s. In greedy smoke tests, affine and 3.25 bpw passed strict JSON, Chinese formatting and 5.8K-token retrieval; 2.25 bpw passed only Chinese formatting. Larger budgets regressed on this host. Fully preloading 2.25 bpw recorded 100% Decode expert hit rate and no expert `pread`, but increased system swap by about 880 MiB and ran at only 4.57 tok/s. Use `tools/bench_qwen4_lowbit.py` to compare with the same prompt and forced IDs.

## Prefill

Prefill groups up to 1,024 prompt tokens per layer by default. Eligible dense projections and routed experts use compensated FP16 GEMM with FP32 accumulation; the router is unchanged. Use `--no-prefill-half --fp32-kv` when comparing exact reference output. The default modes may change logits and generated tokens. Use `--prefill-chunk 512` for smaller chunks or `--prefill-chunk 8` for the small-tile reference. Prefill computation reads into staging; only explicitly selected chunks can seed empty decode slots.

One chunk can read at most the size of `experts.bin`: 19,461,570,560 bytes (18.125 GiB). The cap is per chunk, not per prompt. To check the bound and compare against the reference, run `python3 tools/test_qwen4_prefill.py` after building.

Full 512- and 1,024-token chunks use sequential read-ahead by default. Two temporary 486.5 MB buffers alternate between Metal and the next layer's read, then release before decode. Other sizes read only active experts. Use `--no-prefill-read-ahead` to force sparse reads, or `--prefill-read-ahead` to prefetch any chunk of at least 256 tokens. Compare the default with sparse reads using `python3 tools/bench_qwen4_read_ahead.py prompt.json` (512 token IDs).

`--profile-prefill` reports expert reads, seed copy bytes and time, GPU time, and Decode cache entries before/after Prefill. `--profile-decode` reports each token's hit rate across its 320 routed expert requests and per-layer miss totals. Each CLI process starts with an empty expert cache.

`tools/test_qwen4_cache_isolation.mm` is a cold/warm replay of one 2,049-token prompt. It resets sequence state between runs without clearing the LRU, so a warm repeat measures preservation on the same route, not hit rate on unrelated prompts.

## Reuse a prompt prefix

For agent turns, render the full conversation with the model's chat template and put its token IDs in a JSON array. Use a separate snapshot file per conversation and keep the same file on subsequent turns:

```sh
build/qwen4-runner --prompt-ids turn.json --prefix-cache build/session-1.pfx --tokens 64
```

`--prompt TEXT` also works. The runner reuses an exact leading token match and prefills only the rest. Snapshots end on an eight-token boundary; add `--prefix-tokens N` to cap the saved prefix at a stable boundary (for example, before the changing assistant marker). `prefix_cache_hit_tokens` reports the number of skipped prefill tokens. Model, Metal build, precision mode, or draft pack changes invalidate a snapshot.

Snapshots include model state, optional MTP state, and, when there is a grouped Prefill and a layered cache, a checksummed section with ranked `uint16` expert IDs (about 5.7 KB at the default budget). Use `--no-prefix-expert-hints` to omit the list when saving. Expert weights are never saved. Old `Q4PFX002` snapshots still restore without hints. Keep snapshots private: they contain prompt token IDs. A 2K prefix uses about 160 MB on disk; storing snapshots is opt-in.

## Decode experiments

- **Compact MTP:** use `--mtp packed/qwen4-mtp-q4-affine --mtp-draft 2` (or `3`). Compact verification shares routed gate/up and down weights across the token columns. `--serial-expert-verify` selects the old per-token expert projection path for A/B.
- **Resident pack:** run `.venv-golden/bin/python tools/pack_qwen4_resident.py packed/qwen4-35b-a3b-sym-q2 packed/qwen4-35b-a3b-sym-q2-resident4` and select the result with `--pack`. This splits the byte-exact embedding into a row-wise `pread` file and requantizes the LM head to affine Q4. Use `--head-bits 8` to keep the original head.
- **Persistent cache:** `--repl` accepts one JSON prompt string or token-ID array per line and returns one JSON response with hits, read bytes and timing. It retains the expert cache across independent greedy requests but resets target and optional MTP draft state; this is not a chat-history store or a network server. See [REPL MTP usage](QWEN4_MTP.md).
- **Direct seeding:** `--prefill-seed-direct` reads the last eligible grouped chunk's selected experts directly into free layered-cache slots and uses those bytes for Prefill. It neither copies weights nor evicts residents. This switches that chunk from full-layer read-ahead to sparse reads, so TTFT can regress even with fewer bytes. Cap it with `--prefill-seed-per-layer N` after the direct flag.
- **Expert I/O:** compact packs default to eight workers and split events for ordinary inference (layered cache up to 6,500 MB). The first half's GPU kernels can start before the remaining reads complete, without adding host waits. Original affine packs and fixtures keep four workers and one event. Pass `--expert-io-workers 4 --no-split-expert-io` for the old scheduler.

On the M4 16 GB test host (5,500 MB cache):

| Trial | Result |
| --- | --- |
| Compact MTP, 40-step code task | 2.25 bpw: 8.81 → 10.55 tok/s with two drafts; 3.25 bpw: 7.15 → 8.23 tok/s with three. Greedy IDs matched. |
| Q4 head, 96-step forced code replay | `resident.bin`: 3.02 → 2.23 GB. Median tail GPU time: 5.30 → 3.00 ms. No clear reduction in peak process footprint. |
| Direct seeding, 2,049-token prompt | 4,133 experts admitted with zero copied bytes. First 16 Decode steps: 1.58 → 0.55 GB read. Cold TTFT: 15.15 → 17.73 s. |
| REPL, independent 33-token requests | Two different-prompt transitions improved from 8.04 → 10.43 and 8.61 → 13.86 tok/s. Same-prompt replay reached 19.26 tok/s; this is not a cold-request rate. |
| Split I/O with eight workers, two forced 96-step replays | 12.22 → 14.53 and 10.30 → 10.92 tok/s, with unchanged logits and read bytes. |

See `tools/test_qwen4_decode_next.py` and `tools/test_qwen4_direct_seed.py` for the comparisons. The results are from independent trials and should not be added together.

### Cold CLI: three-run medians

Each replay used a fresh process, 5,500 MB cache and the same 96 forced decode steps for a given prompt. Times are from the M4 16 GB test host.

| Pack | I/O mode | Code Decode | JSON Decode | Code / JSON process wall |
| --- | --- | ---: | ---: | ---: |
| 3.25 bpw | 4 workers, one event | 9.32 tok/s | 7.57 tok/s | 16.94 / 19.63 s |
| 3.25 bpw | 8 workers, split | 9.58 tok/s | 7.93 tok/s | 16.60 / 18.91 s |
| 2.25 bpw | 4 workers, one event | 12.09 tok/s | 10.20 tok/s | 12.94 / 14.72 s |
| 2.25 bpw | 8 workers, split | 13.78 tok/s | 11.51 tok/s | 11.89 / 13.65 s |

Within each pack, I/O changes preserved all logits, per-step expert reads and 41 host waits. Median p95 step time improved on both prompts for both packs; peak process footprint changed by less than 1 MB. Run `tools/bench_qwen4_defaults.py` with the same prompt and forced-ID arrays to compare locally.

In separate free-generation checks with split I/O, 3.25 bpw passed strict JSON, Chinese notice formatting and 5.8K-token exact retrieval (3/3); 2.25 bpw passed notice formatting only (1/3). The JSON check failed on the amount, not the syntax. The long prompt returned the requested key but added formatting and an unrelated note.

```sh
python3 tools/bench_qwen4_defaults.py cold build/qwen4-runner build/qwen4.metallib PROMPT_DIR FORCED_DIR build/cold-ab
python3 tools/bench_qwen4_defaults.py repl build/qwen4-runner build/qwen4.metallib PROMPT_DIR FORCED_DIR build/repl-ab
```

`PROMPT_DIR` contains `code_merge.json` and `json_receipt.json` token arrays; for the cold test, `FORCED_DIR` contains corresponding `*-forced.json` arrays of 96 token IDs. The REPL test uses greedy generation for 96 Decode steps after the initial prediction. It reports the first request separately from a different prompt and then a repeat. REPL `ttft_s` measures internal first-token readiness; JSON lines are sent after the request finishes.

### Persistent REPL: three-run medians

All runs used eight workers and split I/O. Each fresh process handled code → JSON → the same JSON prompt again; target and draft state reset between prompts. MTP used the Q4 draft pack and two guesses, and preserved greedy IDs on these runs.

| Pack | MTP | Changed prompt Decode / wall | Same prompt Decode / wall |
| --- | --- | ---: | ---: |
| 3.25 bpw | Off | 9.42 tok/s / 16.06 s | 10.77 tok/s / 14.70 s |
| 3.25 bpw | Q4, two guesses | 9.63 tok/s / 16.02 s | 10.36 tok/s / 15.31 s |
| 2.25 bpw | Off | 16.29 tok/s / 10.24 s | 19.57 tok/s / 9.11 s |
| 2.25 bpw | Q4, two guesses | 16.40 tok/s / 10.26 s | 19.16 tok/s / 9.34 s |

The quality REPL default is 3.25 bpw with split I/O and no MTP. For speed, explicitly choose the 2.25 bpw pack; leave MTP off unless it helps your workload. MTP improved the first request in this sequence but did not consistently improve the warm ones, and added about 224 MB of peak footprint. Q4 LM head, direct seeding and whole-cache preloading remain opt-in.

## MLX alignment

Fixtures are generated locally, not tracked. The reference scripts use NumPy, MLX, and an `mlx-lm` checkout at `7b35ab57159442082a64f0a8282ea61b4940cd17` with the `qwen4_exp` model implementation. Install these in `.venv-golden` and place the checkpoint in `models/` before running:

```sh
.venv-golden/bin/python tools/dump_qwen4_golden.py
.venv-golden/bin/python tools/qsa_alignment.py
sh tools/test_qwen4_alignment.sh
```

The short and QSA fixtures default to reference numerics. They check exact hidden states, expert order and weights, and logits on the short prompt, and causal keys and attention outputs across all ten QSA layers. `build/qwen4-runner --test-kv` checks 128K page capacity and rejected-tail overwrite with synthetic inputs; it isn't a full-model 128K replay.
