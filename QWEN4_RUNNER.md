# Qwen4-35B-A3B Metal Runner v0

Single-sequence, text-only runner for the packed Unsloth MLX 4-bit checkpoint on Apple Silicon. The executable uses Foundation, Metal and Accelerate, not Python, MLX or llama.cpp. Python is only used for offline tooling and tests.

From the project root on the Mac mini, build with Xcode and its Metal toolchain:

```sh
sh tools/build_qwen4.sh
build/qwen4-runner --prompt '用中文写一段不少于一百字的短文，介绍月球的特点。只输出正文。' --tokens 32
```

The tokenizer reads `models/Qwen4-35B-A3B-MLX-4bit/tokenizer.json`; inference uses `packed/qwen4-35b-a3b-mlx-4bit/`. `--context` caps prompt plus generation (default and maximum: 131,072 tokens). KV storage grows on demand. It stays FP32 through 2,048 tokens and uses 4-bit pages beyond that. `--fp32-kv` keeps KV in FP32 and limits the context to 32,768 tokens.

## Decode scheduling

Ordinary decode and [MTP verification](QWEN4_MTP.md) share one scheduler at every context length: 40 router waits and one logits wait. It overlaps shared and cached expert work with disk reads, and fuses routed gate/up/SwiGLU and Hyper-Connections residual/RMSNorm without removing their BF16 rounding points.

Each of the ten QSA layers uses dense GQA through 2,048 tokens. For longer prefixes, the indexer keeps up to 512 complete four-token blocks plus the incomplete tail. The first key omission is at 2,052 tokens.

## Expert cache

The default expert cache budget is 5,500 MB, with or without MTP. Use `--expert-cache-mb` to tune it; `0` disables the cache and `F_NOCACHE`. `--profile-decode` reports device time, logical read volume, read/GPU overlap, and synchronization separately. Raw wait time is not additive.

- `--prefill-seed` fills empty Decode slots from the last suitable Prefill group, ranking experts by routed frequency in its last 128 tokens. A tiny tail does not displace the preceding full group. No resident expert is evicted or aged, and no extra expert read is issued. Use `--prefill-seed-per-layer N` to limit copying or `--no-prefill-seed` to disable it. Copying 5.36 GB took 0.75 s on the M4 in one 2,049-token replay and lost end-to-end despite improving Decode hit rate.
- `--prefix-warm-per-layer N` lets a single background worker prewarm up to `N` saved IDs per layer when restoring a snapshot, unless the new suffix is already selected to seed. It issues **additional SSD reads**; its byte count, elapsed time and exposed wait before Decode are reported separately. Use a new snapshot path to get hints if a fully matched old snapshot has none. A short replay can read more in total with this option.
- `--expert-cache-policy global` is an experimental pooled LRU at the same byte budget. It permits any layer to use free slots in any buffer page. Test it independently of seeding and snapshot warm; `layered` selects the fixed per-layer cache.

Layered caching remains the default; copying and warm reads are opt-in. On one 2,049-token replay, `--prefill-seed-per-layer 32` cut the first Decode step from 517 to 320 ms and reduced the first 16 steps' reads from 3.34 to 2.66 GB. Process wall time barely changed. Global LRU improved Decode by 1.7–4.1% on two short prompts, with effectively no hit-rate change on the 16-step 2,049-token replay. See `tools/test_qwen4_cache_seed.py` and `tools/test_qwen4_cache_policy.py` for the A/B tests.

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

## MLX alignment

Fixtures are generated locally, not tracked. The reference scripts use NumPy, MLX, and an `mlx-lm` checkout at `7b35ab57159442082a64f0a8282ea61b4940cd17` with the `qwen4_exp` model implementation. Install these in `.venv-golden` and place the checkpoint in `models/` before running:

```sh
.venv-golden/bin/python tools/dump_qwen4_golden.py
.venv-golden/bin/python tools/qsa_alignment.py
sh tools/test_qwen4_alignment.sh
```

The short and QSA fixtures default to reference numerics. They check exact hidden states, expert order and weights, and logits on the short prompt, and causal keys and attention outputs across all ten QSA layers. `build/qwen4-runner --test-kv` checks 128K page capacity and rejected-tail overwrite with synthetic inputs; it isn't a full-model 128K replay.
