# Qwen4 Metal Runner

Single-sequence Qwen4-35B-A3B inference on Apple Silicon. The Objective-C++ CLI uses Metal and Accelerate, streams routed expert weights from SSD, and keeps hot experts in a bounded cache. Inference does not require Python, MLX, or llama.cpp.

## Build and run

Use an Apple Silicon Mac with Xcode and its Metal toolchain. Download the [Unsloth MLX 4-bit checkpoint](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit/tree/a24adf00bacd9ff46c46471bc98c6985fca48b9d) into `models/Qwen4-35B-A3B-MLX-4bit/`, including `tokenizer.json`. Leave disk space for both the original checkpoint and the generated pack. From the repository root:

```sh
python3 tools/pack_qwen4.py
sh tools/build_qwen4.sh
build/qwen4-runner --prompt '用中文解释天空为什么是蓝色的。' --tokens 32
```

The repository does not include model weights, tokenizers, packed files, generated golden fixtures, or compiled binaries. Python is used by offline tools and tests, not by the runner. To regenerate MLX fixtures, see the pinned reference and scripts in the [runner notes](QWEN4_RUNNER.md#mlx-alignment).

If the [3.25 bpw routed-expert pack](QWEN4_RUNNER.md#experimental-compact-routed-experts) is installed, the runner uses it by default. Otherwise it uses the original affine pack. Use `--repl` to keep expert weights cached across independent requests.

## Start reading here

| Area | Source |
|---|---|
| CLI, model state and Metal host bindings | [`qwen4_runner.mm`](src/qwen4_runner.mm) |
| Grouped Prefill and SSD read-ahead | [`qwen4_prefill.inc`](src/qwen4_prefill.inc) |
| Shared Decode/MTP verifier schedule | [`qwen4_decode.inc`](src/qwen4_decode.inc) |
| Layered and experimental global expert LRU | [`qwen4_expert_cache.inc`](src/qwen4_expert_cache.inc) |
| Prefix snapshots and expert ID hints | [`qwen4_prefix.inc`](src/qwen4_prefix.inc) |
| Metal kernels | [`qwen4_kernels.metal`](src/qwen4_kernels.metal), [`qwen4_decode.metal.inc`](src/qwen4_decode.metal.inc) |

See the [runner notes](QWEN4_RUNNER.md) for profiling, cache policy and reference modes, or [MTP notes](QWEN4_MTP.md) for speculative decoding.

## Measured on an M4 Mac mini (16 GB)

- **Prefill:** 98.9 tok/s for one 1,024-token block; about 86.9 tok/s on one 5.8K-token prompt. Defaults are 1,024-token chunks, compensated FP16 GEMM, and paged 4-bit KV beyond 2,048 tokens.
- **Decode:** 5.4–7.7 tok/s on three short prompts and 3.7–5.2 tok/s on three roughly 5.8K-token prompts. These ranges exclude Prefill; same-prompt warm replay is not representative of a fresh request.
- **Cold-start bottleneck:** routing precedes cold expert reads at each layer. Prefill seeding can reuse already-staged weights without extra reads; fewer Decode misses do not necessarily mean lower end-to-end latency.
