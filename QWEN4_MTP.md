# Native Qwen4 MTP (experimental)

MTP uses a separate layer-40 pack and shares the target's token embedding and LM head. The default target expert cache is **5,500 MB** with or without MTP.

From the Qwen4 project root, with the pinned Unsloth `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` available:

```sh
.venv-golden/bin/python tools/pack_qwen4_mtp.py \
  models/Qwen4-MTP-85a51187/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  packed/qwen4-mtp-q8-affine
sh tools/build_qwen4.sh
build/qwen4-runner --prompt '用中文解释天空为什么是蓝色的。' --tokens 32 \
  --mtp packed/qwen4-mtp-q8-affine --mtp-draft 1 --profile-decode
```

The packer checks source SHA-256 before converting. It converts Q8_0 matrices to unsigned group-64 affine (`--bits 8`, the default, or `--bits 4`) and keeps BF16 tensors. Requantization is not bit-identical to GGUF Q8_0. It excludes the duplicate GGUF embedding and LM head. Use a different destination such as `packed/qwen4-mtp-q4-affine` for Q4.

Each verification batch contains one target-selected token and one to three draft guesses (`--mtp-draft 1|2|3`, default 3). The target accepts a matching greedy prefix; rejected tokens are never emitted. Draft K/V after the first row is rebuilt from the accepted target hidden rows.

All three batch widths use the target's ordinary decode scheduler, including after the QSA sparse threshold. When too few generated tokens remain for a batch, the same scheduler runs one token at a time.

MTP can also be explicitly enabled in the JSON-lines REPL:

```sh
printf '%s\n' '"What causes ocean tides?"' '"Why are some tides higher than others?"' |
  build/qwen4-runner --repl --mtp packed/qwen4-mtp-q4-affine --mtp-draft 2 --tokens 97
```

The REPL reuses weights and expert-cache entries across requests, not KV or conversation history. Each request primes new draft KV; `draft_prime_s` and `total_s` in its JSON response include the startup cost that Decode-only TPS omits.

```sh
build/qwen4-runner --golden tests/golden/qwen4-mlx-short --test-verify-four --mtp-draft 1
sh tools/test_qwen4_mtp.sh
/usr/bin/python3 tools/bench_qwen4_mtp.py build/mtp-bench-new --prompt code \
  --cases plain55 q4-b2 --tokens 32 --repeat 2
```

The verifier test checks all accepted prefix lengths against single-token decode; use `--mtp-draft 2` or `3` for wider batches. These tests compare target outputs, not draft logits against the GGUF source.
