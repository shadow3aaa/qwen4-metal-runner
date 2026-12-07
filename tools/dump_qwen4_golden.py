#!/usr/bin/env python3
"""Dump Qwen4 text inference with pinned MLX-LM, one checkpoint layer at a time."""

import argparse
from contextlib import ExitStack
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import struct
import tempfile
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp.config import ModelArgs
from mlx_lm.models.qwen4_exp.layers import DecoderLayer, GatedResidual


REVISION = "a24adf00bacd9ff46c46471bc98c6985fca48b9d"
REFERENCE = "7b35ab57159442082a64f0a8282ea61b4940cd17"
PLE = "ple.ple_embedding.ngram_embedding."
PREFILL = [248045, 872, 198, 108386, 3837, 248046, 198, 248045]
DECODE = [77091, 198, 248044, 108386]
INDEX_NAMES = ("weight", "scales", "biases")


class Checkpoint:
    """Read the original Safetensors directly, without using the packed layout."""

    def __init__(self, root, stack):
        self.config = json.loads((root / "config.json").read_bytes())
        index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.tensors = {}
        for shard in sorted(set(index.values()) - {"model-vision.safetensors"}):
            f = stack.enter_context((root / shard).open("rb"))
            size, = struct.unpack("<Q", f.read(8))
            if not 0 < size < 8 * 1024 * 1024:
                raise ValueError(f"bad Safetensors header: {shard}")
            header = json.loads(f.read(size))
            for key, info in header.items():
                if key != "__metadata__":
                    start, end = info["data_offsets"]
                    self.tensors[key] = f.fileno(), 8 + size + start, end - start, info
            if set(header) - {"__metadata__"} != {k for k, v in index.items() if v == shard}:
                raise ValueError(f"shard does not match its index: {shard}")
        self.quant = self.config["quantization"]

    def read(self, key, selected_rows=None):
        fd, offset, nbytes, info = self.tensors[key]
        shape = tuple(info["shape"])
        dtype = {"BF16": "<u2", "U32": "<u4"}[info["dtype"]]
        if selected_rows is None:
            data = os.pread(fd, nbytes, offset)
            if len(data) != nbytes:
                raise OSError(f"short read: {key}")
        else:
            count = shape[0]
            stride = nbytes // count
            cache = {}
            for r in np.unique(selected_rows):
                row = int(r)
                if not 0 <= row < count:
                    raise ValueError(f"PLE index outside {key}: {row}")
                cache[row] = os.pread(fd, stride, offset + row * stride)
                if len(cache[row]) != stride:
                    raise OSError(f"short read: {key}, row {row}")
            data = b"".join(cache[int(row)] for row in selected_rows.flat)
            shape = (*selected_rows.shape, *shape[1:])
        a = mx.array(np.frombuffer(data, dtype=dtype).reshape(shape))
        return a.view(mx.bfloat16) if info["dtype"] == "BF16" else a

    def load(self, module, prefix, exclude=None):
        keys = [k[len(prefix):] for k in self.tensors if k.startswith(prefix)
                and (exclude is None or not k[len(prefix):].startswith(exclude))]

        def quantize(path, m):
            key = f"{path}.scales" if path else "scales"
            if key not in keys:
                return False
            name = prefix + path if path else prefix.rstrip(".")
            return self.quant.get(name, {k: self.quant[k] for k in ("bits", "group_size", "mode")})

        nn.quantize(module, group_size=64, bits=4, mode="affine", class_predicate=quantize)
        module.load_weights([(k, self.read(prefix + k)) for k in keys], strict=True)
        module.eval()
        mx.eval(module.parameters())
        return module


class DiskTable(nn.Module):
    """Only replace the weight storage; use upstream's gathered affine dequantization."""

    def __init__(self, source, prefix, record):
        super().__init__()
        self._source, self._prefix, self._record = source, prefix, record

    def __call__(self, ids):
        selected = np.asarray(ids.astype(mx.int32))
        self._record.append(selected.copy())
        w, s, b = (self._source.read(self._prefix + name, selected) for name in INDEX_NAMES)
        return mx.dequantize(w, scales=s, biases=b, group_size=64, bits=4, mode="affine")


class RouterTap(nn.Module):
    def __init__(self, impl, tape, field):
        super().__init__()
        self.impl, self._tape, self._field = impl, tape, field

    def __call__(self, *args):
        result = self.impl(*args)
        self._tape[self._field] = (result if self._field == "router_logits" else args[1])
        return result


def save_array(target, name, value):
    if value.dtype in (mx.bfloat16, mx.float16, mx.float32):
        result = np.asarray(value.astype(mx.float32)).copy()
        if not np.isfinite(result).all():
            raise ValueError(f"non-finite reference tensor: {name}")
    else:
        result = np.asarray(value.astype(mx.int32)).copy()
    target[name] = result


def run_layer(source, args, layer_id, ids, input_chunks, output):
    layer = DecoderLayer(args, layer_idx=layer_id)
    prefix = f"model.layers.{layer_id}."
    ple_rows = []
    if layer.ple is not None:
        table_list = layer.ple.ple_embedding.ngram_embedding
        layer.ple.ple_embedding.ngram_embedding = [
            DiskTable(source, f"{prefix}{PLE}{i}.", ple_rows) for i in range(len(table_list))
        ]
        del table_list
    source.load(layer, prefix, exclude=PLE)
    tape = {}
    layer.mlp.gate = RouterTap(layer.mlp.gate, tape, "router_logits")
    layer.mlp.switch_mlp = RouterTap(layer.mlp.switch_mlp, tape, "router_ids")
    full = layer.layer_type == "full_attention"
    cache = CacheList(KVCache(), KVCache()) if full else ArraysCache(2 if layer.ple is None else 4)
    result, next_chunks = {}, []
    for i, (h, chunk) in enumerate(zip(input_chunks, ids, strict=True)):
        phase = "prefill" if i == 0 else f"decode_{i - 1:02d}"
        tape.clear()
        ple_rows.clear()
        mask = create_attention_mask(h, cache=cache[0]) if full else None
        conv_mask = None if full else create_ssm_mask(h, cache=cache)
        h = layer(h, mask=mask, conv_mask=conv_mask, cache=cache, ids=chunk)
        mx.eval(h)
        next_chunks.append(h)
        selected, logits = tape["router_ids"], tape["router_logits"]
        scores = mx.take_along_axis(logits, selected, axis=-1)
        save_array(result, phase + ".hidden", h)
        save_array(result, phase + ".router_ids", selected)
        save_array(result, phase + ".router_weights", mx.softmax(scores, axis=-1))
        save_array(result, phase + ".router_logits", logits)
        if selected.shape != (*chunk.shape, args.num_experts_per_tok):
            raise ValueError(f"bad router shape: layer {layer_id}, {phase}")
        if not full:
            save_array(result, phase + ".gdn_conv", cache[0])
            save_array(result, phase + ".gdn_state", cache[1])
        if layer.ple is not None:
            if len(ple_rows) != 16:
                raise ValueError(f"expected 16 PLE tables, got {len(ple_rows)}")
            result[phase + ".ple_rows"] = np.stack(ple_rows, axis=-1)
            save_array(result, phase + ".ple_conv", cache[2])
            save_array(result, phase + ".ple_history_xor_eos", cache[3])
    np.savez(output, **result)
    return next_chunks


def run(source, output):
    config = ModelArgs.from_dict(source.config).text
    if (config.num_hidden_layers, config.hc_count, config.ple_layer_ids) != (40, 4, [2]):
        raise ValueError("unexpected model topology")
    norm_topk = source.config["text_config"].get("norm_topk_prob", True)
    if not norm_topk:
        raise ValueError("the pinned upstream reference requires normalized top-k weights")
    ids = [mx.array([seq], dtype=mx.int32) for seq in [PREFILL, *([t] for t in DECODE)]]
    embedding = nn.QuantizedEmbedding(config.vocab_size, config.hidden_size,
                                      **source.quant["model.embed_tokens"])
    embedding.load_weights([(k, source.read(f"model.embed_tokens.{k}")) for k in INDEX_NAMES])
    chunks = [mx.tile(embedding(seq), (1, 1, config.hc_count)) for seq in ids]
    mx.eval(*chunks)
    inp = {}
    save_array(inp, "expanded_embeddings", mx.concatenate(chunks, axis=1))
    np.savez(output / "inputs.npz", **inp)
    del embedding
    for layer in range(config.num_hidden_layers):
        chunks = run_layer(source, config, layer, ids, chunks, output / f"layer_{layer:02d}.npz")
        mx.clear_cache()
        if layer == 0 or (layer + 1) % 5 == 0:
            print(f"dumped layers {layer + 1}/40", flush=True)
    mixer = source.load(GatedResidual(config, use_combine=False), "model.hyper_connection_mixer.")
    spec = source.quant["lm_head"]
    head = nn.QuantizedLinear(config.hidden_size, config.vocab_size, bias=False, **spec)
    head.load_weights([(k, source.read(f"lm_head.{k}")) for k in INDEX_NAMES])
    results = {}
    for i, h in enumerate(chunks):
        phase = "prefill" if i == 0 else f"decode_{i - 1:02d}"
        merged = mixer(h)
        save_array(results, phase + ".mixed_hidden", merged)
        save_array(results, phase + ".logits", head(merged))
    np.savez(output / "output.npz", **results)
    return [int(results[k][0, -1].argmax()) for k in results if k.endswith(".logits")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/Qwen4-35B-A3B-MLX-4bit"))
    parser.add_argument("--output", type=Path, default=Path("tests/golden/qwen4-mlx-short"))
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    ref_meta = json.loads(distribution("mlx-lm").read_text("direct_url.json") or "{}")
    if ref_meta.get("vcs_info", {}).get("commit_id") != REFERENCE:
        raise RuntimeError(f"need MLX-LM commit {REFERENCE}")
    if version("mlx") != "0.32.5":
        raise RuntimeError("need MLX 0.32.5")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(256 << 20)
    start = time.monotonic()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mlx-golden-", dir=args.output.parent) as temp, ExitStack() as stack:
        work = Path(temp) / "fixture"
        work.mkdir()
        source = Checkpoint(args.model, stack)
        argmax = run(source, work)
        meta = dict(format="qwen4-mlx-golden-v1", checkpoint="unsloth/Qwen4-35B-A3B-MLX-4bit",
                    checkpoint_revision=REVISION, mlx=version("mlx"), mlx_lm_commit=REFERENCE,
                    device="gpu", prefill_ids=PREFILL, forced_decode_ids=DECODE,
                    argmax_last_token_per_phase=argmax, layers=40, qsa_sparse_selection_covered=False,
                    float_storage="float32", integer_storage="int32",
                    layer_hidden="post-MLP hyper-connection residual, shape [batch, tokens, 8192]")
        (work / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        work.rename(args.output)
    print(f"completed in {time.monotonic() - start:.1f}s; argmax={argmax}; {args.output}", flush=True)


if __name__ == "__main__":
    main()
