#!/usr/bin/env python3
"""Pack the Unsloth Qwen4-35B-A3B MLX-4bit checkpoint, text only.

All offsets in layout.json are byte offsets from the start of their file,
except for field offsets within an expert slot or PLE row. Values are copied
as little-endian bytes: no dequantization, rounding, or re-quantization.
"""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import time


LAYERS, EXPERTS, TOP_K, HIDDEN, INTERMEDIATE = 40, 256, 8, 2048, 512
PAGE = 16384
EXPERT_STRIDE = 116 * PAGE
PLE_ROWS = (10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
            10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
            10000261, 10000271, 10000303, 10000339)
PLE_STRIDE = 72
PLE_PREFIX = "model.layers.1.ple.ple_embedding.ngram_embedding."
DTYPE_BYTES = {"U32": 4, "BF16": 2}
FIELDS = ("weight", "scales", "biases")
COPY_CHUNK = 8 << 20
EXPERT_BATCH = 16
PLE_BATCH = 1 << 18
DEFAULT_MODEL = "models/Qwen4-35B-A3B-MLX-4bit"
DEFAULT_OUTPUT = "packed/qwen4-35b-a3b-mlx-4bit"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def align(offset, alignment):
    return (offset + alignment - 1) // alignment * alignment


def read_at(fd, offset, size):
    block = os.pread(fd, size, offset)
    if len(block) == size:
        return block
    data = bytearray(block)
    while len(data) < size:
        block = os.pread(fd, size - len(data), offset + len(data))
        if not block:
            raise EOFError(f"unexpected EOF at byte {offset + len(data)}")
        data.extend(block)
    return data


@dataclass(frozen=True)
class Tensor:
    fd: int
    offset: int
    size: int
    dtype: str
    shape: tuple

    def read(self, offset=0, size=None):
        if size is None:
            size = self.size - offset
        require(0 <= offset <= offset + size <= self.size, "tensor read out of bounds")
        return read_at(self.fd, self.offset + offset, size)


def open_tensors(root, index, stack):
    names = tuple(f"model-{i:05d}-of-00007.safetensors" for i in range(1, 8))
    sources = {k: v for k, v in index.items() if v != "model-vision.safetensors"}
    require(set(sources.values()) == set(names), "unexpected set of text shards")
    require(all(k.startswith("vision_tower.") == (v == "model-vision.safetensors")
                for k, v in index.items()), "unexpected vision tensor placement")
    tensors = {}
    for name in names:
        f = stack.enter_context((root / name).open("rb"))
        length = struct.unpack("<Q", f.read(8))[0]
        require(0 < length <= 8 << 20, f"invalid header length in {name}")
        header = json.loads(f.read(length))
        header.pop("__metadata__", None)
        require(header.keys() == {k for k, v in sources.items() if v == name},
                f"index does not match {name}")
        base = 8 + length
        cursor = 0
        for key, info in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"][0]):
            lo, hi = info["data_offsets"]
            dtype, shape = info["dtype"], tuple(info["shape"])
            require(all(isinstance(n, int) and n > 0 for n in shape)
                    and dtype in DTYPE_BYTES and lo == cursor
                    and hi - lo == math.prod(shape) * DTYPE_BYTES[dtype],
                    f"invalid tensor descriptor: {key}")
            tensors[key] = Tensor(f.fileno(), base + lo, hi - lo, dtype, shape)
            cursor = hi
        require(base + cursor == os.fstat(f.fileno()).st_size, f"wrong shard size: {name}")
    return tensors


def make_plan(config, tensors):
    text = config["text_config"]
    expected = dict(num_hidden_layers=LAYERS, num_experts=EXPERTS,
                    num_experts_per_tok=TOP_K, hidden_size=HIDDEN,
                    moe_intermediate_size=INTERMEDIATE, vocab_size=248320)
    require(config["model_type"] == "qwen4_moe" and text["model_type"] == "qwen4_moe_text"
            and all(text[k] == v for k, v in expected.items())
            and text["layer_types"] ==
            ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
            "unexpected Qwen4 topology")
    quant = config["quantization"]
    default_q = {k: quant[k] for k in ("mode", "bits", "group_size")}
    require(default_q == dict(mode="affine", bits=4, group_size=64), "wrong quantization")
    pending = dict(tensors)

    def take(name, dtype, shape):
        t = pending.pop(name)
        require((t.dtype, t.shape) == (dtype, shape), f"wrong layout for {name}")
        return t

    def check_quant(name, bits):
        require(quant.get(name, default_q) == dict(mode="affine", bits=bits, group_size=64),
                f"wrong quantization for {name}")

    expert_layout = {}
    expert_layers = []
    for layer in range(LAYERS):
        part = []
        cursor = 0
        for proj, bits, rows, cols in (("gate_proj", 4, INTERMEDIATE, HIDDEN),
                                      ("up_proj", 4, INTERMEDIATE, HIDDEN),
                                      ("down_proj", 5, HIDDEN, INTERMEDIATE)):
            name = f"model.layers.{layer}.mlp.switch_mlp.{proj}"
            check_quant(name, bits)
            for field in FIELDS:
                weight = field == "weight"
                dtype = "U32" if weight else "BF16"
                shape = (rows, cols * bits // 32 if weight else cols // 64)
                t = take(f"{name}.{field}", dtype, (EXPERTS, *shape))
                size = t.size // EXPERTS
                part.append((cursor, size, t))
                if layer == 0:
                    expert_layout[f"{proj}.{field}"] = dict(
                        offset=cursor, nbytes=size, dtype=dtype, shape=shape, bits=bits)
                cursor += size
        require(cursor == EXPERT_STRIDE and cursor % PAGE == 0, "wrong expert slot size")
        expert_layers.append(part)

    ple_layout, ple_tables = [], []
    cursor = 0
    for i, rows in enumerate(PLE_ROWS):
        name = f"{PLE_PREFIX}{i}"
        check_quant(name, 4)
        t = (take(f"{name}.weight", "U32", (rows, 16)),
             take(f"{name}.scales", "BF16", (rows, 2)),
             take(f"{name}.biases", "BF16", (rows, 2)))
        cursor = align(cursor, PAGE)
        ple_layout.append(dict(id=i, offset=cursor, rows=rows))
        ple_tables.append((cursor, rows, t))
        cursor += rows * PLE_STRIDE
    ple_size = cursor

    resident = {}
    cursor = 0
    for name, t in sorted(pending.items()):
        require(re.match(r"^(?:model\.|lm_head\.)", name)
                and ".switch_mlp." not in name and ".ngram_embedding." not in name,
                f"unclassified text tensor: {name}")
        cursor = align(cursor, 64)
        desc = dict(offset=cursor, nbytes=t.size, dtype=t.dtype, shape=t.shape)
        if t.dtype == "U32":
            require(name.endswith(".weight"), f"unexpected packed tensor: {name}")
            prefix = name[:-7]
            spec = quant.get(prefix, default_q)
            require(spec["mode"] == "affine" and spec["group_size"] == 64
                    and spec["bits"] in (4, 8), f"unexpected resident quantization: {prefix}")
            scalars = t.shape[:-1] + (t.shape[-1] * 32 // (64 * spec["bits"]),)
            for field in ("scales", "biases"):
                meta = pending[f"{prefix}.{field}"]
                require(meta.dtype == "BF16" and meta.shape == scalars,
                        f"wrong affine companions: {prefix}.{field}")
            desc["quantization"] = spec
        resident[name] = desc
        cursor += t.size
    require(len(resident) == 1863 and sum(t.size for t in pending.values()) == 3023207680,
            "unexpected resident tensor set")
    for layer in range(LAYERS):
        router = pending[f"model.layers.{layer}.mlp.gate.weight"]
        require(router.dtype == "BF16" and router.shape == (EXPERTS, HIDDEN),
                f"unexpected router layout in layer {layer}")
    layout = {
        "format": "qwen4-runner-pack-v1",
        "byte_order": "little",
        "model": "unsloth/Qwen4-35B-A3B-MLX-4bit",
        "text_only": True,
        "topology": expected,
        "affine_group_size": 64,
        "resident": {"file": "resident.bin", "size": align(cursor, PAGE), "tensors": resident},
        "experts": {"file": "experts.bin", "size": LAYERS * EXPERTS * EXPERT_STRIDE,
                    "data_offset": 0, "layer_count": LAYERS, "experts_per_layer": EXPERTS,
                    "stride": EXPERT_STRIDE, "alignment": PAGE, "fields": expert_layout},
        "engram": {"file": "engram.bin", "size": align(ple_size, PAGE), "layer": 1,
                   "row_stride": PLE_STRIDE, "bits": 4, "tables": ple_layout,
                   "fields": {"weight": dict(offset=0, nbytes=64, dtype="U32", shape=[16]),
                              "scales": dict(offset=64, nbytes=4, dtype="BF16", shape=[2]),
                              "biases": dict(offset=68, nbytes=4, dtype="BF16", shape=[2])}},
    }
    return layout, expert_layers, ple_tables


def resident_pass(f, tensors, layout, verify):
    for name, t in tensors.items():
        base = layout["tensors"][name]["offset"]
        if not verify:
            f.seek(base)
        for offset in range(0, t.size, COPY_CHUNK):
            block = t.read(offset, min(COPY_CHUNK, t.size - offset))
            if verify:
                require(read_at(f.fileno(), base + offset, len(block)) == block,
                        f"resident round trip failed: {name} + {offset}")
            else:
                f.write(block)


def expert_pass(f, layers, verify):
    for layer, fields in enumerate(layers):
        for first in range(0, EXPERTS, EXPERT_BATCH):
            count = min(EXPERT_BATCH, EXPERTS - first)
            base = (layer * EXPERTS + first) * EXPERT_STRIDE
            size = count * EXPERT_STRIDE
            packed = memoryview(read_at(f.fileno(), base, size) if verify else bytearray(size))
            for field_offset, field_size, t in fields:
                source = memoryview(t.read(first * field_size, count * field_size))
                for i in range(count):
                    src = source[i * field_size:(i + 1) * field_size]
                    lo = i * EXPERT_STRIDE + field_offset
                    dst = packed[lo:lo + field_size]
                    if verify:
                        if dst.tobytes() != src.tobytes():
                            raise ValueError(f"expert round trip failed: layer {layer}, "
                                             f"expert {first + i}, field byte {field_offset}")
                    else:
                        dst[:] = src
            if not verify:
                f.write(packed)
        if (layer + 1) % 10 == 0:
            print(f"  expert layers: {layer + 1}/{LAYERS}", flush=True)


def ple_pass(f, tables, verify):
    for table, (base, rows, fields) in enumerate(tables):
        if not verify:
            f.seek(base)
        for first in range(0, rows, PLE_BATCH):
            count = min(PLE_BATCH, rows - first)
            size = count * PLE_STRIDE
            offset = base + first * PLE_STRIDE
            packed = memoryview(read_at(f.fileno(), offset, size) if verify else bytearray(size))
            weights = memoryview(fields[0].read(first * 64, count * 64)).cast("Q")
            packed_words = packed.cast("Q")
            lanes = [(packed_words[i::9], weights[i::8]) for i in range(8)]
            packed_meta = packed.cast("I")
            for field, lane in zip(fields[1:], (16, 17)):
                meta = memoryview(field.read(first * 4, count * 4)).cast("I")
                lanes.append((packed_meta[lane::18], meta))
            for out, original in lanes:
                if verify:
                    if out.tobytes() != original.tobytes():
                        raise ValueError(f"PLE round trip failed: table {table}, row batch {first}")
                else:
                    out[:] = original
            if not verify:
                f.write(packed)
        if (table + 1) % 4 == 0:
            print(f"  PLE tables: {table + 1}/{len(tables)}", flush=True)


def requantize_pack(source, output, bits, sample=False):
    # NumPy is needed only for offline requantization. No resident tensor is
    # decoded or copied; immutable resident/PLE payloads are shared by hard link.
    import numpy as np

    source = source.resolve()
    layout = json.loads((source / 'layout.json').read_bytes())
    meta = layout['experts']
    require(layout['format'] == 'qwen4-runner-pack-v1' and meta['stride'] == EXPERT_STRIDE
            and meta['size'] == LAYERS * EXPERTS * EXPERT_STRIDE
            and 'format' not in meta, 'requantization requires the original affine pack')
    fields = meta['fields']
    out_fields, specs, stride = {}, [], 0
    for proj, affine, rows, cols in (('gate_proj', 4, INTERMEDIATE, HIDDEN),
                                     ('up_proj', 4, INTERMEDIATE, HIDDEN),
                                     ('down_proj', 5, HIDDEN, INTERMEDIATE)):
        groups = rows * cols // 64
        specs.append((affine, groups, [fields[f'{proj}.{key}']['offset'] for key in FIELDS], stride))
        for field, size, dtype, shape in (('weight', rows*cols*bits//8, 'U32', [rows, cols*bits//32]),
                                           ('scales', groups*2, 'BF16', [rows, cols//64])):
            out_fields[f'{proj}.{field}'] = dict(offset=stride, nbytes=size, dtype=dtype, shape=shape, bits=bits)
            stride += size
    require(stride % PAGE == 0, 'quantized slot is not page aligned')
    count = 1 if sample else LAYERS * EXPERTS
    require(not (output.exists() or output.is_symlink()), f'output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(output.parent).free >= count * stride + (1 << 30),
            f'need {(count * stride + (1 << 30)) / (1 << 30):.2f} GiB free including 1 GiB reserve')

    mask = (1 << bits) - 1
    center = np.float32(mask / 2)
    positions = np.arange(64, dtype=np.uint32)
    src_indices = {b: (positions*b//32, positions*b%32) for b in (4, 5)}
    out_words, out_shifts = positions*bits//32, positions*bits%32

    def bf16(x):
        x = x.view(np.uint32)
        return ((x + 0x7fff + ((x >> 16) & 1)) >> 16).astype('<u2')

    def expand(x):
        return (x.astype(np.uint32) << 16).view(np.float32)

    def quantize(x):
        # Symmetric mid-rise codebook (q - center) * scale. Fit scale to
        # group MSE instead of forcing the largest weight to be exact.
        scale = np.max(abs(x), axis=1, keepdims=True) / center
        for _ in range(3):
            code = np.clip(np.rint(x / np.where(scale > 0, scale, 1) + center), 0, mask)
            q = code - center
            scale = np.maximum(0, np.sum(q*x, axis=1, keepdims=True) / np.sum(q*q, axis=1, keepdims=True))
        stored = bf16(scale)
        scale = expand(stored)
        code = np.clip(np.rint(x / np.where(scale > 0, scale, 1) + center), 0, mask).astype(np.uint32)
        # Exactly 2*bits words per 64-element group, little-endian across
        # word boundaries. Use a constant loop over 64 columns, not weights.
        words = np.zeros((x.shape[0], 2*bits), dtype='<u4')
        for i, (word, shift) in enumerate(zip(out_words, out_shifts)):
            words[:, word] |= code[:, i] << shift
            if shift + bits > 32:
                words[:, word+1] |= code[:, i] >> (32-int(shift))
        error = np.sum((x - (code.astype(np.float32)-center)*scale)**2, dtype=np.float64)
        energy = np.sum(x*x, dtype=np.float64)
        return words, stored, error, energy

    with tempfile.TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as tmp:
        bundle = Path(tmp) / 'bundle'
        bundle.mkdir()
        for key in ('resident', 'engram') if not sample else ():
            src = source / layout[key]['file']
            require(src.is_file() and src.stat().st_size == layout[key]['size'], f'invalid {key} file')
            os.link(src, bundle / layout[key]['file'])
        stats = [[0., 0.] for _ in specs]
        with (source / meta['file']).open('rb') as f, (bundle / 'experts.bin').open('xb') as out:
            require(os.fstat(f.fileno()).st_size == meta['size'], 'invalid experts file size')
            for expert in range(count):
                block = f.read(EXPERT_STRIDE)
                require(len(block) == EXPERT_STRIDE, 'truncated affine expert')
                for i, (affine, groups, (w, s, b), _) in enumerate(specs):
                    words = np.frombuffer(block, '<u4', groups*2*affine, w).reshape(groups, 2*affine)
                    index, shift = src_indices[affine]
                    hi = words[:, np.minimum(index+1, 2*affine-1)] << ((32-shift) % 32)
                    codes = ((words[:, index] >> shift) | (hi * (shift+affine > 32))) & ((1 << affine)-1)
                    scale = expand(np.frombuffer(block, '<u2', groups, s))[:, None]
                    bias = expand(np.frombuffer(block, '<u2', groups, b))[:, None]
                    x = codes.astype(np.float32)*scale + bias
                    words, scale, error, energy = quantize(x)
                    out.write(words.tobytes()); out.write(scale.tobytes())
                    stats[i][0] += error; stats[i][1] += energy
                if (expert+1) % EXPERTS == 0:
                    print(f'  quantized expert layers: {(expert+1)//EXPERTS}/{LAYERS}', flush=True)
            require(out.tell() == count * stride, 'wrong output expert size')
        meta.update(format='symmetric-midrise-g64-v1', bits=bits, fields=out_fields,
                    stride=stride, size=count*stride)
        if sample:
            layout['format'] = 'qwen4-expert-sample-v1'
        (bundle / 'layout.json').write_text(json.dumps(layout, indent=2, sort_keys=True) + '\n')
        require(not (output.exists() or output.is_symlink()), f'output appeared: {output}')
        bundle.rename(output)
    for name, (error, energy) in zip(('gate', 'up', 'down'), stats):
        print(f'{name} relative weight RMSE: {math.sqrt(error / energy) if energy else 0:.6f}')
    print(f'{count:,} experts, {stride:,} bytes/expert, {bits + .25:g} bpw: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true", help="verify an existing pack")
    parser.add_argument('--requantize-from-pack', type=Path, help='requantize routed experts in an original affine pack')
    parser.add_argument('--expert-bits', type=int, choices=(2, 3))
    parser.add_argument('--sample-expert', action='store_true', help='emit only one expert for numerical tests, not inference')
    args = parser.parse_args()
    if args.requantize_from_pack:
        if args.expert_bits is None or args.output is None or args.verify_only:
            parser.error('requantization requires --expert-bits and --output; it does not support --verify-only')
        requantize_pack(args.requantize_from_pack, args.output.absolute(), args.expert_bits, args.sample_expert)
        return
    if args.expert_bits is not None or args.sample_expert:
        parser.error('--expert-bits and --sample-expert require --requantize-from-pack')
    model, output = args.model.resolve(), (args.output or Path(DEFAULT_OUTPUT)).absolute()
    started = time.monotonic()
    config = json.loads((model / "config.json").read_bytes())
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    with ExitStack() as stack:
        tensors = open_tensors(model, index, stack)
        layout, experts, ple = make_plan(config, tensors)
        resident = {k: tensors[k] for k in layout["resident"]["tensors"]}
        jobs = ((layout["resident"], lambda f, v: resident_pass(f, resident, layout["resident"], v)),
                (layout["experts"], lambda f, v: expert_pass(f, experts, v)),
                (layout["engram"], lambda f, v: ple_pass(f, ple, v)))
        # Use a canonical, JSON-native layout for the standalone verification pass.
        manifest = json.dumps(layout, indent=2, sort_keys=True) + "\n"

        def verify(bundle):
            require(json.loads((bundle / "layout.json").read_bytes()) == json.loads(manifest),
                    "layout.json does not match the checkpoint")
            for meta, transfer in jobs:
                print(f"Verifying {meta['file']} byte-for-byte", flush=True)
                with (bundle / meta["file"]).open("rb", buffering=0) as f:
                    require(os.fstat(f.fileno()).st_size == meta["size"],
                            f"wrong file size: {meta['file']}")
                    transfer(f, True)

        if args.verify_only:
            verify(output)
        else:
            require(not (output.exists() or output.is_symlink()), f"output already exists: {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            required = sum(meta["size"] for meta, _ in jobs)
            require(shutil.disk_usage(output.parent).free > required, "not enough space for pack")
            with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as tmp:
                bundle = Path(tmp) / "bundle"
                bundle.mkdir()
                for meta, transfer in jobs:
                    print(f"Packing {meta['file']} ({meta['size']:,} bytes)", flush=True)
                    with (bundle / meta["file"]).open("xb", buffering=COPY_CHUNK) as f:
                        transfer(f, False)
                        f.truncate(meta["size"])
                (bundle / "layout.json").write_text(manifest, encoding="utf-8")
                verify(bundle)
                require(not (output.exists() or output.is_symlink()), f"output appeared: {output}")
                bundle.rename(output)
        print(f"Verified {len(resident)} resident tensors, {LAYERS * EXPERTS:,} experts and "
              f"{sum(PLE_ROWS):,} PLE rows in {time.monotonic() - started:.1f}s: {output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, struct.error, EOFError) as exc:
        sys.exit(f"pack_qwen4: {exc}")
