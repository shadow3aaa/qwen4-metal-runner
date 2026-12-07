#!/usr/bin/env python3
"""Replay all ten real QSA layers across the 2,048 / 2,052-token boundaries."""

import argparse
import json
from contextlib import ExitStack
from importlib.metadata import distribution, version
from pathlib import Path
import tempfile

import numpy as np


POSITIONS = (2046, 2047, 2048, 2050, 2051, 2052, 2063, 2064, 2079, 2080)
LAYERS = tuple(range(3, 40, 4))


def dump(model, output):
    import mlx.core as mx
    import mlx.nn as nn
    from dump_qwen4_golden import Checkpoint, ModelArgs, REVISION, REFERENCE
    from mlx_lm.models.cache import CacheList, KVCache
    from mlx_lm.models.qwen4_exp.layers import Attention

    installed = json.loads(distribution('mlx-lm').read_text('direct_url.json') or '{}')
    if version('mlx') != '0.32.5' or installed.get('vcs_info', {}).get('commit_id') != REFERENCE:
        raise RuntimeError(f'expected MLX 0.32.5 and MLX-LM commit {REFERENCE}')
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(256 << 20)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    class Capture(nn.Module):
        def __init__(self, indexer):
            super().__init__()
            self.impl = indexer
            self.last = None

        def __call__(self, *args, **kwargs):
            out = self.impl(*args, **kwargs)
            self.last = out
            return out

        def scores(self, chunk, cache, pos):
            ix = self.impl
            raw = ix.index_qk_proj(chunk)
            q = ix.q_layernorm(raw[..., :512].reshape(1, 1, 4, 128)).transpose(0, 2, 1, 3)
            q = ix.rope(q, offset=pos).astype(mx.float32)
            blocks = cache.values[:, 0, 3:((pos+1)//4)*4:4]
            scores = mx.maximum(q @ blocks[:, None].astype(mx.float32).swapaxes(-1, -2), 0).sum(axis=1) / (128**.5)
            return dict(index_raw=raw, index_normed=q, index_blocks=blocks, index_scores=scores)

    with ExitStack() as stack, tempfile.TemporaryDirectory(prefix='.qsa-', dir=output.parent) as temp:
        checkpoint = Checkpoint(model, stack)
        args = ModelArgs.from_dict(checkpoint.config).text
        root = Path(temp) / 'fixture'
        root.mkdir()
        total = POSITIONS[-1] + 1
        for layer in LAYERS:
            prefix = f'layer_{layer:02d}'
            source = np.random.default_rng(3219 + layer)
            # BF16 input activations, with a common component and variation across
            # positions. Only inputs are synthetic: all Q/K/V/indexer weights are real.
            x = (source.standard_normal((total, 2048), dtype=np.float32) * .20
                 + source.standard_normal((1, 2048), dtype=np.float32) * .30)
            x = mx.array(x[None]).astype(mx.bfloat16)
            np.asarray(x.astype(mx.float32)).tofile(root / (prefix + '.input.bin'))
            attention = checkpoint.load(Attention(args), f'model.layers.{layer}.self_attn.')
            attention.indexer = Capture(attention.indexer)
            cache = CacheList(KVCache(), KVCache())

            def prime(chunk):
                n = chunk.shape[1]
                k = attention.k_proj(chunk).reshape(1, n, 2, 256)
                k = attention.rope(attention.k_norm(k).transpose(0, 2, 1, 3), offset=cache[0].offset)
                v = attention.v_proj(chunk).reshape(1, n, 2, 256).transpose(0, 2, 1, 3)
                saved = cache[0].update_and_fetch(k, v)
                attention.indexer(chunk, cache[1]); mx.eval(saved, cache[1].keys, cache[1].values)

            values = {}
            pos = 0
            for point in POSITIONS:
                while pos < point:
                    end = min(pos + 8, point)
                    prime(x[:, pos:end])
                    pos = end
                out = attention(x[:, point:point+1], cache=cache)
                values[f'{point}.output'] = np.asarray(out.astype(mx.float32)).copy()
                pos = point + 1
                if cache[0].offset != pos or cache[1].offset != pos:
                    raise ValueError(f'{prefix}: cache offset diverged at {point}')
                pick = attention.indexer.last
                if pick is None:
                    positions = np.arange(point+1, dtype=np.int32)
                else:
                    ids, mask = pick
                    positions = np.sort(np.asarray(ids).reshape(-1)[np.asarray(mask).reshape(-1)].astype(np.int32))
                values[f'{point}.positions'] = positions
                if len(positions) != min(512, pos // 4) * 4 + pos % 4 or np.any(positions >= pos):
                    raise ValueError(f'{prefix}: non-causal or wrong-size selection at {point}')
                if pos//4 > 512:
                    for name, tensor in attention.indexer.scores(x[:, point:point+1], cache[1], point).items():
                        values[f'{point}.{name}'] = np.asarray(tensor.astype(mx.float32)).copy()
            np.savez(root / (prefix + '.npz'), **values)
            print(f'{prefix}: {total} tokens; {len(POSITIONS)} target queries', flush=True)
            del attention, cache, x
            mx.clear_cache()
        manifest = dict(format='qwen4-qsa-v1', tokens=total, checkpoints=POSITIONS, layers=LAYERS,
                        checkpoint_revision=REVISION, mlx_lm_commit=REFERENCE,
                        scope='isolated QSA with actual weights and populated KV caches; not a full long-prompt model trace')
        (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        root.rename(output)


def compare(golden, trace):
    worst = (0., None)
    failures, sparsity = [], 0
    for layer in LAYERS:
        prefix = f'layer_{layer:02d}'
        with np.load(golden / (prefix + '.npz'), allow_pickle=False) as oracle:
            for pos in POSITIONS:
                base = f'{prefix}.pos_{pos}'
                a = oracle[f'{pos}.positions']
                b = np.fromfile(trace / (base + '.qsa_selected_0.bin'), dtype='<i4')
                if not np.array_equal(a, b):
                    failures.append(f'{base}: selection differs; missing={np.setdiff1d(a,b)[:12]}, extra={np.setdiff1d(b,a)[:12]}')
                if pos+1 > len(a):
                    sparsity += 1
                x = oracle[f'{pos}.output'].reshape(-1)
                y = np.fromfile(trace / (base + '.qsa_out.bin'), dtype='<f4')
                error = float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12))
                if not np.isfinite(y).all() or error > .01:
                    failures.append(f'{base}: output relative L2 {error:.8f}')
                if error > worst[0]:
                    worst = error, base
    print(f'QSA: {len(LAYERS)} layers, {len(POSITIONS)*len(LAYERS)} queries ({sparsity} with keys omitted)')
    print(f'Worst output relative L2: {worst[0]:.8f} ({worst[1]})')
    for failure in failures:
        print(failure)
    print('FAIL' if failures else 'PASS (all selected key sets equal)')
    return int(bool(failures))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--golden', type=Path, default=Path('tests/golden/qwen4-mlx-qsa'))
    p.add_argument('--model', type=Path, default=Path('models/Qwen4-35B-A3B-MLX-4bit'))
    p.add_argument('--trace', type=Path)
    a = p.parse_args()
    if a.trace is None:
        dump(a.model, a.golden)
        return 0
    return compare(a.golden, a.trace)


if __name__ == '__main__':
    raise SystemExit(main())
