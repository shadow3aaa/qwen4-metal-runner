#!/usr/bin/env python3
"""Compare a Metal trace with the pinned MLX Qwen4 fixture."""

import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--golden', type=Path, default=Path('tests/golden/qwen4-mlx-short'))
    p.add_argument('trace', type=Path)
    p.add_argument('--report-only', action='store_true')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--exact', action='store_true', help='also require identical floating-point values')
    a = p.parse_args()
    manifest = json.loads((a.golden / 'manifest.json').read_text())
    phases = ['prefill'] + [f'decode_{i:02d}' for i, _ in enumerate(manifest['forced_decode_ids'])]

    def read(base, ph, key, expected):
        out = np.fromfile(a.trace / f'{base}.{ph}.{key}.bin', dtype=expected.dtype)
        out = out.reshape(expected.shape)
        if not np.isfinite(out).all():
            raise ValueError(f'non-finite value: {base}, {ph}, {key}')
        return out

    def rel(x, y):
        return float(np.linalg.norm(x-y) / max(np.linalg.norm(x), 1e-12))

    worst = {k: (0., '') for k in ('hidden', 'gdn_conv', 'gdn_state', 'ple_conv', 'logits', 'mixed_hidden', 'router_logits')}
    differences = {k: [0, 0] for k in (*worst, 'router_ids', 'router_weights')}

    def measure(key, where, ref, actual):
        err = rel(ref, actual)
        if err > worst[key][0]:
            worst[key] = (err, where)
        differences[key][0] += np.count_nonzero(ref != actual)
        differences[key][1] += ref.size

    n_experts = n_hits = 0
    largest_probability_delta = 0.
    exact_discrete = True
    argmax_hits = argmax_total = 0
    feed_tail = []
    with np.load(a.golden / 'inputs.npz') as g:
        src = g['expanded_embeddings']
        j = 0
        for ph, n in zip(phases, [len(manifest['prefill_ids'])] + [1]*(len(phases)-1), strict=True):
            ref = src[:, j:j+n]
            exact_discrete &= np.array_equal(read('inputs', ph, 'expanded_embeddings', ref), ref)
            j += n
    for layer in range(manifest['layers']):
        name = f'layer_{layer:02d}'
        with np.load(a.golden / f'{name}.npz') as g:
            for ph in phases:
                get = lambda k: g[f'{ph}.{k}']
                ref, ref_w = get('router_ids'), get('router_weights')
                ids = read(name, ph, 'router_ids', ref)
                if np.any(ids < 0) or np.any(ids >= 256) or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0):
                    raise ValueError(f'invalid router IDs: {name}, {ph}')
                weights = read(name, ph, 'router_weights', ref_w)
                if (weights < 0).any() or not np.allclose(weights.sum(-1), 1., atol=1e-6):
                    raise ValueError(f'invalid router weights: {name}, {ph}')
                paired = ref[...,None] == ids[...,None,:]
                hit = paired.any(-1)
                n_hits += int(hit.sum()); n_experts += ref.size
                differences['router_ids'][0] += np.count_nonzero(ref != ids)
                differences['router_ids'][1] += ref.size
                if hit.any():
                    probdiff = np.abs(np.sum(paired*weights[...,None,:], axis=-1)-ref_w)
                    largest_probability_delta = max(largest_probability_delta, float(probdiff[hit].max()))
                counts = differences['router_weights']
                counts[0] += np.count_nonzero(~hit | (np.sum(paired*weights[...,None,:], axis=-1) != ref_w))
                counts[1] += ref_w.size
                for key in ('hidden','gdn_conv','gdn_state','ple_conv','router_logits','ple_rows','ple_history_xor_eos'):
                    if f'{ph}.{key}' not in g:
                        continue
                    base = get(key); cand = read(name, ph, key, base)
                    if np.issubdtype(base.dtype, np.integer):
                        exact_discrete &= np.array_equal(base, cand)
                    else:
                        measure(key, f'{name}/{ph}', base, cand)
                if a.verbose:
                    print(f'{name} {ph} hidden={rel(get("hidden"), read(name,ph,"hidden",get("hidden"))):.5f} routes={int(hit.sum())}/{ref.size}')
    with np.load(a.golden / 'output.npz') as g:
        for ph in phases:
            for key in ('logits','mixed_hidden'):
                base = g[f'{ph}.{key}']; cand = read('output', ph, key, base)
                measure(key, ph, base, cand)
                if key == 'logits':
                    x,y=base.argmax(-1),cand.argmax(-1)
                    argmax_hits += int((x==y).sum()); argmax_total += x.size
                    feed_tail.append((int(x.flat[-1]), int(y.flat[-1])))
    for key, (err, where) in worst.items():
        print(f'{key:>13} relative L2 max {err:.5f}  {where}')
    print(f'top-8 membership {n_hits}/{n_experts}; max weight Δ on matched experts {largest_probability_delta:.5f}')
    print(f'embedding and PLE integer checks: {"exact" if exact_discrete else "FAIL"}')
    print(f'logits argmax {argmax_hits}/{argmax_total}; last-token (MLX, Metal) {feed_tail}')
    if a.exact:
        for key, (different, total) in differences.items():
            print(f'{key:>14} exact: {total-different:,}/{total:,}')
    ok = (exact_discrete and all(x==y for x,y in feed_tail) and n_hits/n_experts>=.99
          and worst['hidden'][0]<=.05 and worst['logits'][0]<=.05
          and worst['gdn_state'][0]<=.05 and largest_probability_delta<=.025)
    if a.exact:
        ok &= all(different == 0 for different, _ in differences.values())
    print('PASS' if ok else 'FAIL numerical acceptance')
    return 0 if ok or a.report_only else 1


if __name__ == '__main__':
    raise SystemExit(main())
