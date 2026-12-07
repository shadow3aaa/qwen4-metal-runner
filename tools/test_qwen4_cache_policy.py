#!/usr/bin/env python3
"""Compare global vs layered LRU at the same budget, then try smaller seeds."""
import json
from pathlib import Path
import re
import subprocess as sp
import sys
from time import monotonic

runner, old, out = map(Path, sys.argv[1:4])
long_prompt = Path(sys.argv[4])
short_prompts = list(map(Path, sys.argv[5:]))


def fields(line):
    return dict(re.findall(r'(\w+)=([\d.eE+-]+)', line))


def run(tag, prompt, steps, *options):
    cmd = [str(runner), '--pack', 'packed/qwen4-35b-a3b-mlx-4bit', '--prompt-ids', str(prompt), '--tokens', str(steps+1), '--ignore-eos',
           '--dump-generated-ids', '--profile-prefill', '--profile-decode', *options]
    swap = lambda: sp.check_output(['/usr/sbin/sysctl', '-n', 'vm.swapusage'], text=True).strip()
    before = swap()
    start = monotonic()
    r = sp.run(cmd, capture_output=True, text=True)
    wall = monotonic()-start
    (out / f'{tag}.log').write_text(r.stderr)
    r.check_returncode()
    lines = r.stderr.splitlines()
    row = lambda p: next(s for s in lines if s.startswith(p))
    summary, prefill = (fields(row(p)) for p in ('prompt_tokens=', 'prefill_profile '))
    assert summary['expert_cache_bytes'] == '5498273792'
    samples = [fields(s) for s in lines if s.startswith('decode_profile ')]
    layer = [fields(s) for s in lines if s.startswith('decode_expert_layer ')]
    assert len(layer) == 40 and len(samples) == steps and all(s['wait_calls'] == '41' for s in samples)
    assert sum(int(l['requests']) for l in layer) == 320*steps
    misses = [int(l['misses']) for l in layer]
    preads = [int(s['expert_pread_bytes']) for s in samples]
    assert sum(misses)*1900544 == sum(preads)
    late = samples[steps//2:]
    ids = list(map(int, row('generated_ids:').split()[1:]))
    digests = None
    if '--forced-decode-ids' in options:
        assert list(map(int, row('forced_greedy_ids:').split()[1:])) == ids
        digests = row('forced_logit_sha256:')
    print(f"{tag} steps={steps} first_hits={samples[0]['expert_hits']} first_ms={samples[0]['wall_ms']} "
          f"hit_pct={100 * (1-sum(misses)/(320*steps)):.2f} pread_bytes={sum(preads)} "
          f"latter_half_hit_pct={sum(float(s['expert_hit_pct']) for s in late)/len(late):.2f} "
          f"exposed_read_s={sum(float(s['expert_pread_ms'])-float(s['expert_gpu_overlap_ms']) for s in samples)/1000:.3f} "
          f"decode_tps={summary['decode_tok_s']} cold_ttft_s={summary['cold_ttft_s']} "
          f"prefill_bytes={prefill['expert_pread_bytes']} seed_bytes={prefill['seed_copy_bytes']} seed_s={prefill['seed_s']} "
          f"wall_s={wall:.3f} output_tps={(steps+1)/wall:.3f} swap_before=({before}) swap_after=({swap()})", flush=True)
    return ids, digests, misses, prefill


def compare(prompt, steps, prefix=(), forced=None):
    tag = prompt.stem
    options = ('--forced-decode-ids', str(forced)) if forced is not None else ()
    ids, hashes, ref, _ = run(tag+'-layered', prompt, steps, *prefix, *options)
    if forced is None:
        forced = out / (tag+'-forced.json')
        forced.write_text(json.dumps(ids[:-1]))
    got, global_hashes, test, _ = run(tag+'-global', prompt, steps, *prefix,
                                    '--expert-cache-policy', 'global', '--forced-decode-ids', str(forced))
    assert ids == got and (hashes is None or hashes == global_hashes)
    change = [a-b for a,b in zip(ref,test)]
    print(f'{tag} per-layer misses saved (global): {change}', flush=True)


compare(long_prompt, 16, ('--prefix-cache', str(old/'seed.pfx')), old/'forced.json')
for prompt in short_prompts:
    compare(prompt, 96)

forced = ('--forced-decode-ids', str(old/'forced.json'))
ids, digest, _, base = run('seed-ab-off', long_prompt, 16, *forced)
for limit in ('16', '32'):
    got, hashes, _, prefill = run('seed-ab-'+limit, long_prompt, 16, *forced, '--prefill-seed-per-layer', limit)
    assert (got, hashes) == (ids, digest) and base['expert_pread_bytes'] == prefill['expert_pread_bytes']
    assert int(prefill['seed_entries']) == 40*int(limit) and prefill['decode_cache_touches'] == '0'
print('PASS: unchanged 41 waits, equivalent forced output, fixed byte budget, and zero-extra-read limited seeding', flush=True)
