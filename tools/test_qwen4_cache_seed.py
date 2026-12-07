#!/usr/bin/env python3
"""Run serial, fresh-process A/B on an identical 2,049-token prompt and decode path."""
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess as sp
import sys
import time


runner, prompt, out = map(Path, sys.argv[1:4])
assert len(json.loads(prompt.read_text())) == 2049
snapshot, legacy, forced_file = (out / name for name in ('seed.pfx', 'old.pfx', 'forced.json'))
resume = '--resume' in sys.argv[4:]
assert resume or (not snapshot.exists() and not legacy.exists())


def fields(line):
    return dict(re.findall(r'(\w+)=([\d.eE+-]+)', line))


def swap():
    return sp.check_output(['/usr/sbin/sysctl', '-n', 'vm.swapusage'], text=True).strip()


def run(name, pfx, restored, *options, forced=True):
    command = [str(runner), '--pack', 'packed/qwen4-35b-a3b-mlx-4bit', '--prompt-ids', str(prompt), '--prefix-cache', str(pfx),
               '--tokens', '17', '--ignore-eos', '--profile-decode', '--profile-prefill',
               '--dump-generated-ids', *options]
    if forced:
        command += ['--forced-decode-ids', str(forced_file)]
    swap_before = swap()
    start = time.monotonic()
    res = sp.run(command, capture_output=True, text=True)
    wall = time.monotonic() - start
    (out / f'{name}.log').write_text(res.stderr)
    res.check_returncode()
    lines = res.stderr.splitlines()
    row = lambda prefix: next(line for line in lines if line.startswith(prefix))
    summary, prefill = (fields(row(prefix)) for prefix in ('prompt_tokens=', 'prefill_profile '))
    steps = [fields(line) for line in lines if line.startswith('decode_profile ')]
    warm = next((fields(line) for line in lines if line.startswith('prefix_expert_warm ')), {})
    assert len(steps) == 16 and all(s['wait_calls'] == '41' for s in steps)
    assert int(fields(row('prefix_cache_hit_tokens='))['prefix_cache_hit_tokens']) == restored
    assert int(prefill['decode_cache_touches']) == 0
    assert int(prefill['decode_cache_entries_after']) == int(prefill['seed_entries'])
    hits = [int(s['expert_hits']) for s in steps]
    reads = [int(s['expert_pread_bytes']) for s in steps]
    assert all(b == (320-k)*1900544 for b, k in zip(reads, hits))
    print(f"{name} first_hit={hits[0]}/320 first_decode_ms={steps[0]['wall_ms']} first_read_bytes={reads[0]} "
          f"hit16_pct={100 * sum(hits) / 5120:.2f} decode_read_bytes={sum(reads)} "
          f"exposed_read16_s={sum(float(s['expert_pread_ms']) - float(s['expert_gpu_overlap_ms']) for s in steps)/1000:.3f} "
          f"decode_tps={summary['decode_tok_s']} cold_ttft_s={summary['cold_ttft_s']} "
          f"prefill_bytes={prefill['expert_pread_bytes']} seed_bytes={prefill['seed_copy_bytes']} seed_s={prefill['seed_s']} "
          f"warm_bytes={warm.get('pread_bytes', 0)} warm_s={warm.get('elapsed_s', 0)} gate_s={warm.get('gate_wait_s', 0)} "
          f"process_s={wall:.3f} process_output_tps={17/wall:.3f} swap_before=({swap_before}) swap_after=({swap()})",
          flush=True)
    ids = [int(s) for s in row('generated_ids:').split()[1:]]
    if forced:
        assert [int(s) for s in row('forced_greedy_ids:').split()[1:]] == ids
    return prefill, hits, warm, ids, row('forced_logit_sha256:') if forced else None


if not resume:
    base, hits, _, ids, _ = run('cold', legacy, 0, '--no-prefill-seed', '--no-prefix-expert-hints', forced=False)
    assert hits[0] == 0
    forced_file.write_text(json.dumps(ids[:-1]))
    seed, hits, _, got, expected = run('seed', snapshot, 0, '--prefill-seed')
    assert ids == got and base['expert_pread_bytes'] == seed['expert_pread_bytes']
    assert 0 < int(seed['seed_copy_bytes']) <= 5498273792 and hits[0] > 0 and float(seed['seed_s']) > 0
else:
    row = lambda name, prefix: next(line for line in (out / f'{name}.log').read_text().splitlines() if line.startswith(prefix))
    ids = list(map(int, row('cold', 'generated_ids:').split()[1:]))
    expected = row('seed', 'forced_logit_sha256:')
    seed = fields(row('seed', 'prefill_profile '))
with legacy.open('rb') as file:
    assert file.read(8) == b'Q4PFX002'
with snapshot.open('rb') as file:
    assert file.read(8) == b'Q4PFX003'
trailer_size = snapshot.stat().st_size - legacy.stat().st_size
assert trailer_size == 2 * (40 + int(seed['seed_entries']))
print(f'PASS: seed reads no additional expert bytes; snapshot overhead={trailer_size} bytes', flush=True)

for name, pfx, limit in [('legacy', legacy, 16), ('restore', snapshot, 0),
                         ('warm8', snapshot, 8), ('warm16', snapshot, 16), ('warm32', snapshot, 32)]:
    _, hits, warm, got, digest = run(name, pfx, 2048, '--no-prefill-seed', '--prefix-warm-per-layer', str(limit))
    assert got == ids and expected == digest
    if limit and pfx == snapshot:
        assert int(warm['pread_bytes']) == limit*40*1900544 and hits[0] > 0
    else:
        assert not warm and hits[0] == 0

# Duplicate a ranked ID but recompute the checksum: only the hints should be ignored.
offset = legacy.stat().st_size - 32
with snapshot.open('r+b') as file:
    file.seek(offset)
    trailer = file.read()
    assert struct.unpack_from('<H', trailer)[0] > 1
    file.seek(offset+4)
    file.write(trailer[2:4])
    file.flush()
    file.seek(0)
    digest = hashlib.sha256()
    remaining = snapshot.stat().st_size - 32
    while remaining:
        data = file.read(min(remaining, 1 << 20))
        digest.update(data)
        remaining -= len(data)
    file.write(digest.digest())
try:
    _, hits, warm, got, digest = run('bad_hint', snapshot, 2048, '--prefix-warm-per-layer', '16')
    assert not warm and hits[0] == 0 and got == ids and digest == expected
    assert 'invalid expert hints' in (out / 'bad_hint.log').read_text()
finally:
    with snapshot.open('r+b') as file:
        file.seek(offset)
        file.write(trailer)

print('PASS: 17 full-logit SHA-256 digests and greedy outputs agree on forced replay; legacy and bad hints fall back; 41 waits unchanged', flush=True)
