#!/usr/bin/env python3
"""Check disk prefix extension and exact persisted state with fresh processes."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

runner = sys.argv[1] if len(sys.argv) > 1 else 'build/qwen4-runner'
kernels = sys.argv[2] if len(sys.argv) > 2 else 'build/qwen4.metallib'
out = Path(tempfile.mkdtemp(prefix='prefix-test.', dir='build'))
text = 'Please explain why the sky is blue. ' * 8
tokens = [int(x) for x in subprocess.check_output([runner, '--prompt', text, '--dump-ids']).split()]
assert len(tokens) >= 48
base, extended = out/'base.json', out/'extended.json'
base.write_text(json.dumps(tokens[:24]))
extended.write_text(json.dumps(tokens[:48]))


def run(name, ids, snapshot, restored, extra=(), hints=False):
    cmd = [runner, '--kernels', kernels, '--pack', 'packed/qwen4-35b-a3b-mlx-4bit', '--no-prefill-half', '--fp32-kv',
           *([] if hints else ['--no-prefix-expert-hints']),
           '--prompt-ids', str(ids), '--prefix-cache', str(snapshot),
           '--tokens', '6', '--ignore-eos', '--dump-generated-ids', *extra]
    res = subprocess.run(cmd, capture_output=True, text=True)
    (out/f'{name}.log').write_text(res.stderr)
    if res.returncode:
        raise RuntimeError(res.stderr)
    assert f'prefix_cache_hit_tokens={restored} ' in res.stderr, res.stderr
    result = re.search(r'^generated_ids: (.+)$', res.stderr, re.M)[1].split()
    assert len(result) == 6
    return result


for mode, args in [('plain', ()), ('mtp', ('--mtp', 'packed/qwen4-mtp-q4-affine', '--mtp-draft', '1'))]:
    live, ref = out/f'{mode}.pfx', out/f'{mode}-ref.pfx'
    run(f'{mode}-seed', base, live, 0, args)
    assert live.stat().st_mode & 0o777 == 0o600
    resumed = run(f'{mode}-extend', extended, live, 24, args)
    assert resumed == run(f'{mode}-fresh', extended, ref, 0, args)
    assert live.read_bytes() == ref.read_bytes(), 'resumed state differs from fresh prefill'
    assert resumed == run(f'{mode}-hit', extended, live, 48, args)
    if mode == 'plain':
        with live.open('r+b') as f:
            f.seek(-1, 2)
            b = f.read(1)[0]
            f.seek(-1, 2)
            f.write(bytes([b ^ 1]))
        assert resumed == run('plain-corrupt', extended, live, 0)
        assert 'checksum mismatch' in (out/'plain-corrupt.log').read_text()
        changed = out/'changed.json'
        changed.write_text(json.dumps([tokens[0] ^ 1, *tokens[1:48]]))
        run('plain-mismatch', changed, live, 0)
    print(f'PASS {mode}: exact prefix extension state and greedy IDs', flush=True)
with_hints = out/'hints.pfx'
fresh = run('hints-fresh', base, with_hints, 0, hints=True)
with with_hints.open('rb') as f:
    assert f.read(8) == b'Q4PFX003'
assert fresh == run('hints-warm', base, with_hints, 24, ('--prefix-warm-per-layer', '8'), hints=True)
assert 'prefix_expert_warm entries=320 pread_bytes=608174080' in (out/'hints-warm.log').read_text()
print('PASS: snapshots save ranked hints by default; full restore with warm preserves greedy IDs', flush=True)
print(out)
