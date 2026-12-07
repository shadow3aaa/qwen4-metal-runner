#!/usr/bin/env python3
"""Compare synchronous and overlapped copies on the same forced tokens."""
import argparse
from pathlib import Path
import re
from statistics import median
import subprocess
from time import monotonic


STRIDE = 1900544
MAX_CACHE_BYTES = 5498273792


def fields(line):
    return dict(re.findall(r'(\w+)=([\d.eE+-]+)', line))


def parse(stderr):
    lines = stderr.splitlines()
    def row(prefix):
        return next(line for line in lines if line.startswith(prefix))

    prefill = fields(row('prefill_profile '))
    summary = fields(row('prompt_tokens='))
    steps = [fields(line) for line in lines if line.startswith('decode_profile ')]
    assert len(steps) == 16 and all(s['wait_calls'] == '41' for s in steps)
    assert summary['expert_cache_bytes'] == str(MAX_CACHE_BYTES)
    assert int(prefill['decode_cache_touches']) == 0
    assert int(prefill['decode_cache_entries_before']) == 0
    entries = int(prefill['seed_entries'])
    assert int(prefill['decode_cache_entries_after']) == entries
    copied = int(prefill['seed_copy_bytes'])
    assert copied == entries * STRIDE <= MAX_CACHE_BYTES
    digest, greedy = (tuple(row(prefix).split()[1:]) for prefix in ('forced_logit_sha256:', 'forced_greedy_ids:'))
    output = tuple(row('generated_ids:').split()[1:])
    assert len(digest) == len(greedy) == len(output) == 17
    assert all(re.fullmatch(r'[0-9a-f]{64}', h) for h in digest)
    return {'prefill': int(prefill['expert_pread_bytes']), 'copied': copied,
            'seed_s': float(prefill['seed_s']), 'alloc_s': float(prefill['seed_alloc_s']),
            'copy_s': float(prefill['seed_copy_with_faults_s']), 'gate_s': float(prefill['seed_gate_s']),
            'first_ms': float(steps[0]['wall_ms']), 'tps': float(summary['decode_tok_s']),
            'reads': tuple(int(s['expert_pread_bytes']) for s in steps),
            'hits': tuple(int(s['expert_hits']) for s in steps), 'result': (digest, greedy, output)}


def validate(cold, copy, overlap):
    assert cold['prefill'] == copy['prefill'] == overlap['prefill'], 'extra Prefill expert reads'
    assert cold['result'] == copy['result'] == overlap['result'], 'output / logits changed'
    assert cold['copied'] == cold['hits'][0] == 0 < copy['copied'] == overlap['copied']
    assert copy['hits'] == overlap['hits'] and copy['reads'] == overlap['reads'], 'admission changed'
    assert overlap['hits'][0] > cold['hits'][0] and sum(overlap['reads']) < sum(cold['reads'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('runner', 'prompt', 'forced', 'out'):
        p.add_argument(arg, type=Path)
    p.add_argument('--rounds', type=int, default=3)
    args = p.parse_args()
    assert args.rounds > 0
    args.out.mkdir(exist_ok=False)
    cmd = [str(args.runner), '--prompt-ids', str(args.prompt), '--forced-decode-ids', str(args.forced),
           '--tokens', '17', '--profile-prefill', '--profile-decode', '--dump-generated-ids']
    modes = {'cold': '--no-prefill-seed', 'copy': '--prefill-seed', 'overlap': '--prefill-seed-overlap'}
    measurements = {mode: [] for mode in modes}
    for i in range(args.rounds):
        round_ = {}
        # Rotate the execution order to reduce systematic first-run bias.
        for mode in list(modes)[i % 3:] + list(modes)[:i % 3]:
            swap = lambda: subprocess.check_output(['/usr/sbin/sysctl', '-n', 'vm.swapusage'], text=True).strip()
            before = swap()
            start = monotonic()
            res = subprocess.run(['/usr/bin/time', '-l', *cmd, modes[mode]], capture_output=True, text=True)
            wall = monotonic() - start
            (args.out / f'{i+1}-{mode}.log').write_text(res.stderr)
            res.check_returncode()
            m = parse(res.stderr)
            m['wall'] = wall
            round_[mode] = m
            measurements[mode].append(m)
            print(f"round={i+1} {mode} prefill_bytes={m['prefill']} copied={m['copied']} "
                  f"alloc_ms={1000*m['alloc_s']:.3f} copy_with_faults_ms={1000*m['copy_s']:.3f} "
                  f"seed_ms={1000*m['seed_s']:.3f} gate_ms={1000*m['gate_s']:.3f} first_hits={m['hits'][0]}/320 "
                  f"first_ms={m['first_ms']} read16_bytes={sum(m['reads'])} decode_tps={m['tps']} "
                  f"wall_s={wall:.3f} swap_before=({before}) swap_after=({swap()})", flush=True)
        validate(round_['cold'], round_['copy'], round_['overlap'])
    overlap, cold = (measurements[mode] for mode in ('overlap', 'cold'))
    gate_ms = max(1000*m['gate_s'] for m in overlap)
    copy_ms = max(1000*m['seed_s'] for m in overlap)
    a, b = (median(m['wall'] for m in group) for group in (cold, overlap))
    print(f'PASS: identical logits, seeded slots, zero extra expert reads and unchanged 41 waits')
    print(f'overlap_max_seed_ms={copy_ms:.3f} overlap_max_gate_ms={gate_ms:.3f} median_cold_s={a:.3f} median_overlap_s={b:.3f}')
    print(f"{'PASS' if gate_ms < 100 and b <= a else 'FAIL'} latency gate: <100 ms exposed and no median wall regression")
    print(f"{'PASS' if copy_ms < 100 else 'FAIL'} literal budget: <100 ms total seed work")


if __name__ == '__main__':
    main()
