#!/usr/bin/env python3
"""Compare routed-expert packs on the same tokens without mixing prefill and decode."""
import argparse
import json
from pathlib import Path
import re
from statistics import median
import subprocess
from time import monotonic


def fields(line):
    return dict(re.findall(r'(\w+)=([\d.eE+-]+)', line))


def sysctl(key):
    return subprocess.check_output(['/usr/sbin/sysctl', '-n', key], text=True).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('runner', 'kernels', 'prompt', 'forced', 'out'):
        p.add_argument(arg, type=Path)
    p.add_argument('--large-cache', action='store_true', help='run opt-in guarded 9000/9500 MB trials')
    args = p.parse_args()
    steps = len(json.loads(args.forced.read_text()))
    assert steps >= 16
    cases = [('affine', 'mlx-4bit', 5500, False), ('affine6500', 'mlx-4bit', 6500, False),
             ('sym3', 'sym-q3', 5500, False), ('sym2', 'sym-q2', 5500, False)]
    if args.large_cache:
        if int(sysctl('iogpu.wired_limit_mb')) < 14336:
            p.error('large trial requires admin opt-in: iogpu.wired_limit_mb >= 14336')
        cases += [('affine9000', 'mlx-4bit', 9000, False), ('affine9500', 'mlx-4bit', 9500, False),
                  ('sym39500', 'sym-q3', 9500, False), ('sym29500', 'sym-q2', 9500, True)]
    args.out.mkdir(exist_ok=False)
    baseline = None
    for name, pack, cache, preload in cases:
        path = Path('packed')/f'qwen4-35b-a3b-{pack}'
        if not (path/'layout.json').is_file():
            print(f'SKIP {name}: pack not built', flush=True)
            continue
        cmd = [str(args.runner), '--kernels', str(args.kernels), '--pack', str(path),
               '--context', '4096', '--expert-cache-mb', str(cache), '--prompt-ids', str(args.prompt),
               '--forced-decode-ids', str(args.forced), '--tokens', str(steps+1), '--profile-decode',
               '--profile-prefill', '--dump-generated-ids']
        if preload:
            cmd.append('--preload-experts')
        before = sysctl('vm.swapusage')
        start = monotonic()
        res = subprocess.run(['/usr/bin/time', '-l', *cmd], capture_output=True, text=True)
        wall = monotonic()-start
        (args.out/f'{name}.log').write_text(res.stderr)
        res.check_returncode()
        rows = res.stderr.splitlines()
        row = lambda prefix: next(s for s in rows if s.startswith(prefix))
        summary = fields(row('prompt_tokens='))
        stride = int(summary['expert_stride_bytes'])
        prefill = fields(row('prefill_profile '))
        decode = [fields(s) for s in rows if s.startswith('decode_profile ')]
        hashes = row('forced_logit_sha256:').split()[1:]
        greedy = row('forced_greedy_ids:').split()[1:]
        assert len(decode) == steps and len(hashes) == len(greedy) == steps+1
        assert all(s['wait_calls'] == '41' for s in decode)
        assert all(int(s['expert_pread_bytes']) == (320-int(s['expert_hits']))*stride for s in decode)
        if baseline is None:
            baseline = hashes, greedy
        if pack == 'mlx-4bit':
            assert (hashes, greedy) == baseline, 'affine cache capacity changed outputs'
        reads = sum(int(s['expert_pread_bytes']) for s in decode)
        if preload:
            assert reads == 0 and summary['expert_cache_entries'] == '10240'
        print(f"{name} decode_tps={summary['decode_tok_s']} median_decode_ms={median(float(s['wall_ms']) for s in decode):.3f} "
              f"cold_ttft_s={summary['cold_ttft_s']} wall_s={wall:.3f} cache_entries={summary['expert_cache_entries']} "
              f"hit_pct={summary['expert_hit_pct_decode']} prefill_read_bytes={prefill['expert_pread_bytes']} "
              f"decode_read_bytes={reads} greedy_agreement={sum(a == b for a,b in zip(baseline[1],greedy))}/{steps+1} "
              f"swap_before=({before}) swap_after=({sysctl('vm.swapusage')})", flush=True)


if __name__ == '__main__':
    main()
