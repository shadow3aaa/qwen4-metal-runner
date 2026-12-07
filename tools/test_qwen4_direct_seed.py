#!/usr/bin/env python3
"""Verify zero-copy expert admission on the final grouped Prefill chunk."""
from pathlib import Path
import re
import subprocess
import sys


def fields(line):
    return dict(re.findall(r'(\w+)=([\d.eE+-]+)', line))


def main():
    runner,kernels,prompt,forced,out=map(Path,sys.argv[1:])
    out.mkdir()
    common=[str(runner),'--kernels',str(kernels),'--pack','packed/qwen4-35b-a3b-sym-q2',
            '--prompt-ids',str(prompt),'--forced-decode-ids',str(forced),'--tokens','17','--ignore-eos',
            '--profile-prefill','--profile-decode','--dump-generated-ids']
    cases={'auto':(), 'sparse':('--no-prefill-read-ahead',), 'copy':('--prefill-seed',),
           'sparse-copy':('--prefill-seed','--no-prefill-read-ahead'),
           'direct':('--prefill-seed-direct',), 'sparse-direct':('--prefill-seed-direct','--no-prefill-read-ahead')}
    reference=None; stats={}
    for mode,flags in cases.items():
        r=subprocess.run([*common,*flags],capture_output=True,encoding='utf-8',errors='replace')
        (out/f'{mode}.log').write_text(r.stderr); r.check_returncode()
        rows=r.stderr.splitlines()
        row=lambda k:next(s for s in rows if s.startswith(k))
        state=tuple(row(k) for k in ('generated_ids:', 'forced_greedy_ids:', 'forced_logit_sha256:'))
        if reference is None: reference=state
        assert state==reference
        prefill=fields(row('prefill_profile ')); summary=fields(row('prompt_tokens='))
        steps=[fields(s) for s in rows if s.startswith('decode_profile ')]
        assert len(steps)==16 and all(s['wait_calls']=='41' for s in steps)
        assert prefill['decode_cache_touches']=='0' and prefill['decode_cache_entries_before']=='0'
        assert prefill['decode_cache_entries_after']==prefill['seed_entries']
        read=sum(int(s['expert_pread_bytes']) for s in steps)
        stats[mode]=(prefill,read,[s['expert_hits'] for s in steps])
        print(f"{mode} prefill_bytes={prefill['expert_pread_bytes']} syscalls={prefill['pread_calls']} "
              f"direct={prefill['seed_direct_entries']} copied={prefill['seed_copy_bytes']} seed_s={prefill['seed_s']} "
              f"ttft_s={summary['cold_ttft_s']} first_hits={steps[0]['expert_hits']}/320 "
              f"read16_bytes={read} decode_tps={summary['decode_tok_s']}",flush=True)
    for mode in ('direct','sparse-direct'):
        prefill,read,hits=stats[mode]
        assert int(prefill['seed_direct_entries'])>0 and prefill['seed_copy_bytes']=='0'
        assert (read,hits)==stats['copy'][1:]
    assert int(stats['direct'][0]['expert_pread_bytes'])<=int(stats['auto'][0]['expert_pread_bytes'])
    assert stats['sparse-direct'][0]['expert_pread_bytes']==stats['sparse'][0]['expert_pread_bytes']
    print('PASS: identical logits and 41 waits; zero copy, no extra disk bytes, same Decode hits as memcpy seed')


if __name__=='__main__':
    main()
