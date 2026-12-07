#!/usr/bin/env python3
"""Compare cold and persistent profiles. Each process receives the same workload."""
import argparse
import json
from pathlib import Path
import re
from statistics import median
import subprocess
from time import monotonic


PACKS = {q: f'packed/qwen4-35b-a3b-sym-q{q}' for q in (2, 3)}
DRAFT = 'packed/qwen4-mtp-q4-affine'
SPLIT = ('--expert-io-workers', '8', '--split-expert-io')
PROMPTS = ('code_merge', 'json_receipt')


def metrics(line):
    return {k:float(v) for k,v in re.findall(r'(\w+)=([\d.eE+-]+)', line)}


def report(rows):
    keys=('decode_tok_s','ttft_s','wall_s','decode_read_bytes','peak_bytes')
    return ' '.join(f'{k}={median(r[k] for r in rows):.3f}' for k in keys)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('cold','repl'))
    for arg in ('runner','kernels','prompts','forced','out'):
        p.add_argument(arg,type=Path)
    p.add_argument('--rounds',type=int,default=3)
    a=p.parse_args()
    if a.rounds < 1:
        p.error('rounds must be positive')
    a.out.mkdir()
    prefix=['/usr/bin/time','-l',str(a.runner),'--kernels',str(a.kernels),
            '--tokens','97','--ignore-eos','--context','4096','--expert-cache-mb','5500']
    cold=a.phase=='cold'
    help_text=subprocess.check_output([str(a.runner),'--help'],text=True) if cold else ''
    cases=[(q,split) for q in (3,2) for split in (False,True)] # cold: split, REPL: MTP
    allrows={}; equal={}
    # Reverse and rotate the case order across rounds to reduce cache/thermal order bias.
    for trial in range(a.rounds):
        order=cases[trial%len(cases):]+cases[:trial%len(cases)]
        if trial%2: order.reverse()
        for q,variant in order:
            label=f'q{q}-'+(('split8' if variant else 'io4') if cold else ('mtp2' if variant else 'plain'))
            for name in PROMPTS if cold else ('sequence',):
                cmd=[*prefix,'--pack',PACKS[q]]
                if cold:
                    # Explicitly pin the baseline even after the runner's default changes.
                    flags=list(SPLIT) if variant else ['--expert-io-workers','4']
                    if not variant and '--no-split-expert-io' in help_text:
                        flags.append('--no-split-expert-io')
                    cmd += [*flags,'--prompt-ids',str(a.prompts/f'{name}.json'),
                            '--forced-decode-ids',str(a.forced/f'{name}-forced.json'),'--profile-decode','--dump-generated-ids']
                    payload=None
                else:
                    seq=('code_merge','json_receipt','json_receipt')
                    payload='\n'.join((a.prompts/f'{n}.json').read_text() for n in seq)+'\n'
                    cmd += [*SPLIT,'--repl']
                    if variant: cmd += ['--mtp',DRAFT,'--mtp-draft','2']
                started=monotonic()
                r=subprocess.run(cmd,input=payload,capture_output=True,encoding='utf-8',errors='replace')
                wall=monotonic()-started
                stem=a.out/f'{trial+1}-{label}-{name}'
                stem.with_suffix('.log').write_text(r.stderr,encoding='utf-8')
                r.check_returncode()
                peak=int(next(l.split()[0] for l in r.stderr.splitlines() if 'peak memory footprint' in l))
                if cold:
                    lines=r.stderr.splitlines()
                    row=lambda k: next(l for l in lines if l.startswith(k))
                    rows=[metrics(l) for l in lines if l.startswith('decode_profile ')]
                    assert len(rows)==96 and all(x['wait_calls']==41 for x in rows)
                    expected=tuple(row(k) for k in ('generated_ids:', 'forced_greedy_ids:', 'forced_logit_sha256:'))
                    summary=metrics(row('prompt_tokens='))
                    checks=(expected,tuple((x['expert_hits'],x['expert_pread_bytes']) for x in rows))
                    assert checks==equal.setdefault((q,name),checks),'cold I/O policy altered logits or reads'
                    samples=[(name,dict(decode_tok_s=summary['decode_tok_s'], ttft_s=summary['cold_ttft_s'],wall_s=wall,
                                        decode_read_bytes=sum(x['expert_pread_bytes'] for x in rows), peak_bytes=peak,
                                        p95_ms=sorted(x['wall_ms'] for x in rows)[91]))]
                else:
                    stem.with_suffix('.jsonl').write_text(r.stdout,encoding='utf-8')
                    rows=[json.loads(line) for line in r.stdout.splitlines()]
                    assert len(rows)==3 and all(len(x['ids'])==97 for x in rows)
                    assert rows[0]['cache_entries_before']==0
                    assert all(cur['cache_entries_before']==prev['cache_entries_after'] for prev,cur in zip(rows,rows[1:]))
                    for j,row in enumerate(rows):
                        assert row['ids']==equal.setdefault((q,j),row['ids']),'MTP or request reset changed greedy IDs'
                        row.update(wall_s=row['total_s'],peak_bytes=peak)
                    assert rows[1]['ids']==rows[2]['ids']
                    if variant: assert all(x['mtp_batches']>0 for x in rows)
                    samples=list(zip(('first','cross','repeat'),rows))
                for tag,sample in samples:
                    allrows.setdefault((label,tag),[]).append(sample)
                    print(f'{trial+1} {label} {tag} {report([sample])}',flush=True)
    for (label,tag),rows in sorted(allrows.items()):
        print(f'MEDIAN {label} {tag} {report(rows)}'+
              (f" p95_ms={median(r['p95_ms'] for r in rows):.3f}" if cold else
               f" accepted={sum(r['mtp_accepted'] for r in rows)}/{sum(r['mtp_guesses'] for r in rows)}"),flush=True)


if __name__=='__main__':
    main()
