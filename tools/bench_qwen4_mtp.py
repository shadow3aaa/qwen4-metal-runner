#!/usr/bin/env python3
"""Matched greedy / MTP benchmark; run from the project root."""
import argparse
import re
import statistics as st
import subprocess as sp
from pathlib import Path

PROMPT='请用中文解释为什么天空在白天通常是蓝色的，至少写一百字，只输出正文。'
MODES=(('q8-b4',8,4,4500),('q8-b2',8,2,4500),('q8-b3',8,3,4500),
       ('plain45',0,1,4500),('q4-b4',4,4,5500),('q8-b4-55',8,4,5500),
        ('q4-b2',4,2,5500),('q4-b3',4,3,5500),('plain55',0,1,5500),('q4-b4-45',4,4,4500))
PROMPTS={'zh':PROMPT,
         'code':'Write a Python function merge_sorted(a, b) with type hints and a docstring. Return only Python code.',
         'json':'Return only a JSON array of 20 objects with keys id and enabled. Use IDs 1 to 20, all enabled.'}


def values(line):
    return {k:float(v) for k,v in re.findall(r'(\w+)=([-+\d.eE]+)',line)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--runner',default='build/qwen4-runner')
    p.add_argument('--kernels',default='build/qwen4.metallib')
    p.add_argument('--tokens',type=int,default=40)
    p.add_argument('--repeat',type=int,default=2)
    p.add_argument('--prompt',choices=PROMPTS,default='zh')
    p.add_argument('--cases',nargs='+',choices=[m[0] for m in MODES])
    a=p.parse_args()
    assert a.repeat>0 and a.tokens>=4
    a.output.mkdir()
    cases=[m for m in MODES if not a.cases or m[0] in a.cases]
    output_ids=None
    results={}
    for trial in range(a.repeat):
        for name,bits,width,mb in cases[::(-1 if trial%2 else 1)]:
            cmd=[a.runner,'--kernels',a.kernels,'--pack','packed/qwen4-35b-a3b-mlx-4bit','--prompt',PROMPTS[a.prompt],'--tokens',str(a.tokens),'--ignore-eos',
                 '--profile-decode','--dump-generated-ids','--expert-cache-mb',str(mb)]
            if bits:
                cmd+=['--mtp',f'packed/qwen4-mtp-q{bits}-affine','--mtp-draft',str(width-1)]
            stem=a.output/f'{name}.{trial+1}'
            with open(str(stem)+'.txt','w') as stdout,open(str(stem)+'.log','w') as stderr:
                result=sp.run(['/usr/bin/time','-l',*cmd],stdout=stdout,stderr=stderr)
            log=Path(str(stem)+'.log').read_text()
            if result.returncode:
                raise RuntimeError(log)
            ids,=(l.split()[1:] for l in log.splitlines() if l.startswith('generated_ids:'))
            assert len(ids)==a.tokens and (output_ids is None or ids==output_ids), f'{name}: greedy IDs differ'
            output_ids=ids
            summary,=(values(l) for l in log.splitlines() if l.startswith('prompt_tokens='))
            footprint,=(int(l.split()[0]) for l in log.splitlines() if 'peak memory footprint' in l)
            d={'tok/s':summary['decode_tok_s'],'peak_GB':footprint/1e9}
            if bits:
                rows=[values(l) for l in log.splitlines() if l.startswith('mtp_batch=')]
                assert rows and all(r['width']==width and 1<=r['k']<=width for r in rows)
                assert sum(r['k']-1 for r in rows)==summary['mtp_accepted']
                assert sum(r['pread_bytes'] for r in rows)==summary['verify_pread_bytes']
                assert all(r['pread_bytes']==1900544*r['miss_experts'] and r['verify_other_ms']>=0 for r in rows)
                assert all(r['wait_calls']==41 for r in rows)
                d.update({k:st.mean(r[k] for r in rows) for k in ('verify_ms','gpu_ms','pread_ms','verify_other_ms',
                      'io_gpu_overlap_ms','sync_bubble_ms','wait_calls','accept_commit_ms','draft_ms','miss_experts','route_union','pread_bytes')})
                d['mean_k']=st.mean(r['k'] for r in rows)
                d['single_steps']=summary['mtp_single_steps']
                d['first_verify_ms']=rows[0]['verify_ms']
                if len(rows)>1:
                    d['steady_verify_ms']=st.mean(r['verify_ms'] for r in rows[1:])
                    d['steady_bubble_ms']=st.mean(r['sync_bubble_ms'] for r in rows[1:])
                d['MB/batch']=d.pop('pread_bytes')/1e6
                d['MB/token']=summary['expert_pread_bytes']/a.tokens/1e6
                d['MB/accepted_batch_token']=summary['verify_pread_bytes']/sum(r['k'] for r in rows)/1e6
                d['accept_pct']=100*summary['mtp_accepted']/summary['mtp_guesses']
                d['accepted']=summary['mtp_accepted']; d['guesses']=summary['mtp_guesses']
                d['draft_ms/token']=d['draft_ms']/(width-1)
                d.update({f'guess{i}_accepted':sum(r['k']>i for r in rows) for i in range(1,width)})
            else:
                rows=[values(l) for l in log.splitlines() if l.startswith('decode_profile ')]
                d['MB/token']=sum(r['expert_pread_bytes'] for r in rows)/a.tokens/1e6
                assert len(rows)==a.tokens-1 and all(r['wait_calls']==41 for r in rows)
                d['gpu_ms']=st.mean(r['gpu_ms'] for r in rows)
                d['pread_ms']=st.mean(r['expert_pread_ms'] for r in rows)
                d['miss_experts']=st.mean(r['expert_pread_bytes']/1900544 for r in rows)
            results.setdefault(name,[]).append(d)
            print(f'{name} #{trial+1}: '+' '.join(f'{k}={v:.3f}' for k,v in d.items()),flush=True)
    print('Per-case medians; all runs generated identical token IDs.')
    for name,runs in results.items():
        print(name+': '+' '.join(f'{k}={st.median(r[k] for r in runs):.3f}' for k in runs[0]))


if __name__=='__main__':
    main()
