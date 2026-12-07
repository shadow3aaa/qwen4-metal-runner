#!/usr/bin/env python3
"""Sequential, same-context Mac measurements for compact decode changes."""
import json
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
from time import monotonic


def fields(line):
    return {k:float(v) for k,v in re.findall(r'(\w+)=([\d.eE+-]+)',line)}


def main():
    runner,kernels,prompts,forceds,out=map(Path,sys.argv[1:])
    out.mkdir()
    common=[str(runner),'--kernels',str(kernels),'--expert-cache-mb','5500','--context','4096',
            '--expert-io-workers','4','--no-split-expert-io']
    q2='packed/qwen4-35b-a3b-sym-q2'; q3='packed/qwen4-35b-a3b-sym-q3'
    slim='packed/qwen4-35b-a3b-sym-q2-resident4'; draft='packed/qwen4-mtp-q4-affine'

    def run(tag, pack, prompt, steps, *extra):
        cmd=[*common,'--pack',pack,'--prompt-ids',str(prompts/f'{prompt}.json'),
             '--tokens',str(steps+1),'--ignore-eos','--dump-generated-ids','--profile-decode',*extra]
        t=monotonic(); r=sp.run(['/usr/bin/time','-l',*cmd],capture_output=True,encoding='utf-8',errors='replace')
        wall=monotonic()-t
        (out/f'{tag}.log').write_text(r.stderr); r.check_returncode()
        rows=r.stderr.splitlines(); row=lambda k:next(s for s in rows if s.startswith(k))
        stats=fields(row('prompt_tokens=')); prof=[fields(s) for s in rows if s.startswith(('decode_profile ','mtp_batch='))]
        assert prof and all(m['wait_calls']==41 for m in prof)
        ids=row('generated_ids:').split()[1:]; assert len(ids)==steps+1
        rss=int(next(s.split()[0] for s in rows if 'peak memory footprint' in s))
        read=sum(x['expert_pread_bytes'] for x in prof) if '--mtp' not in extra else stats['expert_pread_bytes']
        head=median(p['gpu_tail_with_last_moe_ms'] for p in prof) if '--mtp' not in extra else 0
        exposed=sum(p.get('expert_pread_ms',p.get('pread_ms',0))-p.get('expert_gpu_overlap_ms',p.get('io_gpu_overlap_ms',0)) for p in prof)
        print(f"{tag} tps={stats['decode_tok_s']:.3f} ttft_s={stats['cold_ttft_s']:.3f} wall_s={wall:.3f} "
              f"peak_bytes={rss} read_bytes={int(read)} exposed_ms_per_token={exposed/steps:.2f} tail_gpu_ms={head:.2f} "
              f"accept={int(stats.get('mtp_accepted',0))}/{int(stats.get('mtp_guesses',0))}",flush=True)
        return ids, next((s for s in rows if s.startswith('forced_logit_sha256:')),None)

    for mode,pack in [('q2',q2),('q3',q3)]:
        ref=run(mode+'-plain',pack,'code_merge',40)
        for n in ('2','3'):
            for label,flags in [('multi',()),('serial',('--serial-expert-verify',))] if n=='3' else [('multi',())]:
                assert run(f'{mode}-draft{n}-{label}',pack,'code_merge',40,'--mtp',draft,'--mtp-draft',n,*flags)[0]==ref[0], 'MTP changed greedy output'

    for prompt in ('code_merge','json_receipt'):
        forced=forceds/f'{prompt}-forced.json'; n=len(json.loads(forced.read_text()))
        f=('--forced-decode-ids',str(forced))
        ref=run(prompt+'-io4',q2,prompt,n,*f)
        for label, extra in [('io8',('--expert-io-workers','8')),('split8',('--expert-io-workers','8','--split-expert-io'))]:
            assert run(prompt+'-'+label,q2,prompt,n,*f,*extra)==ref, 'IO policy changed forced logits'
        run(prompt+'-resident4',slim,prompt,n,*f)
    print('PASS: MTP greedy and expert I/O forced hashes match',flush=True)

    names=['code_merge','json_receipt','code_merge','zh_constraints','json_receipt']
    inputs=[(prompts/f'{name}.json').read_text() for name in names]
    a=[*common,'--pack',q2,'--repl','--tokens','33','--ignore-eos']
    r=sp.run(a,input='\n'.join(inputs)+'\n',capture_output=True,encoding='utf-8',errors='replace',check=True)
    warm=[json.loads(line) for line in r.stdout.splitlines()]
    assert len(warm)==len(names)
    for i,(name,request,got) in enumerate(zip(names,inputs,warm)):
        cold=json.loads(sp.run(a,input=request+'\n',capture_output=True,text=True,check=True,encoding='utf-8').stdout)
        assert got['ids']==cold['ids'] and got['prefill_read_bytes']==cold['prefill_read_bytes']
        assert cold['cache_entries_before']==0
        if i:
            assert got['cache_entries_before']==warm[i-1]['cache_entries_after']
        print(f"repl {i+1} {name} entries_before={got['cache_entries_before']} "
              f"cold_read_bytes={cold['decode_read_bytes']} warm_read_bytes={got['decode_read_bytes']} "
              f"cold_tps={cold['decode_tok_s']:.3f} warm_tps={got['decode_tok_s']:.3f}",flush=True)
    print('PASS: REPL tokens match fresh processes across different prompts',flush=True)


if __name__=='__main__':
    main()
