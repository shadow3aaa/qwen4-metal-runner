#!/usr/bin/env python3
"""Small greedy smoke tests for the compact expert packs; no generated code is run."""
import argparse
import json
from pathlib import Path
import re
import subprocess


def receipt(text):
    actual = json.loads(text)
    return (actual == dict(customer='Mei Lin', total_cents=1300, paid=False,
                           tags=['office', 'reimbursement'])
            and type(actual['paid']) is bool and type(actual['total_cents']) is int)


def notice(text):
    lines = text.strip().splitlines()
    return (len(lines) == 2 and lines[0].startswith('关闭：') and lines[1].startswith('恢复：')
            and all(s in lines[0] for s in ('南门', '周五', '18:30'))
            and all(s in lines[1] for s in ('周六', '09:00', '北门')))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('runner','kernels','prompts','out'):
        p.add_argument(arg,type=Path)
    p.add_argument('--compact-only',action='store_true')
    p.add_argument('--split-io',action='store_true')
    p.add_argument('--repl-mtp',action='store_true',help='also score warm REPL requests with draft width two')
    args=p.parse_args()
    runner,kernels,prompts,out=(args.runner,args.kernels,args.prompts,args.out)
    out.mkdir(exist_ok=False)
    cases=(('json_receipt',80,receipt),('zh_constraints',80,notice),('early_key',20,lambda s:s.strip()=='TULIP-402'))
    io=['--expert-io-workers','8','--split-expert-io'] if args.split_io else []

    def report(mode,task,score,text,fields):
        try:
            result='PASS' if score(text) else 'FAIL'
        except (ValueError,KeyError,TypeError):
            result='FAIL'
        print(f"{mode} {task} {result} generated={fields['generated']} decode_tps={fields['decode_tok_s']} "
              f"ttft_s={fields['cold_ttft_s']}",flush=True)

    for mode in ('sym-q3','sym-q2') if args.compact_only else ('mlx-4bit','sym-q3','sym-q2'):
        pack = Path('packed')/f'qwen4-35b-a3b-{mode}'
        base=[str(runner),'--kernels',str(kernels),'--pack',str(pack),'--expert-cache-mb','5500',*io]
        for task, limit, score in cases:
            cmd = [*base,
                   '--prompt-ids', str(prompts/f'{task}.json'), '--tokens', str(limit), '--profile-prefill']
            r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
            prefix = out/f'{mode}.{task}'
            prefix.with_name(prefix.name+'.log').write_text(r.stderr, encoding='utf-8')
            prefix.with_name(prefix.name+'.txt').write_text(r.stdout, encoding='utf-8')
            r.check_returncode()
            summary = next(s for s in r.stderr.splitlines() if s.startswith('prompt_tokens='))
            fields = dict(re.findall(r'(\w+)=([\d.eE+-]+)', summary))
            report(mode,task,score,r.stdout,fields)
        if args.repl_mtp:
            # Start with a different prompt to make all measured requests warm.
            data=[(prompts/f'{name}.json').read_text() for name in ('code_merge',*(name for name,_,_ in cases))]
            inp='\n'.join(data)+'\n'
            greedy=[]
            for label,flags in [('repl',[]),('repl-mtp2',['--mtp','packed/qwen4-mtp-q4-affine','--mtp-draft','2'])]:
                # Keep the 80-token cap identical across both REPL variants.
                cmd=[*base,'--repl','--context','8192','--tokens','80',*flags]
                r=subprocess.run(cmd,input=inp,capture_output=True,encoding='utf-8',errors='replace')
                stem=out/f'{mode}.{label}'
                stem.with_name(stem.name+'.log').write_text(r.stderr,encoding='utf-8')
                stem.with_name(stem.name+'.jsonl').write_text(r.stdout,encoding='utf-8')
                r.check_returncode()
                rows=[json.loads(line) for line in r.stdout.splitlines()][1:]
                assert len(rows)==len(cases)
                current=[row['ids'] for row in rows]
                if label=='repl': greedy=current
                else: assert greedy==current,'REPL MTP changed greedy output on quality prompts'
                for (task,_,score),row in zip(cases,rows):
                    report(f'{mode}-{label}',task,score,row['text'],dict(generated=len(row['ids']),
                           decode_tok_s=row['decode_tok_s'],cold_ttft_s=row['ttft_s']))


if __name__ == '__main__':
    main()
