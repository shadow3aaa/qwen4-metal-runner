#!/usr/bin/env python3
"""Small greedy smoke tests for the compact expert packs; no generated code is run."""
import json
from pathlib import Path
import re
import subprocess
import sys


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
    runner, kernels, prompts, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=False)
    for mode in ('mlx-4bit', 'sym-q3', 'sym-q2'):
        pack = Path('packed')/f'qwen4-35b-a3b-{mode}'
        for task, limit, score in (('json_receipt', 80, receipt), ('zh_constraints', 80, notice),
                                   ('early_key', 20, lambda s: s.strip() == 'TULIP-402')):
            cmd = [str(runner), '--kernels', str(kernels), '--pack', str(pack), '--expert-cache-mb', '5500',
                   '--prompt-ids', str(prompts/f'{task}.json'), '--tokens', str(limit), '--profile-prefill']
            r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
            prefix = out/f'{mode}.{task}'
            prefix.with_name(prefix.name+'.log').write_text(r.stderr, encoding='utf-8')
            prefix.with_name(prefix.name+'.txt').write_text(r.stdout, encoding='utf-8')
            r.check_returncode()
            try:
                result = 'PASS' if score(r.stdout) else 'FAIL'
            except (ValueError, KeyError, TypeError):
                result = 'FAIL'
            summary = next(s for s in r.stderr.splitlines() if s.startswith('prompt_tokens='))
            fields = dict(re.findall(r'(\w+)=([\d.eE+-]+)', summary))
            print(f"{mode} {task} {result} generated={fields['generated']} decode_tps={fields['decode_tok_s']} "
                  f"ttft_s={fields['cold_ttft_s']}", flush=True)


if __name__ == '__main__':
    main()
