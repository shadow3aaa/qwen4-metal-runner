#!/usr/bin/env python3
"""One 512-token chunk against the exact 8-token prefill reference."""
import argparse
import filecmp
import json
from pathlib import Path
import re
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--runner', default='build/qwen4-runner')
parser.add_argument('--kernels', default='build/qwen4.metallib')
args = parser.parse_args()
runner = [args.runner, '--kernels', args.kernels, '--pack', 'packed/qwen4-35b-a3b-mlx-4bit']
out = Path(tempfile.mkdtemp(prefix='prefill-test.', dir='build'))
print(out, flush=True)
text = '''Describe why the sky is blue and why sunsets can be red. A photon and a sound wave do not travel the same way.
```python
def merge_sorted(a: list[int], b: list[int]) -> list[int]:
    result = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            result.append(a[i]); i += 1
        else:
            result.append(b[j]); j += 1
    return result + a[i:] + b[j:]
```
请用中文解释傅里叶变换的用途，并给出一个直观的例子。然后写一段短文介绍夏夜的星空。
{"station":"M4","enabled":true,"samples":[3,17,5,21],"notes":{"scale":0.125,"unit":"ms"}}
Suppose three independent coins have probabilities 1/5, 1/3 and 1/2 of heads. Find the expected number of heads and show your work.
Un matin, les voyageurs quittent le port avant le lever du soleil. Résumez leurs raisons en une phrase simple.
'''
ids = list(map(int,subprocess.check_output([*runner,'--prompt',text*4,'--dump-ids']).split()[:512]))
assert len(ids)==512
prompt = out/'prompt.json'
prompt.write_text(json.dumps(ids))


def fields(line):
    return {k:float(v) for k,v in re.findall(r'(\w+)=([-+\d.eE]+)',line)}


def run(name, chunk, snapshot, restored, *extra):
    cmd = [*runner,'--prompt-ids',str(prompt),'--prefix-cache',str(snapshot),
           '--prefill-chunk',str(chunk),'--no-prefill-half','--fp32-kv','--no-prefix-expert-hints',
           '--tokens','4','--ignore-eos','--dump-generated-ids','--profile-prefill',*extra]
    res = subprocess.run(['/usr/bin/time','-l',*cmd],capture_output=True,text=True)
    (out/f'{name}.log').write_text(res.stderr)
    if res.returncode:
        raise RuntimeError(res.stderr)
    lines = res.stderr.splitlines()
    stats, = (fields(l) for l in lines if l.startswith('prefill_profile '))
    summary, = (fields(l) for l in lines if l.startswith('prompt_tokens='))
    assert f'prefix_cache_hit_tokens={restored} ' in res.stderr
    tokens, = (l.split()[1:] for l in lines if l.startswith('generated_ids:'))
    assert len(tokens)==4
    layers = [fields(l) for l in lines if l.startswith('prefill_layer ')]
    print(name, f'ttft_s={summary["ttft_s"]:.3f}', f'tokens/s={stats["tokens"]/summary["ttft_s"]:.3f}',
          *(f'{k}={v:g}' for k,v in stats.items()), flush=True)
    return tokens, stats, layers


packed, reference = out/'512.pfx', out/'8.pfx'
large, stats, layers = run('grouped',512,packed,0,'--no-prefill-read-ahead')
stride = 1900544
assert stats['tokens']==512 and stats['chunks']==1 and len(layers)==40
assert stats['wait_calls']<=85, 'grouped prefill should have at most two waits per layer plus PLE and the head'
assert stats['decode_cache_touches']==0
assert [layer['layer'] for layer in layers]==list(range(40))
assert all(x['pos']==0 and x['tokens']==512 and 1<=x['expert_reads']==x['unique_experts']<=256 for x in layers)
assert stats['expert_pread_bytes']==sum(x['expert_reads'] for x in layers)*stride<=40*256*stride
print('PASS: each active expert read once in each of 40 layers', flush=True)
small, old_stats, _ = run('reference',8,reference,0)
assert old_stats['chunks']==64
assert large==small and filecmp.cmp(packed,reference,shallow=False), 'grouping changed prompt state or continuation'
restored, _, _ = run('restore',512,packed,512)
assert large==restored
print('PASS: snapshot and greedy continuation identical; full prefix restore matches', flush=True)
