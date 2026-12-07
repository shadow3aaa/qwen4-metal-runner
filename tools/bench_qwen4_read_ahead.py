#!/usr/bin/env python3
"""A/B 512-token prefill, with userspace pread and physical disk samples."""
import argparse
import filecmp
import json
from pathlib import Path
import re
import statistics as st
import subprocess as sp
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('prompt', type=Path, help='JSON array of exactly 512 prompt token IDs')
p.add_argument('--runner', default='build/qwen4-runner')
p.add_argument('--kernels', default='build/qwen4.metallib')
p.add_argument('--disk', default='disk0')
p.add_argument('--repeat', type=int, default=2)
a = p.parse_args()
assert len(json.loads(a.prompt.read_text()))==512 and a.repeat>=1
out = Path(tempfile.mkdtemp(prefix='read-ahead-bench.',dir='build'))
print(out,flush=True)
stride = 1900544
layer_bytes = 256*stride


def fields(line):
    return {k:float(v) for k,v in re.findall(r'(\w+)=([-+\d.eE]+)',line)}


def run(mode, trial):
    prefix = out/f'{mode}.{trial}'
    snapshot = Path(str(prefix)+'.pfx')
    extra = ['--no-prefill-read-ahead'] if mode=='sparse' else []
    cmd = [a.runner,'--kernels',a.kernels,'--pack','packed/qwen4-35b-a3b-mlx-4bit','--prompt-ids',str(a.prompt),'--prefix-cache',str(snapshot),
           '--tokens','4','--ignore-eos','--dump-generated-ids','--profile-prefill',*extra]
    disk = Path(str(prefix)+'.disk.log')
    swap_before = sp.check_output(['/usr/sbin/sysctl','vm.swapusage'],text=True).strip()
    with disk.open('w') as f:
        monitor = sp.Popen(['/usr/sbin/iostat','-d','-w','1',a.disk],stdout=f,stderr=sp.STDOUT)
        try:
            res = sp.run(['/usr/bin/time','-l',*cmd],capture_output=True,text=True)
        finally:
            monitor.terminate()
            monitor.wait()
    swap_after = sp.check_output(['/usr/sbin/sysctl','vm.swapusage'],text=True).strip()
    Path(str(prefix)+'.log').write_text(res.stderr+'\n'+swap_before+'\n'+swap_after+'\n')
    if res.returncode:
        raise RuntimeError(res.stderr)
    lines = res.stderr.splitlines()
    stats, = (fields(l) for l in lines if l.startswith('prefill_profile '))
    summary, = (fields(l) for l in lines if l.startswith('prompt_tokens='))
    tokens, = (l.split()[1:] for l in lines if l.startswith('generated_ids:'))
    detailed = [fields(l) for l in lines if l.startswith('prefill_read_ahead ')]
    layers = [fields(l) for l in lines if l.startswith('prefill_layer ')]
    assert len(tokens)==4 and stats['tokens']==512 and len(layers)==40
    assert [l['layer'] for l in layers]==list(range(40))
    assert stats['expert_pread_bytes']==sum(l['expert_reads'] for l in layers)*stride
    if mode=='ahead':
        assert len(detailed)==40 and [l['layer'] for l in detailed]==list(range(40))
        assert all(l['bytes']==layer_bytes and l['read_s']>0 for l in detailed)
        assert all(l['expert_reads']==256 and l['unique_experts']<=256 for l in layers)
        assert stats['read_extents']==40 and stats['prefetched_layers']==40
        assert stats['max_pread_request_bytes']==layer_bytes and stats['prefetch_gpu_overlap_s']>0
    else:
        assert not detailed and all(l['expert_reads']==l['unique_experts'] for l in layers)
    # iostat's first numeric row is the average since boot; remaining rows are 1 s windows.
    samples = [float(m[1]) for m in re.finditer(r'^\s*\d+(?:\.\d+)?\s+\d+\s+(\d+(?:\.\d+)?)\s*$',disk.read_text(),re.M)][1:]
    samples = samples[:int(summary['cold_ttft_s'])]
    footprint, = (int(l.split()[0]) for l in lines if 'peak memory footprint' in l)
    d = dict(ttft_s=summary['ttft_s'], tok_s=512/summary['ttft_s'], expert_GB=stats['expert_pread_bytes']/1e9,
             active_read_GB_s=stats['expert_pread_bytes']/stats['stream_read_s']/1e9,
             gpu_s=stats['gpu_s'], gpu_overlap_s=stats['prefetch_gpu_overlap_s'], read_gate_s=stats['prefetch_gate_wait_s'],
             extents=int(stats['read_extents']), calls=int(stats['pread_calls']),
             max_call_MB=stats['max_pread_request_bytes']/1e6,max_return_MB=stats['max_pread_return_bytes']/1e6,
             iostat_peak_MB_s=max(samples,default=0), iostat_median_MB_s=st.median(samples) if samples else 0,
             footprint_GB=footprint/1e9)
    if detailed:
        rates = sorted(layer_bytes/l['read_s']/1e9 for l in detailed)
        d.update(layer_min_GB_s=rates[0],layer_median_GB_s=st.median(rates),layer_max_GB_s=rates[-1],
                 layers_in_target=sum(2.8<=x<=3.2 for x in rates))
    print(mode,trial,*(f'{k}={v:.4g}' for k,v in d.items()),flush=True)
    return tokens,snapshot,d


reference = None
runs = {'sparse':[], 'ahead':[]}
for i in range(a.repeat):
    for mode in tuple(runs)[::(-1 if i%2 else 1)]:
        ids,snapshot,result = run(mode,i+1)
        if reference is None:
            reference = ids,snapshot
        else:
            assert ids==reference[0] and filecmp.cmp(snapshot,reference[1],shallow=False), 'prefetch changed model state'
        runs[mode].append(result)
for mode, rows in runs.items():
    print(mode,'medians',*(f'{k}={st.median(r[k] for r in rows):.4g}' for k in rows[0]),flush=True)
print('PASS: identical serialized state and greedy continuation',flush=True)
