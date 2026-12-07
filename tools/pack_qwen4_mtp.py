#!/usr/bin/env python3
"""Convert only Unsloth Qwen4's layer 40 into a separate native affine pack."""
import argparse
import hashlib
import json
import math
import struct
import tempfile
from pathlib import Path

import numpy as np

SHA='397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89'
WIDTHS={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
PAGE=16384


def gguf(f):
    def read(n):
        b=f.read(n)
        if len(b)!=n:
            raise EOFError('truncated GGUF header')
        return b
    def number(n): return int.from_bytes(read(n),'little')
    def string(): return read(number(8)).decode()
    if read(4)!=b'GGUF' or number(4)!=3:
        raise ValueError('expected GGUF v3')
    nt,nm=number(8),number(8)
    meta={}
    for _ in range(nm):
        k,t=string(),number(4)
        if t==9:
            subtype,n=number(4),number(8)
            if subtype==8:
                for _ in range(n): f.seek(number(8),1)
            else: f.seek(n*WIDTHS[subtype],1)
        else:
            meta[k]=string() if t==8 else number(WIDTHS[t])
    if (meta['general.architecture'],meta['qwen4exp.nextn_predict_layers'])!=('qwen4exp',1):
        raise ValueError('expected one Qwen4 MTP block')
    tensors={}
    for _ in range(nt):
        name=string(); shape=tuple(number(8) for _ in range(number(4)))[::-1]
        tensors[name]=(shape,number(4),number(8))
    a=meta.get('general.alignment',32)
    return (f.tell()+a-1)//a*a,tensors


def bf16(x):
    u=np.asarray(x,dtype='<f4').view('<u4')
    return ((u+0x7fff+((u>>16)&1))>>16).astype('<u2')


def float_bf(x):
    return (x.astype('<u4')<<16).view('<f4')


def convert(source, target, bits):
    with source.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:
            raise ValueError('source SHA-256 mismatch')
        f.seek(0)
        base,tensors=gguf(f)
    names=sorted(k for k in tensors if k.startswith('blk.40.'))
    if len(names)!=30:
        raise ValueError('expected exactly 30 MTP tensors')
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists(): raise FileExistsError(target)
    records={}
    source_bytes=np.memmap(source,mode='r',dtype='u1')
    with tempfile.TemporaryDirectory(prefix='.mtp-',dir=target.parent) as tmp:
        root=Path(tmp)/'pack'; root.mkdir()
        with (root/'mtp.bin').open('w+b') as out:
            def allocate(n):
                off=(out.tell()+PAGE-1)//PAGE*PAGE
                out.seek(off+n); return off
            for name in names:
                shape,t,rel=tensors[name]; cols=shape[-1]; rows=math.prod(shape[:-1]); src=base+rel
                rec={'shape':shape,'source_type':t}
                if t in (0,30):
                    raw=source_bytes[src:src+rows*cols*(4 if t==0 else 2)]
                    payload=bf16(raw.view('<f4')) if t==0 else raw.view('<u2')
                    off=allocate(payload.nbytes); end=out.tell(); out.seek(off); payload.tofile(out); out.seek(end)
                    rec.update(bits=0,weight=off)
                elif t==8:
                    if cols%64: raise ValueError(f'{name}: bad group geometry')
                    groups=cols//64; bins=rows*groups
                    row_bytes=cols*bits//8
                    levels=(1<<bits)-1
                    off=allocate(rows*row_bytes); s=allocate(bins*2); b=allocate(bins*2); end=out.tell()
                    for r in range(0,rows,512):
                        n=min(512,rows-r); src0=src+r*groups*68
                        q=source_bytes[src0:src0+n*groups*68].reshape(-1,2,34)
                        x=(q[:,:,:2].copy().view('<f2').astype('f4')*q[:,:,2:].view('i1')).reshape(-1,64)
                        bias=bf16(x.min(axis=1)); intercept=float_bf(bias)
                        scale=bf16((x.max(axis=1)-intercept)/levels)
                        step=float_bf(scale)
                        # A BF16-rounded minimum may sit just above a constant group.
                        step=np.where(step>0,step,1)
                        data=np.rint((x-intercept[:,None])/step[:,None]).clip(0,levels).astype('u1')
                        if bits==4:
                            data=data[:,::2] | (data[:,1::2]<<4)
                        for where,a in ((off+r*row_bytes,data),(s+r*groups*2,scale),(b+r*groups*2,bias)):
                            out.seek(where); a.tofile(out)
                    out.seek(end)
                    rec.update(bits=bits,group_size=64,weight=off,scales=s,biases=b)
                else:
                    raise ValueError(f'{name}: unsupported GGUF type {t}')
                records[name]=rec
                print(name,shape,rec['bits'],flush=True)
            size=(out.tell()+PAGE-1)//PAGE*PAGE
            out.truncate(size)
        with (root/'mtp.bin').open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        manifest=dict(format='qwen4-mtp-affine-v1',source_sha256=SHA,sha256=digest,bytes=size,
                      shared_embedding_and_head=True,tensors=records)
        (root/'mtp.json').write_text(json.dumps(manifest,indent=2)+'\n')
        root.rename(target)
        print(f'{target}/mtp.bin {size} bytes sha256={digest}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('gguf',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--bits',type=int,choices=(4,8),default=8)
    a=p.parse_args(); convert(a.gguf,a.output,a.bits)
