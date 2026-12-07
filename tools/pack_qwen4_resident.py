#!/usr/bin/env python3
"""Build a resident variant: exact on-demand embedding and optional affine Q4 head."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from pack_qwen4 import PAGE, COPY_CHUNK, align, read_at, require


def expand(raw):
    return (raw.astype(np.uint32) << 16).view(np.float32)


def bf16(x):
    v=x.view(np.uint32)
    return ((v + 0x7fff + ((v >> 16) & 1)) >> 16).astype('<u2')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--head-bits', type=int, default=4, choices=(4, 8))
    a=p.parse_args()
    source, output=a.source.resolve(), a.output.absolute()
    require(not (output.exists() or output.is_symlink()), 'output already exists')
    layout=json.loads((source/'layout.json').read_bytes())
    resident=layout['resident']; t=resident['tensors']; emb='model.embed_tokens.'; head='lm_head.'
    require('embedding' not in layout and t[head+'weight']['quantization']['bits']==8, 'expected original 8-bit resident')
    with (source/'resident.bin').open('rb') as src:
        require(src.seek(0, os.SEEK_END)==resident['size'], 'wrong resident file size')
        fd=src.fileno()
        # The old image size is a conservative upper bound for both new payloads.
        require(shutil.disk_usage(output.parent).free > resident['size'] + (2 << 30), 'not enough disk headroom')
        with tempfile.TemporaryDirectory(prefix=f'.{output.name}-',dir=output.parent) as temp:
            bundle=Path(temp)/'bundle'; bundle.mkdir()
            for name in ('experts.bin','engram.bin'):
                os.link(source/name,bundle/name)
            def copy(f, desc):
                original=desc['offset']; dest=align(f.tell(),64)
                f.seek(dest)
                for off in range(0,desc['nbytes'],COPY_CHUNK):
                    f.write(read_at(fd, original+off, min(COPY_CHUNK,desc['nbytes']-off)))
                return dict(desc,offset=dest)

            with (bundle/'embedding.bin').open('xb') as f:
                rows,width=248320,2048
                row_sizes=(width,width//32,width//32)
                parts=[t.pop(emb+field) for field in ('weight','scales','biases')]
                require(all(d['nbytes']==rows*n for d,n in zip(parts,row_sizes)), 'wrong embedding size')
                for first in range(0,rows,1024):
                    count=min(1024,rows-first)
                    batch=np.empty((count,sum(row_sizes)),dtype=np.uint8)
                    at=0
                    for d,n in zip(parts,row_sizes):
                        batch[:,at:at+n]=np.frombuffer(read_at(fd,d['offset']+first*n,count*n),'u1').reshape(count,n)
                        at+=n
                    f.write(batch.tobytes())
                layout['embedding']=dict(file='embedding.bin',size=f.tell(),stride=sum(row_sizes),format='affine8-g64-row-v1')
            source_head=[t[head+field] for field in ('weight','scales','biases')]
            with (bundle/'resident.bin').open('xb') as f:
                if a.head_bits==4:
                    for field in ('weight','scales','biases'):
                        t.pop(head+field)
                for name,desc in sorted(t.items()):
                    t[name]=copy(f,desc)
                if a.head_bits==4:
                    rows,cols=248320,2048
                    require(source_head[0]['shape']==[rows,cols//4], 'wrong 8-bit head shape')
                    offsets=[align(f.tell(),64)]
                    offsets += [offsets[0]+rows*cols//2, offsets[0]+rows*cols//2+rows*cols//32]
                    error=energy=0.
                    for first in range(0,rows,256):
                        n=min(256,rows-first); groups=n*cols//64
                        codes=np.frombuffer(read_at(fd,source_head[0]['offset']+first*cols,n*cols),'u1').reshape(groups,64)
                        s,b=[expand(np.frombuffer(read_at(fd,d['offset']+first*cols//32,groups*2),'<u2'))[:,None] for d in source_head[1:]]
                        values=codes.astype(np.float32)*s+b
                        lo=bf16(np.min(values,axis=1,keepdims=True)); bias=expand(lo)
                        stored=bf16((np.max(values,axis=1,keepdims=True)-bias)/15); scale=expand(stored)
                        q=np.clip(np.rint((values-bias)/np.where(scale>0,scale,1)),0,15).astype(np.uint8)
                        error+=float(np.sum((values-(q*scale+bias))**2,dtype=np.float64))
                        energy+=float(np.sum(values**2,dtype=np.float64))
                        payload=((q[:,::2] | (q[:,1::2]<<4)).tobytes(),stored.tobytes(),lo.tobytes())
                        for offset,span,raw in zip(offsets,(cols//2,cols//32,cols//32),payload):
                            f.seek(offset+first*span); f.write(raw)
                    for i,(field,width) in enumerate(zip(('weight','scales','biases'),(cols//8,cols//64,cols//64))):
                        t[head+field]=dict(offset=offsets[i],nbytes=rows*width*(4 if i==0 else 2),dtype='BF16' if i else 'U32',shape=[rows,width])
                    t[head+'weight']['quantization']=dict(bits=4,mode='affine',group_size=64)
                    print(f'head weight relative RMSE: {np.sqrt(error/energy):.6f}')
                size=align(f.tell(),PAGE); f.truncate(size)
            print(f"resident bytes: {resident['size']:,} -> {size:,}; embedding pread file: {layout['embedding']['size']:,}")
            resident['size']=size
            (bundle/'layout.json').write_text(json.dumps(layout,indent=2,sort_keys=True)+'\n')
            require(not (output.exists() or output.is_symlink()), 'output appeared during pack')
            bundle.rename(output)


if __name__=='__main__':
    main()
