"""Version 1 of the fixed-head IID file. The codec, row order and vocabularies are shared externally."""
from pathlib import Path

import numpy as np

from adaptive_head import BUDGET, GRID, Format, Record, decode


HEAD=256
METHODS=('fixed','equal','variable')


def head_size(v):
    if not 1<=v<=2**32:
        raise ValueError('Invalid vocabulary')
    w=2 if v<=65536 else 4
    return min(HEAD,v)*(w+2),w


def allocate(vocabs,units,method,budget=BUDGET):
    """Integer largest remainders. Counts have a lower bound of one, including zero-mass rows."""
    n=len(vocabs)
    if n==0 or len(units)!=n or method not in METHODS or budget<1:
        raise ValueError('Bad inventory, budget or layout')
    sizes,widths=zip(*(head_size(v) for v in vocabs))
    mass=list(map(int,units))
    if any(t<0 or t>GRID for t in mass):
        raise ValueError('Bad residual mass')
    if method=='fixed':
        counts=[(budget-h)//w for h,w in zip(sizes,widths)]
        if min(counts)<1:
            raise ValueError('Cannot store one ID per row')
        return counts,None
    total=n*budget
    if total>2**32-1:
        raise ValueError('Offset exceeds the uint32 file format')
    start=4*(n+1)
    spare=total-start-sum(sizes)-sum(widths)
    if spare<0:
        raise ValueError('Offset table and one ID per row exceed budget')
    weights=[1]*n if method=='equal' or sum(mass)==0 else mass
    per_unit=sum(t*w for t,w in zip(weights,widths))
    # With common widths, round in units of available complete IDs, dropping incomplete padding bytes first.
    if len(set(widths))==1:
        pool=spare//widths[0]
        qr=[divmod(pool*t,sum(weights)) for t in weights]
    else:
        # The shared vocabulary inventory may contain both ID widths. Allocate in integer byte cost.
        qr=[divmod(spare*t,per_unit) for t in weights]
    counts=[1+q for q,_ in qr]
    left=spare-sum((l-1)*w for l,w in zip(counts,widths))
    order=sorted(range(n),key=lambda i:(-qr[i][1],i))
    for i in order:
        if widths[i]<=left:
            counts[i]+=1
            left-=widths[i]
    if left>=min(widths):
        # A skipped wide ID can leave enough bytes for another narrow one.
        i=next(i for i in order if widths[i]==min(widths))
        k,left=divmod(left,widths[i])
        counts[i]+=k
    offsets=[start]
    for h,w,l in zip(sizes,widths,counts):
        offsets.append(offsets[-1]+h+w*l)
    if total-offsets[-1]!=left:
        raise ArithmeticError('Inventory byte arithmetic mismatch')
    return counts,offsets


def head_bytes(writer):
    return writer.ids.tobytes()+writer.head.tobytes()


def unpack_row(raw,vocab):
    h,w=head_size(vocab)
    if len(raw)-h<w or (len(raw)-h)%w:
        raise ValueError('Corrupt variable row length')
    k=min(HEAD,vocab)
    dt='<u2' if w==2 else '<u4'
    ids=np.frombuffer(raw,dtype=dt,count=k)
    head=np.frombuffer(raw,dtype='<f2',count=k,offset=w*k).astype(float)
    samples=np.frombuffer(raw,dtype=dt,offset=h)
    if (np.any(ids>=vocab) or np.any(samples>=vocab) or len(np.unique(ids))!=k or
            not np.isfinite(head).all() or np.any((head<0)|(head>1))):
        raise ValueError('Invalid head or token IDs')
    units=sum(map(int,head*GRID))
    if units>GRID:
        raise ValueError('Head exceeds unit mass')
    return Record(ids,head,samples,(GRID-units)/GRID,vocab)


class Reader:
    def __init__(self,path,vocabs,method):
        self.vocabs=vocabs
        self.method=method
        self.n=len(vocabs)
        if method not in METHODS or self.n==0:
            raise ValueError('Unknown file descriptor')
        self.file=Path(path).open('rb')
        try:
            if self.file.seek(0,2)!=BUDGET*self.n:
                raise ValueError('File size does not match shared row inventory')
            if method=='fixed':
                self.offsets=None
                return
            self.file.seek(0)
            nbytes=4*(self.n+1)
            self.offsets=np.frombuffer(self.file.read(nbytes),dtype='<u4').astype(np.int64)
            if (len(self.offsets)!=self.n+1 or self.offsets[0]!=nbytes or
                    self.offsets[-1]>BUDGET*self.n or np.any(np.diff(self.offsets)<=0)):
                raise ValueError('Invalid offset directory')
            for i,v in enumerate(vocabs):
                h,w=head_size(v)
                size=self.offsets[i+1]-self.offsets[i]-h
                if size<w or size%w:
                    raise ValueError('Invalid row boundary')
            self.file.seek(int(self.offsets[-1]))
            pad=self.file.read()
            if len(pad)>=min(head_size(v)[1] for v in vocabs) or any(pad):
                raise ValueError('Noncanonical file padding')
        except BaseException:
            self.file.close()
            raise

    def read(self,index):
        if not 0<=index<self.n:
            raise IndexError(index)
        v=self.vocabs[index]
        if self.method=='fixed':
            self.file.seek(index*BUDGET)
            raw=self.file.read(BUDGET)
            h,w=head_size(v)
            pad=(len(raw)-h)%w
            if pad and any(raw[-pad:]):
                raise ValueError('Nonzero fixed-record padding')
            return decode(raw,Format(v,fixed_k=min(HEAD,v)))
        start,end=self.offsets[index:index+2]
        self.file.seek(int(start))
        return unpack_row(self.file.read(int(end-start)),v)

    def close(self):
        self.file.close()
