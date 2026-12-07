"""Build exploratory document-level response tables or issue real progressive-byte queries."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from native_intervals import WIDTHS,weight_table,bound
from market_score import certified_softmax
from panel_io import WIRE,UNIT_BITS,digest
from progressive import unpack_part
from panel_reader import load_public,prefix_rows

S=1<<40

def uptick(x):
    p,q=float(x).as_integer_ratio()
    return -((-p*S)//q)


class Context:
    def __init__(self,meta_path,candidates,packets,sealed,corpus):
        meta,m,zs,self.hashes=load_public(meta_path,candidates,packets)
        p=json.loads(sealed.read_bytes())
        self.sealed_sha=digest(sealed)
        self.choice=p['cells'][corpus]['initial']
        if self.choice not in zs:raise ValueError('Unknown sealed incumbent')
        self.rivals=sorted(set(zs)-{self.choice})
        self.cell=m['cells'][corpus];self.v=m['vocab'];self.key=m['meta_sha256']
        self.inds=self.cell['absolute_rows'];self.n=len(self.inds);self.zs=zs;self.path=packets/self.cell['progressive_file']
        self.docs=sorted({meta['rows'][i]['id'] for i in self.inds});self.by_doc=[]
        for doc in self.docs:
            rr=[j for j,i in enumerate(self.inds) if meta['rows'][i]['id']==doc]
            if len(rr)!=4 or rr!=list(range(rr[0],rr[0]+4)):raise ValueError('A document must have four consecutive cached rows')
            self.by_doc.append(rr)
        self.part={}
        for n,z in zs.items():
            self.part[n]={i:certified_softmax(z[i])[2] for i in self.inds}
        if max(self.v, max(len(x) for x in self.zs.values()))>=1<<24:raise ValueError('Unsupported dimensions')

    def row_ticks(self,j,header,high,bits):
        i=self.inds[j];a=self.choice;s=header[0]
        if not math.isfinite(s) or s<0:raise ValueError('Bad scale')
        if 2**-30<=s<=32/65535:
            lower,upper=weight_table(s,bits);lo,hi=lower[high],upper[high]
        else:lo=hi=None
        za=self.part[a][i]
        result=[]
        x=self.zs[a][i].astype(float)
        for b in self.rivals:
            zb=self.part[b][i];y=self.zs[b][i].astype(float)
            if np.max(np.abs(x))>4096 or np.max(np.abs(y))>4096:raise ValueError('Unsupported logits')
            d=y-x;offset=(za[0]-zb[1]-2**-36,za[1]-zb[0]+2**-36)
            if lo is None:highgap=math.nextafter(float(np.max(d))+offset[1],math.inf)
            else:highgap=bound(d,offset,lo,hi)[1]
            result.append(uptick(highgap))
        return np.array(result,dtype=np.int64)


def tables(ctx):
    history=np.full((ctx.n,len(ctx.rivals)),np.iinfo(np.int64).max,dtype=np.int64)
    levels=[]
    for bits in WIDTHS:
        obs,_=prefix_rows(ctx.path,ctx.cell,ctx.v,bits,ctx.key)
        for j,i in enumerate(ctx.inds):
            header,codes=obs[i]
            history[j]=np.minimum(history[j],ctx.row_ticks(j,header,codes,bits))
        levels.append([history[rows].sum(axis=0).tolist() for rows in ctx.by_doc])
    return {'document_ids':ctx.docs,'incumbent':ctx.choice,'rivals':ctx.rivals,'vocab':ctx.v,
            'nrows':ctx.n,'initial_bytes':ctx.cell['prefix_bytes']['4'],'row_grid':S,
            'sealed_prediction_sha256':ctx.sealed_sha,'candidate_sha256':ctx.hashes,
            'source_packet_sha256_by_public_prefix':ctx.cell['prefix_sha256'],
            'doc_upper_ticks':np.transpose(np.array(levels,dtype=np.int64),(1,0,2)).tolist()}


def success(total,nrows):
    return all(10000*int(x)<=nrows*S for x in total)


def real_reads(ctx,schedule):
    import time
    clock=time.perf_counter()
    with ctx.path.open('rb') as f:
        sizes=[(ctx.v*h+7)//8 for h in UNIT_BITS]
        start=WIRE.size+8*ctx.n
        base=start+ctx.n*sizes[0];initial=f.read(base)
        if (len(initial)!=base or hashlib.sha256(initial).hexdigest()!=ctx.cell['prefix_sha256']['4']
            or WIRE.unpack_from(initial)!=(b'RBP1',ctx.n,ctx.v,bytes.fromhex(ctx.key))):raise ValueError('Wrong initial access')
        header=[struct.unpack_from('<ff',initial,WIRE.size+8*j) for j in range(ctx.n)]
        codes=[unpack_part(initial[start+j*sizes[0]:start+(j+1)*sizes[0]],4,ctx.v).astype('<u2') for j in range(ctx.n)]
        prev=np.array([ctx.row_ticks(j,header[j],codes[j],4) for j in range(ctx.n)],dtype=np.int64)
        total=prev.sum(axis=0);used=base;levels=[0]*len(ctx.docs);events=[]
        for doc,stage in schedule:
            if success(total,ctx.n):break
            assert stage==levels[doc]+1
            rr=ctx.by_doc[doc];off=start+ctx.n*sum(sizes[:stage])+rr[0]*sizes[stage]
            count=len(rr)*sizes[stage]
            f.seek(off);new=f.read(count)
            if len(new)!=count:raise ValueError('Short range')
            used+=len(new)
            for pos,j in enumerate(rr):
                addition=unpack_part(new[pos*sizes[stage]:(pos+1)*sizes[stage]],UNIT_BITS[stage],ctx.v)
                codes[j]=(codes[j]<<UNIT_BITS[stage])|addition
                nextval=np.minimum(prev[j],ctx.row_ticks(j,header[j],codes[j],WIDTHS[stage]))
                total+=nextval-prev[j];prev[j]=nextval
            levels[doc]=stage
            events.append({'id':ctx.docs[doc],'bits':WIDTHS[stage],'offset':off,'length':count,'sha256':hashlib.sha256(new).hexdigest()})
    return {'initial_bytes':base,'added_bytes':used-base,'total_bytes':used,'passed':success(total,ctx.n),
            'range_count_including_initial':1+len(events),'final_upper_ticks':total.tolist(),'events':events,
            'seconds':time.perf_counter()-clock}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['meta','candidates','packets','sealed','output']:p.add_argument('--'+n,required=True,type=Path)
    p.add_argument('--corpus',required=True);p.add_argument('--real-schedule',type=Path)
    a=p.parse_args();ctx=Context(a.meta,a.candidates,a.packets,a.sealed,a.corpus)
    data=real_reads(ctx,json.loads(a.real_schedule.read_bytes())['schedule']) if a.real_schedule else tables(ctx)
    a.output.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')

