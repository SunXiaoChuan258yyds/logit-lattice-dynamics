"""Exploratory BF16-hidden replay using canonical and original GGML output kernels."""
import argparse
import csv
import ctypes as C
import itertools
import json
import os
from pathlib import Path

import numpy as np

from rank_native_collect import CANDIDATES, prepare
from rank_native_gguf import digest_file, inspect, load_head
from rank_moments import U, bounds, point_radius


class Init(C.Structure):
    _fields_ = [('size',C.c_size_t),('memory',C.c_void_p),('no_alloc',C.c_bool)]


class Projection:
    """The public ggml_mul_mat operation from b13032's measured Alder Lake backend."""
    def __init__(self, directory, source, head, batch=32):
        self.directory = os.add_dll_directory(str(directory))
        self.base = C.CDLL(str(directory/'ggml-base.dll'))
        self.cpu = C.CDLL(str(directory/'ggml-cpu-alderlake.dll'))
        p,i,ll = C.c_void_p,C.c_int,C.c_int64
        for lib,name,result,args in [
            (self.cpu,'ggml_cpu_init',None,[]), (self.base,'ggml_init',p,[Init]),
            (self.base,'ggml_new_tensor_2d',p,[p,i,ll,ll]), (self.base,'ggml_mul_mat',p,[p,p,p]),
            (self.base,'ggml_new_graph_custom',p,[p,C.c_size_t,C.c_bool]),
            (self.base,'ggml_build_forward_expand',None,[p,p]), (self.base,'ggml_get_data',p,[p]),
            (self.cpu,'ggml_graph_compute_with_ctx',i,[p,p,i]), (self.base,'ggml_free',None,[p]),
        ]:
            fn = getattr(lib,name)
            fn.argtypes,fn.restype = args,result
        self.cpu.ggml_cpu_init()
        self.batch = batch
        self.v,self.d = head['shape']
        types = {'F32':0,'F16':1,'Q4_0':2,'Q8_0':8,'Q4_K':12,'Q6_K':14,'BF16':30}
        capacity = head['bytes'] + 4*batch*(self.v+self.d) + (24<<20)
        self.ctx=self.base.ggml_init(Init(capacity,None,False))
        weight=self.base.ggml_new_tensor_2d(self.ctx,types[head['type']],self.d,self.v)
        raw=np.memmap(source,mode='r',dtype='u1',offset=head['offset'],shape=(head['bytes'],))
        C.memmove(self.base.ggml_get_data(weight),raw.ctypes.data,len(raw))
        self.h=self.base.ggml_new_tensor_2d(self.ctx,0,self.d,batch)
        self.score=self.base.ggml_mul_mat(self.ctx,weight,self.h)
        self.graph=self.base.ggml_new_graph_custom(self.ctx,16,False)
        self.base.ggml_build_forward_expand(self.graph,self.score)

    def __call__(self, h):
        h=np.ascontiguousarray(h,dtype=np.float32)
        if h.shape!=(self.batch,self.d):
            raise ValueError(f'Expected {self.batch} rows')
        C.memmove(self.base.ggml_get_data(self.h),h.ctypes.data,h.nbytes)
        if self.cpu.ggml_graph_compute_with_ctx(self.ctx,self.graph,4):
            raise RuntimeError('Native output graph failed')
        values=(C.c_float*(self.v*self.batch)).from_address(self.base.ggml_get_data(self.score))
        return np.ctypeslib.as_array(values).reshape(self.batch,self.v).copy()

    def close(self):
        self.base.ggml_free(self.ctx)
        self.directory.close()


def compress(hidden):
    x=np.asarray(hidden,dtype='<f4').view('<u4')
    return ((x+0x7fff+((x>>16)&1))>>16).astype('<u2')


def expand(bits):
    return (bits.astype('<u4')<<16).view('<f4')


def logsoftmax(z):
    z=np.asarray(z,dtype=np.float64)
    centered=z-z.max(axis=1,keepdims=True)
    return centered-np.log(np.exp(centered).sum(axis=1,keepdims=True))


def write_csv(path, records):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)


def run(cache,out):
    cache=cache.resolve()
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((cache/'manifest.json').read_text('utf8'))
    head=manifest['head']
    source=cache/head['file']
    if digest_file(source)!=manifest['weight_sha256'] or inspect(source)!=head:
        raise ValueError('Teacher source mismatch')
    outputs=manifest['outputs']
    def get(name,kind):
        path=cache/outputs[name][kind]
        if digest_file(path)!=outputs[name][kind+'_sha256']:
            raise ValueError(f'Unexpected {kind} file for {name}')
        return np.load(path,mmap_mode='r',allow_pickle=False)
    names=['teacher',*CANDIDATES]
    hidden={n:get(n,'hidden') for n in names}
    scores={n:get(n,'scores') for n in names}
    W=load_head(source,head).astype(np.float64)
    wmax=np.max(np.abs(W))
    d=W.shape[1]
    n=len(scores['teacher'])
    batch=32
    panel=json.loads((cache/'panel.json').read_text('utf8'))
    if len(panel)!=n or n%batch:
        raise ValueError('Unexpected native collection shape')
    slices=[slice(i,i+batch) for i in range(0,n,batch)]
    # Encode before any candidate scores enter any calculation.
    packet_type=np.dtype([('hidden','<u2',(d,)),('radius','<f4')])
    packet=np.empty(n,dtype=packet_type)
    packet['hidden']=compress(hidden['teacher'])
    for s in slices:
        h=expand(packet['hidden'][s]).astype(np.float64)
        z=h@W.T
        diff=scores['teacher'][s].astype(np.float64)-z
        # Bound encoder and reader binary64 dot-product roundoff against exact W h.
        maxima=1+np.abs(z).max(axis=1)+np.abs(scores['teacher'][s]).max(axis=1)
        guard=4*d*np.finfo(float).eps*wmax*np.abs(h).sum(axis=1)+16*U*maxima
        tv=(np.ptp(diff,axis=1)+2*guard)/4
        packet['radius'][s]=np.nextafter(tv.astype('<f4'),np.float32(np.inf))
    packet.tofile(out/'bf16-hidden-radius.bin')
    packet['hidden'].tofile(out/'bf16-hidden.bin')
    reader=np.fromfile(out/'bf16-hidden-radius.bin',dtype=packet_type)
    compact=np.fromfile(out/'bf16-hidden.bin',dtype='<u2').reshape(n,d)
    if not np.array_equal(reader['hidden'],compact):
        raise ValueError('Separate hidden-only payload mismatch')
    native=Projection(cache/'llama-bin',source,head,batch)
    # Both default presets use the same distinct Q8_0 head. Reconstruct it once.
    candidate,_=prepare(cache,source,'default-Q4_0')
    if digest_file(candidate)!=outputs['default-Q4_0']['gguf_sha256']:
        raise ValueError('Reconstructed changed-head GGUF mismatch')
    alt_head=inspect(candidate)
    if any(alt_head['sha256']!=outputs[c]['head']['sha256'] for c in CANDIDATES if c.startswith('default-')):
        raise ValueError('Incorrect Q8_0 output head')
    alternative=Projection(cache/'llama-bin',candidate,alt_head,batch)
    try:
        audits=[]
        stats={n:{k:0. for k in ('teacher_W_raw','teacher_W_BF16','native_own_head_raw','native_own_head_BF16')} for n in names}
        kl={method:{name:[] for name in CANDIDATES} for method in ['full','canonical','native']}
        pairs={k:[] for k in itertools.combinations(CANDIDATES,2)}
        tv_values=[]
        max_native_error=0.
        for s in slices:
            native_z=native(expand(compact[s]))
            reference=scores['teacher'][s]
            max_native_error=max(max_native_error,float(np.max(abs(native_z-reference))))
            h=expand(reader['hidden'][s]).astype(np.float64)
            canonical_z=h@W.T
            logs={'full':logsoftmax(reference),'canonical':logsoftmax(canonical_z),'native':logsoftmax(native_z)}
            probs={k:np.exp(v) for k,v in logs.items()}
            pl,pu,_,_=bounds(canonical_z)
            probability_guard=point_radius(probs['canonical'],pl,pu)
            normalizers={}
            tv=np.sum(abs(probs['full']-probs['canonical']),axis=1)/2
            tv_values.extend(tv.tolist())
            if np.any(tv>reader['radius'][s]):
                raise ArithmeticError('Certified BF16-hidden radius violated')
            for name in names:
                hn=np.ascontiguousarray(hidden[name][s])
                hb=expand(compress(hn))
                mat=native if name=='teacher' or name.startswith('fixed') else alternative
                z=scores[name][s]
                trials={'teacher_W_raw': hn.astype(np.float64)@W.T,'teacher_W_BF16':hb.astype(np.float64)@W.T,
                        'native_own_head_raw':mat(hn),'native_own_head_BF16':mat(hb)}
                for prop,trial in trials.items():
                    stats[name][prop]=max(stats[name][prop], float(np.max(abs(trial-z))))
                if name!='teacher':
                    lq=logsoftmax(z)
                    normalizers[name]=bounds(z)[2:]
                    for method,lp in logs.items():
                        kl[method][name].extend(np.sum(probs[method]*(lp-lq),axis=1).tolist())
            for (a,b),r in pairs.items():
                delta=scores[b][s].astype(np.float64)-scores[a][s].astype(np.float64)
                max_abs=np.max(abs(delta),axis=1)
                center=(probs['canonical']*delta).sum(axis=1)
                za,zb=normalizers[a],normalizers[b]
                tv_error=reader['radius'][s]*np.ptp(delta,axis=1)
                dot_error=max_abs*(probability_guard+4*W.shape[0]*U)
                maxima=1+np.abs(scores[a][s]).max(axis=1)+np.abs(scores[b][s]).max(axis=1)
                guard=(tv_error+dot_error)*(1+1e-12)+64*U*maxima
                lower=(za[0]-zb[1])+center-guard
                upper=(za[1]-zb[0])+center+guard
                r.extend(zip(lower.tolist(),upper.tolist()))
        for name in names:
            audits.append(dict(model=name,**stats[name]))
        write_csv(out/'kernel-residuals.csv',audits)
        comparison=[]
        summary=[]
        for name in CANDIDATES:
            vals={m:np.array(x[name]) for m,x in kl.items()}
            summary.append(dict(candidate=name,**{m+'_mean_kl':float(v.mean()) for m,v in vals.items()},
                           maximum_row_error_canonical=float(np.max(abs(vals['canonical']-vals['full']))),
                           maximum_row_error_native=float(np.max(abs(vals['native']-vals['full'])))))
        write_csv(out/'candidate-losses.csv',summary)
        for (a,b),interval in pairs.items():
            vals={m:np.asarray(x[a])-np.asarray(x[b]) for m,x in kl.items()}
            canonical=vals['canonical']
            lo,hi=np.asarray(interval).T
            if np.any((vals['full']<lo)|(vals['full']>hi)):
                raise ArithmeticError('KL-gap radius violated')
            # Outward padding for the final binary64 mean of 192 signed terms.
            mean_guard=(4*n*U)*(1+max(abs(lo).max(),abs(hi).max()))
            comparison.append(dict(a=a,b=b, full_gap=vals['full'].mean(),canonical_gap=canonical.mean(),
                         canonical_lower=np.mean(lo)-mean_guard,canonical_upper=np.mean(hi)+mean_guard,
                         native_gap=vals['native'].mean(),native_max_row_gap_error=np.max(abs(vals['native']-vals['full'])),
                         canonical_max_row_gap_error=np.max(abs(canonical-vals['full']))))
        write_csv(out/'pair-orders.csv',comparison)
        report=dict(status='exploratory after preregistration',rows=n,documents=len({r['doc'] for r in panel}),
                    bytes_per_row_native=2*d,bytes_per_row_canonical=2*d+4,teacher_native_max_logit_error=max_native_error,
                    teacher_portable_TV_max=float(max(tv_values)),teacher_portable_TV_mean=float(np.mean(tv_values)),
                    certificate_radius_max=float(reader['radius'].max()),certificate_radius_mean=float(reader['radius'].mean()),
                    fixed_teacher_head_sha256=head['sha256'], changed_Q8_head_sha256=alt_head['sha256'],
                    native_packet_sha256=digest_file(out/'bf16-hidden.bin'),canonical_packet_sha256=digest_file(out/'bf16-hidden-radius.bin'),
                    native_correct_mean_signs=sum(int(np.sign(r['native_gap'])==np.sign(r['full_gap'])) for r in comparison),
                    canonical_correct_mean_signs=sum(int(np.sign(r['canonical_gap'])==np.sign(r['full_gap'])) for r in comparison),
                    canonical_certified_mean_signs=sum(int(r['canonical_lower']>0 or r['canonical_upper']<0) for r in comparison),pairs=len(comparison))
        (out/'summary.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n',encoding='utf8')
        print(json.dumps(report,indent=2))
    finally:
        alternative.close()
        native.close()
        candidate.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('build/native-ranking'))
    p.add_argument('--out',type=Path,default=Path('results/candidate-controls'))
    a=p.parse_args()
    run(a.cache,a.out)
