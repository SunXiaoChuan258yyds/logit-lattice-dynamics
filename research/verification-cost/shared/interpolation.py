"""Test exact rank, minimum-norm interpolation and BF16/native replay on SmolLM2."""
import hashlib
import os
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=next(x for x in [OUT,*OUT.parents,Path.cwd()] if (x/'experiments/market_score.py').is_file())
sys.path.insert(0,str(ROOT/'experiments'))
from market_score import certificate_packet
from rank_hidden_control import Projection,compress,expand
from rank_native_gguf import digest_file


def residues(x,prime=65521):
    bits=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    e=((bits>>23)&255).astype(int)
    m=(bits&0x7fffff).astype(np.int64) + np.where(e>0,1<<23,0)
    power=np.array([pow(2,max(k,1)-150,prime) for k in range(256)],dtype=np.int64)
    return (np.where(bits>>31,-1,1)*m*power[e])%prime

def modrank(a,prime=65521):
    work=np.array(a,dtype=np.int64,copy=True)
    rows,cols=work.shape
    r=0
    for c in range(cols):
        candidates=np.flatnonzero(work[r:,c])
        if not len(candidates): continue
        j=r+candidates[0]
        work[[r,j]]=work[[j,r]]
        scale=pow(int(work[r,c]),-1,prime)
        multipliers=(work[r+1:,c]*scale)%prime
        work[r+1:,c:]=(work[r+1:,c:]-multipliers[:,None]*work[r,c:])%prime
        r+=1
        if r==rows: break
    return r

def main():
    root=Path(os.environ.get('LOGIT_SHARED_INPUTS',OUT/'inputs'))
    native=Path(os.environ.get('LOGIT_CAPTURE_BUILD',ROOT/'build'))/'native-ranking'
    layer=ROOT/'results/layer-selection'
    em=json.loads((ROOT/'results/candidate-ranking/manifest.json').read_bytes())
    head=em['head']
    weights=root/head['file']
    assert digest_file(weights,head['offset'],head['bytes'])==head['sha256']
    raw=np.memmap(weights,mode='r',offset=head['offset'],shape=tuple(head['shape']),dtype='<u2')
    ewtbits=np.fromfile(ROOT/'results/candidate-controls/bf16-hidden.bin',dtype='<u2').reshape(-1,576)
    assert np.array_equal(ewtbits,compress(np.load(root/'hidden-teacher.npy')))
    wiki=np.load(layer/'hidden-teacher.npy')
    reports={}
    for name,bits in [('ewt',ewtbits),('wiki',wiki)]:
        h=expand(bits).astype(np.float64)
        s=np.linalg.svd(h,compute_uv=False)
        reports[name]=dict(rows=len(h),d=h.shape[1],mod_65521_rank=modrank(residues(h)),
                           sigma_min=s[-1],sigma_max=s[0],condition=s[0]/s[-1])
    h=expand(wiki).astype(np.float64)
    z=np.load(root/'wiki-teacher.npy',mmap_mode='r')
    a=np.load(root/'wiki-layer26.npy',mmap_mode='r')
    b=np.load(root/'wiki-layer08.npy',mmap_mode='r')
    target=np.empty_like(z)
    for i,zz in enumerate(z):
        cutoff=np.partition(zz,-512)[-512]
        tail=np.flatnonzero(zz<cutoff)
        dd=b[i].astype(float)-a[i]
        target[i]=zz
        target[i,tail[np.argsort(dd[tail],kind='stable')]]=np.sort(zz[tail],kind='stable')
    # Exact modular rank of a deterministic coordinate minor gives a full real-rank certificate when saturated.
    subset=np.linspace(0,z.shape[1]-1,600,dtype=int)
    delta_rank=modrank((residues(target[:,subset])-residues(z[:,subset]))%65521)
    base_mod=(residues(h)@residues(expand(raw[subset])).T)%65521
    corr_rank=modrank((residues(target[:,subset])-base_mod)%65521)
    pinv=np.linalg.pinv(h)
    rawsq=0.
    outsq=0.
    f32hits=0
    exact_max=0.
    native_max=0.
    bf_changed=0
    f32total=0
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        f=Path(temp)/'fit-bf16-head.bin'
        merged=np.memmap(f,mode='w+',dtype='<u2',shape=raw.shape)
        for first in range(0,len(raw),256):
            idx=slice(first,first+256)
            w=expand(raw[idx]).astype(float)
            clean=h@w.T
            native_max=max(native_max,float(abs(clean-z[:,idx]).max()))
            correction=pinv@(target[:,idx].astype(float)-clean)
            fit=w+correction.T
            rawsq+=np.sum(w*w)
            outsq+=np.sum(correction*correction)
            out=h@fit.T
            exact_max=max(exact_max,float(abs(out-target[:,idx]).max()))
            f32hits+=np.count_nonzero(out.astype(np.float32).view(np.uint32)==target[:,idx].view(np.uint32))
            merged[idx]=compress(fit.astype(np.float32))
            bf_changed+=np.count_nonzero(merged[idx]!=raw[idx])
            f32total+=out.size
        merged.flush()
        del merged
        kernel=Projection(native/'llama-bin',f,{**head,'offset':0})
        native_rows=[]
        try:
            for start in range(0,len(h),kernel.batch):
                block=np.zeros((kernel.batch,h.shape[1]),np.float32)
                end=min(start+kernel.batch,len(h))
                block[:end-start]=h[start:end]
                native_rows.append(kernel(block)[:end-start])
        finally:
            kernel.close()
        applied=np.concatenate(native_rows)
    matched_ids=0
    matched_packets=0
    native_both=0
    for i in range(len(z)):
        ref=certificate_packet(z[i],512)
        actual=certificate_packet(applied[i],512)
        matched_ids+=int(np.array_equal(actual['id'],ref['id']))
        matched_packets+=int(actual.tobytes()==ref.tobytes())
        native_both+=int(np.array_equal(applied[i].view(np.uint32),target[i].view(np.uint32)))
    reports['wiki_row_independent_target']=dict(
        target='rowwise strictly subcutoff reranking by block8 minus block26 logits',target_raw_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
        mod_65521_rank_target_minus_native=delta_rank,mod_65521_rank_target_minus_HW=corr_rank,minor_columns=subset.tolist(),native_minus_real_base_max_abs=native_max,
        base_frobenius=float(np.sqrt(rawsq)),minimum_correction_frobenius=float(np.sqrt(outsq)),minimum_relative_frobenius=float(np.sqrt(outsq/rawsq)),
        fitted_binary64_max_residual=exact_max,fitted_then_cast_fp32_bit_matches=int(f32hits),total_logits=f32total,
        rounded_BF16_weight_changes=int(bf_changed),weight_coordinates=int(raw.size),bf16_native_exact_output_rows=native_both,
        bf16_native_matching_packet_rows=matched_packets,bf16_native_matching_head_id_rows=matched_ids,
        bf16_native_max_abs_from_target=float(abs(applied-target).max()))
    below=np.nextafter(z,-np.inf,dtype=np.float32)
    above=np.nextafter(z,np.inf,dtype=np.float32)
    margin=np.minimum(z.astype(float)-below,above.astype(float)-z)*.5
    least=float(margin.min())
    grid=dict(minimum_rounding_cell_margin=least,minimum_margin_power=int(np.log2(least)),
              coordinates_at_minimum=int(np.sum(margin==least)),
              coordinates_with_nearest_boundary_within_observed_residual=int(np.sum(margin<=exact_max)),
              maximum_binary64_fit_error=exact_max,total_logits=int(z.size),native_zero_logits=int(np.sum(z==0)))
    (OUT/'smol-rounding-margins.json').write_text(json.dumps(grid,indent=2),'utf8')
    (OUT/'interpolation-result.json').write_text(json.dumps(reports,indent=2),'utf8')
    print(json.dumps({k:v for k,v in reports['wiki_row_independent_target'].items() if k!='minor_columns'}))

if __name__=='__main__':
    main()
