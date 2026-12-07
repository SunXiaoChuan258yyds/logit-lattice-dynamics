"""Replay a physically reordered BF16 output-weight tensor through the pinned GGML kernel."""
import hashlib
import os
import json
import tempfile
from pathlib import Path
import numpy as np
from interpolation import modrank,residues
from shared_permutation import OUT,ROOT
from rank_hidden_control import Projection,expand
from rank_native_gguf import digest_file


def run():
    cache=Path(os.environ.get('LOGIT_CAPTURE_BUILD',ROOT/'build'))/'native-ranking'
    spec=json.loads((ROOT/'results/layer-selection/manifest.json').read_bytes())['teacher_head']
    path=Path(os.environ.get('LOGIT_SHARED_INPUTS',OUT/'inputs'))/spec['file']
    assert digest_file(path,spec['offset'],spec['bytes'])==spec['sha256']
    raw=np.memmap(path,mode='r',offset=spec['offset'],shape=tuple(spec['shape']),dtype='<u2')
    z=np.load(OUT/'inputs/wiki-teacher.npy',mmap_mode='r')
    bits=np.load(ROOT/'results/layer-selection/hidden-teacher.npy')
    x=np.fromfile(OUT/'smol-sparse-swaps.bin',dtype='<u2').reshape(-1,2)
    sparse=np.arange(len(raw));sparse[x[:,0]]=x[:,1];sparse[x[:,1]]=x[:,0]
    report={}
    for label,order in [('fixed',np.load(OUT/'smol-permutation.npy')),('sparse',sparse)]:
        with tempfile.TemporaryDirectory(dir=OUT) as temp:
            f=Path(temp)/'permuted-readout.bf16'
            remap=raw[order]
            remap.tofile(f)
            sha=digest_file(f)
            kernel=Projection(cache/'llama-bin',f,{**spec,'offset':0})
            zhash=hashlib.sha256(); changed=0
            try:
                for start in range(0,len(bits),kernel.batch):
                    hh=expand(bits[start:start+kernel.batch])
                    buf=np.zeros((kernel.batch,hh.shape[1]),np.float32)
                    buf[:len(hh)]=hh
                    actual=kernel(buf)[:len(hh)]
                    expected=np.ascontiguousarray(z[start:start+len(hh),order])
                    changed+=np.count_nonzero(expected.view(np.uint32)!=actual.view(np.uint32))
                    zhash.update(np.ascontiguousarray(actual).view(np.uint8))
            finally: kernel.close()
            norm0=norm1=0.
            for s in range(0,len(order),256):
                orig=expand(raw[s:s+256]).astype(float)
                alt=expand(remap[s:s+256]).astype(float)
                norm0+=np.sum(orig*orig);norm1+=np.sum((alt-orig)**2)
            moved=np.flatnonzero(order!=np.arange(len(order)))
            sample=moved[:min(1600,len(moved))]
            rank=modrank(((residues(expand(remap[sample]))-residues(expand(raw[sample])))%65521).T)
            report[label]=dict(rows=len(bits),hidden_width=bits.shape[1],total_logits=int(z.size),native_bit_mismatches=int(changed),
                permuted_bf16_tensor_sha256=sha,original_bf16_tensor_sha256=spec['sha256'],native_output_stream_sha256=zhash.hexdigest(),
                relative_output_weight_frobenius=float(np.sqrt(norm1/norm0)),moved_rows=len(moved),
                effective_weight_difference_mod65521_rank=rank,rank_test_first_moved_rows=len(sample))
            assert changed==0
    (OUT/'smol-native-head.json').write_text(json.dumps(report,indent=2),'utf8')
    print(report)

if __name__=='__main__':
    run()
