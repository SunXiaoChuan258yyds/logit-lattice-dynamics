"""Post-hoc F16 check of sparse-output and independent-prefix native calls on the first two articles."""
import argparse
import json
from pathlib import Path

import numpy as np

from lfm_transfer import MODEL, POSITIONS, select_gpu, sha_array, stream
from lfm_transfer_collect import write_json
from rank_hidden_control import logsoftmax
from rank_native_api import Model, Runtime


def run(cache,out,dll,cpu,no_flash=False):
    name='cpu' if cpu else ('vulkan-no-flash' if no_flash else 'vulkan')
    panel=json.loads((out/'panel.json').read_bytes())[:8]
    cross=json.loads((out/'cpu-vulkan.json').read_bytes())['models']['teacher']
    runtime=Runtime(dll)
    device=None if cpu else select_gpu(runtime)[0]
    model=Model(runtime,cache/MODEL,threads=4,context_size=512,gpu_layers=0 if cpu else 99,device=device,
                embeddings=False,flash_attn=False if no_flash else None)
    batched=[]
    alone=[]
    repeated=[]
    suffix=[]
    try:
        for start in (0,4):
            ids=panel[start+3]['context']
            batched.extend(stream(model,ids))
            other=panel[(4-start)+3]['context']
            for idx,pos in enumerate(POSITIONS[:3]):
                swapped=ids[:pos]+other[pos:]
                before=batched[start+idx]
                after=stream(model,swapped)[idx]
                lp,lq=logsoftmax(np.stack([before,after]))
                suffix.append(dict(doc=panel[start]['doc'],prefix=pos,other_doc=panel[4-start]['doc'],
                                   changed_tokens=int(np.sum(np.array(ids[pos:])!=other[pos:])),
                                   max_abs=float(np.max(abs(before-after))),kl=float(np.sum(np.exp(lp)*(lp-lq)))))
            for pos in POSITIONS:
                if ids[:pos]!=panel[start+POSITIONS.index(pos)]['context']:
                    raise ValueError('Inconsistent prefix grouping')
                # With a one-position output mask the last declared token is also the final physical input.
                alone.extend(model.decode(ids[:pos],[pos])[0])
            repeated.extend(stream(model,ids))
    finally:
        model.close()
    batched,solo,rerun=map(np.stack,[batched,alone,repeated])
    np.save(cache/f'teacher-solo-{name}.npy',solo)
    before,after=map(logsoftmax,[batched,solo])
    kl=np.sum(np.exp(before)*(before-after),axis=1)
    ref='cpu_payload_sha256' if cpu else 'gpu_payload_sha256'
    receipt=dict(model='teacher',backend=name,post_hoc=True,rows=len(kl),separate_process=True,
                 original_stream_sha256=cross[ref],regenerated_stream_sha256=sha_array(batched),
                 same_stream=sha_array(batched)==cross[ref],repeated_every_doc_sha256=sha_array(rerun),
                 repeated_max_abs=float(abs(batched-rerun).max()),solo_max_abs=float(abs(batched-solo).max()),
                 solo_mean_kl=float(np.mean(kl)),solo_argmax_agreement=int(np.sum(batched.argmax(1)==solo.argmax(1))),
                 solo_row_kl=kl.tolist(),real_suffix_swaps=suffix)
    if no_flash:
        hf=logsoftmax(np.load(cache/'hf-original/independent-prefix-logits.npy'))
        receipt['hf_to_512_graph_mean_kl']=float(np.sum(np.exp(hf)*(hf-before),axis=1).mean())
        receipt['hf_to_512_graph_argmax_agreement']=int(np.sum(hf.argmax(1)==before.argmax(1)))
    write_json(out/f'prefix-{name}.json',receipt)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--no-flash',action='store_true')
    ap.add_argument('--cache',type=Path,default=Path('build/lfm-transfer'))
    ap.add_argument('--out',type=Path,default=Path('results/lfm-transfer'))
    ap.add_argument('--dll',type=Path)
    args=ap.parse_args()
    dll=args.dll or args.cache/('cpu-bin' if args.cpu else 'vulkan-bin')
    run(args.cache,args.out,dll,args.cpu,args.no_flash)
