"""Verify native outputs, the EWT prefix panel, tied-head identity and causal readout."""
import argparse
import json
from pathlib import Path

import numpy as np

from rank_native_api import Model, Runtime
from rank_native_collect import CANDIDATES, LOCK, POSITIONS, WEIGHT, select, write_json
from rank_native_gguf import digest_file, inspect, load_head


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify(root, corpus):
    root = root.resolve()
    manifest = json.loads((root/'manifest.json').read_text('utf8'))
    names = ['teacher',*CANDIDATES]
    check(manifest['lock']==LOCK and set(manifest['outputs'])==set(names), 'Incomplete panel or incorrect lock')
    source = root/manifest['head']['file']
    teacher_head = inspect(source)
    check(digest_file(source)==WEIGHT and teacher_head==manifest['head'], 'Teacher hash or tensor layout')
    check(digest_file(root/'panel.json')==manifest['panel_sha256'], 'Panel hash')
    panel = json.loads((root/'panel.json').read_text('utf8'))
    indices = [0,2,6,15,49,133,301,500,966,2003,6003,10106,21500,32772,44991,49151]
    w = load_head(source,teacher_head)[indices].astype(np.float64)
    diagnostics = {}
    for name in names:
        item = manifest['outputs'][name]
        for kind, shape in [('scores',(192,49152)),('hidden',(192,576))]:
            path = root/item[kind]
            check(digest_file(path)==item[kind+'_sha256'], f'Hash: {path}')
            arr = np.load(path, mmap_mode='r',allow_pickle=False)
            check(arr.shape==shape and arr.dtype==np.float32 and np.isfinite(arr).all(), f'Values: {path}')
        h = np.load(root/item['hidden'],allow_pickle=False)
        logits = np.load(root/item['scores'],allow_pickle=False,mmap_mode='r')[:,indices]
        shared = item['head']['sha256']==teacher_head['sha256']
        check(shared==(name=='teacher' or name.startswith('fixed-')),f'Shared head: {name}')
        if shared:
            bits = h.view(np.uint32)
            rounded = ((bits + 0x7fff + ((bits>>16)&1)) & 0xffff0000).view(np.float32)
            raw_error = np.max(np.abs(logits - h.astype(np.float64)@w.T))
            rounded_error = np.max(np.abs(logits - rounded.astype(np.float64)@w.T))
            diagnostics[name]=dict(raw_max_abs=float(raw_error),bf16_rne_max_abs=float(rounded_error))
            # Matmul accumulation order can vary between CPU implementations.
            check(min(raw_error,rounded_error)<0.001, f'Hidden/output correspondence: {name}')
    runtime = Runtime(root/'llama-bin')
    model = Model(runtime,source)
    try:
        documents = select(model,corpus)
        expected = [dict(doc=doc,position=pos,target=ids[pos],context=ids[:pos])
                    for doc,ids in documents for pos in POSITIONS]
        check(panel==expected,'Panel order, tokenization or next-token labels')
        ids = documents[0][1][:32]
        z,h = model.decode(ids,POSITIONS)
        stored_z = np.load(root/'scores-teacher.npy',mmap_mode='r')
        stored_h = np.load(root/'hidden-teacher.npy',mmap_mode='r')
        replay_z = float(np.max(np.abs(z-stored_z[:4])))
        replay_h = float(np.max(np.abs(h-stored_h[:4])))
        changed = ids[:8]+list(reversed(ids[8:]))
        new_z,new_h = model.decode(changed,POSITIONS)
        suffix_z = float(np.max(np.abs(new_z[0]-z[0])))
        suffix_h = float(np.max(np.abs(new_h[0]-h[0])))
        check(max(replay_z,replay_h,suffix_z,suffix_h)<0.001,'Replayed row or causal prefix changed')
    finally:
        model.close()
    ordinary = Model(runtime,source,embeddings=False)
    try:
        ordinary_z, _ = ordinary.decode(ids,POSITIONS)
        ordinary_difference = float(np.max(np.abs(ordinary_z-z)))
    finally:
        ordinary.close()
    default_heads = {manifest['outputs'][name]['head']['sha256'] for name in names if name.startswith('default-')}
    report = dict(documents=len(documents), rows=len(panel), native_variants=len(names),
                  hash_verified_arrays=2*len(names), audited_token_ids=indices, shared_head=teacher_head['sha256'],
                  default_head_sha256=sorted(default_heads), fixed_head_projection_diagnostics=diagnostics,
                  teacher_replay_max_abs=dict(logits=replay_z,hidden=replay_h),
                  changed_suffix_prefix_max_abs=dict(logits=suffix_z,hidden=suffix_h),
                  teacher_logits_only_vs_dual_output_max_abs=ordinary_difference)
    write_json(root/'verification.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--corpus',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(verify(args.output,args.corpus),indent=2))
