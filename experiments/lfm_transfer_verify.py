"""Check file receipts, FFN inventories and every reported LFM score against dense binary64 sums."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from lfm_transfer import FORMATS, POSITIONS, sha_array
from lfm_transfer_collect import BASE_BYTES, CANDIDATE_BYTES, LOCK, CPU_LOCK, NAMES, SHAPE, write_json
from rank_native_gguf import digest_file


def load_json(path):
    return json.loads(path.read_bytes())


def verify(cache,out):
    manifest=load_json(out/'manifest.json')
    panel=load_json(out/'panel.json')
    inventory=load_json(out/'tensor-inventory.json')
    expected_lock=CPU_LOCK if manifest['backend']=='b13032 CPU' else LOCK
    if (manifest['preregistration']!=expected_lock or manifest['panel_sha256']!=digest_file(out/'panel.json')
            or manifest['tensor_inventory_sha256']!=digest_file(out/'tensor-inventory.json')
            or [p['position'] for p in panel]!=list(POSITIONS)*48 or len({p['doc'] for p in panel})!=48):
        raise ValueError('Protocol, inventory or panel mismatch')
    models=[]
    variants=manifest['variants']
    for index,name in enumerate(NAMES):
        row=variants[name]
        path=cache/row['logits']['file']
        z=np.load(path,mmap_mode='r',allow_pickle=False)
        if (z.shape!=SHAPE or z.dtype!=np.dtype('<f4') or row['logits']['sha256']!=digest_file(path)
                or row['logits']['payload_sha256']!=sha_array(z)):
            raise ValueError(f'Native logits mismatch: {name}')
        models.append(z)
        if index<2:
            if digest_file(cache/row['gguf_file'])!=row['gguf_sha256']:
                raise ValueError(f'Source model mismatch: {name}')
            continue
        expected={f'blk.{index-2}.{ff}.weight' for ff in FORMATS}
        if (set(row['changed_tensors'])!=expected or row['gguf_bytes']!=CANDIDATE_BYTES
                or row['unchanged_tensors_from_base']!=145 or row['head']['sha256']!=variants['base']['head']['sha256']):
            raise ValueError(f'Intervention mismatch: {name}')
        for key,changed in row['changed_tensors'].items():
            if (changed['base']!=inventory['base'][key]['sha256'] or changed['base']==changed['upgrade']
                    or changed['shape']!=inventory['base'][key]['shape'] or inventory['base'][key]['type']!='Q4_0'):
                raise ValueError(f'Tensor receipt mismatch: {key}')
    if len({v['gguf_sha256'] for v in variants.values()})!=18 or variants['base']['gguf_bytes']!=BASE_BYTES:
        raise ValueError('Model fingerprints or base size inconsistent')
    with (out/'measurements.csv').open(encoding='utf8',newline='') as f:
        records=list(csv.DictReader(f))
    if len(records)!=len(NAMES)*len(panel):
        raise ValueError('Incomplete score file')
    teacher_cache={}
    for key,info in load_json(out/'teacher-topk.json').items():
        with np.load(cache/info['archive'],allow_pickle=False) as a:
            ids,bits=a['ids'],a['head_bf16']
        if sha_array(ids)!=info['ids_u16le_sha256'] or sha_array(bits)!=info['head_bf16le_sha256']:
            raise ValueError(f'Top-{key} input hash mismatch')
        teacher_cache[int(key)]=(ids,(bits.astype(np.uint32)<<16).view(np.float32))
    worst=0.
    worst_raw={k:0. for k in teacher_cache}
    for i,row in enumerate(panel):
        teacher=models[0][i].astype(np.float64)
        mx=teacher.max()
        p=np.exp(teacher-mx)
        s=p.sum()
        p/=s
        logz=mx+np.log(s)
        # Evaluate the source surrogate as a full-vocabulary measure, whose weights can exceed unit total.
        dense=[]
        constants=[]
        for k,(ids,head) in teacher_cache.items():
            h=head[i].astype(np.float64)
            mass=np.exp(h).sum()
            tail=-np.expm1(min(float(np.log(mass)),-1e-7))
            wt=np.full(teacher.shape,tail/(len(teacher)-k))
            wt[ids[i]]=np.exp(h)
            dense.append(wt)
            constants.append(np.sum(wt*np.log(wt)))
        for j,(name,model) in enumerate(zip(NAMES,models)):
            ref=records[j*len(panel)+i]
            if (ref['variant']!=name or int(ref['position'])!=row['position'] or ref['doc']!=row['doc']):
                raise ValueError('Misaligned score rows')
            z=model[i].astype(np.float64)
            top=z.max()
            norm=top+np.log(np.exp(z-top).sum())
            kl=np.sum(p*(teacher-z))+(norm-logz)
            worst=max(worst,abs(kl-float(ref['true_kl'])))
            for k,weight,constant in zip(teacher_cache,dense,constants):
                raw=constant-np.sum(weight*(z-norm))
                worst_raw[k]=max(worst_raw[k],abs(raw-float(ref[f'raw{k}'])))
                if float(ref[f'k{k}'])!=max(float(ref[f'raw{k}']),0.):
                    raise ValueError('Non-source clipping convention')
    if worst>1e-11 or max(worst_raw.values())>2e-4:
        raise ValueError(f'Dense independent reference mismatch: {worst}, {worst_raw}')
    receipt={'models':len(models),'rows_per_model':len(panel),'score_rows':len(records),
             'cache_sizes':sorted(teacher_cache),'tensor_inventory_entries':len(inventory['base']),
             'dense_kl_binary64_max_abs_error':worst,'source_fp32_vs_dense_binary64_raw_max_abs_error':worst_raw,
             'all_model_and_logit_sha_unique':len({r['logits']['sha256'] for r in variants.values()})==len(NAMES),
             'measurements_sha256':digest_file(out/'measurements.csv'),'manifest_sha256':digest_file(out/'manifest.json')}
    if not receipt['all_model_and_logit_sha_unique']:
        raise ValueError('Repeated logit stream')
    write_json(out/'verification.json',receipt)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('build/lfm-transfer'))
    p.add_argument('--out',type=Path,default=Path('results/lfm-transfer'))
    args=p.parse_args()
    verify(args.cache,args.out)
