"""Post-hoc two-article comparison between independent b13032 CPU and archived Vulkan logits."""
import argparse
import json
from pathlib import Path

import numpy as np

from lfm_transfer import MODEL, POSITIONS, quantize, sha_array, stream, validation_panel
from lfm_transfer_collect import logits_name, write_json
from rank_hidden_control import logsoftmax, write_csv
from rank_native_api import Model, Runtime
from rank_native_gguf import digest_file


def run(cache,out,dll):
    names=('teacher','base','upgrade-01')
    manifest=json.loads((out/'manifest.json').read_bytes())
    panel=json.loads((out/'panel.json').read_bytes())[:8]
    runtime=Runtime(dll)
    upgrade,_=quantize(cache,dll/'llama-quantize.exe',1)
    cpu={}
    gpu={}
    logpc={}
    logpg={}
    for name,path in zip(names,[cache/MODEL,cache/'full-Q4_0.gguf',upgrade]):
        if digest_file(path)!=manifest['variants'][name]['gguf_sha256']:
            raise ValueError(f'Model bytes mismatch for {name}')
        model=Model(runtime,path,threads=4,context_size=512,gpu_layers=0,embeddings=False)
        try:
            docs,_,_=validation_panel(model,cache/'wikitext-103-valid.parquet')
            check=[dict(doc=key,position=p,target=ids[p],context=ids[:p]) for key,ids in docs[:2] for p in POSITIONS]
            if check!=panel:
                raise ValueError('Independent tokenization does not reproduce all eight prefixes and targets')
            cpu[name]=np.concatenate([stream(model,ids) for _,ids in docs[:2]])
        finally:
            model.close()
        gpu[name]=np.load(cache/logits_name(name),mmap_mode='r')[:8]
        logpc[name]=logsoftmax(cpu[name])
        logpg[name]=logsoftmax(gpu[name])
    upgrade.unlink()
    rows=[]
    summary={}
    for name in names:
        start=len(rows)
        for i,panel_row in enumerate(panel):
            c,g=logpc[name][i],logpg[name][i]
            ct,gt=logpc['teacher'][i],logpg['teacher'][i]
            target=panel_row['target']
            rows.append(dict(model=name,doc=panel_row['doc'],position=panel_row['position'],target=target,
                             context_i32_sha256=sha_array(np.array(panel_row['context'],dtype='<i4')),
                             max_abs_logit=float(np.max(abs(cpu[name][i]-gpu[name][i]))),
                             mean_abs_logit=float(np.mean(abs(cpu[name][i]-gpu[name][i]))),
                             cpu_to_gpu_kl=float(np.sum(np.exp(c)*(c-g))),
                             gpu_to_cpu_kl=float(np.sum(np.exp(g)*(g-c))),
                             cpu_teacher_to_model_kl=float(np.sum(np.exp(ct)*(ct-c))),
                             gpu_teacher_to_model_kl=float(np.sum(np.exp(gt)*(gt-g))),
                             cpu_target_nll=float(-c[target]),gpu_target_nll=float(-g[target]),
                             cpu_argmax=int(np.argmax(c)),gpu_argmax=int(np.argmax(g))))
        these=rows[start:]
        summary[name]={k:float(np.mean([r[k] for r in these])) for k in
                       ('mean_abs_logit','cpu_to_gpu_kl','gpu_to_cpu_kl','cpu_teacher_to_model_kl',
                        'gpu_teacher_to_model_kl','cpu_target_nll','gpu_target_nll')}
        summary[name].update(max_abs_logit=max(r['max_abs_logit'] for r in these),
                             argmax_agreement=sum(r['cpu_argmax']==r['gpu_argmax'] for r in these),
                             cpu_payload_sha256=sha_array(cpu[name]),gpu_payload_sha256=sha_array(gpu[name]))
    diffs={k:summary['upgrade-01'][k]-summary['base'][k] for k in
           ('cpu_teacher_to_model_kl','gpu_teacher_to_model_kl','cpu_target_nll','gpu_target_nll')}
    write_csv(out/'cpu-vulkan-rows.csv',rows)
    write_json(out/'cpu-vulkan.json',dict(analysis='post-hoc, first two articles by original title hash',positions=POSITIONS,
               models=summary,upgrade_01_minus_base=diffs,rows_sha256=digest_file(out/'cpu-vulkan-rows.csv'),
               cpu_dll_sha256={p.name:digest_file(p) for p in sorted(dll.glob('*.dll'))}))
    print(json.dumps(dict(models=summary,upgrade_01_minus_base=diffs),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,default=Path('build/lfm-transfer'))
    ap.add_argument('--out',type=Path,default=Path('results/lfm-transfer'))
    ap.add_argument('--dll',type=Path,default=Path('build/lfm-transfer/cpu-bin'))
    args=ap.parse_args()
    run(args.cache.resolve(),args.out.resolve(),args.dll.resolve())
