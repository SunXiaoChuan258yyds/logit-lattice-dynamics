"""Full-prefix replay of the first selected title, independent of incremental greedy decoding."""
import argparse

import numpy as np

from capture_qa import DLL, Model, Runtime, git_binding
from inputs import BASE, FAMILIES, HERE, PUBS, WORK, read, save, sha


def main(f,lock):
    git_binding(lock,"forecasts.json")
    d=WORK/f
    first=read(d/"rows.json")["documents"][0]
    prompt=first["prompt_ids"]
    targets=first["target_ids"]
    rt=Runtime(DLL)
    record={}
    for n in ("teacher",*PUBS):
        rec=read(d/(n+"-task.json"))
        fp=BASE/"publisher-transfer/weights"/(f+"-"+n+".gguf")
        assert sha(fp)==rec["weight_sha256"]
        model=Model(rt,fp,threads=4,context_size=rec["context"],embeddings=False)
        expected=read(d/(n+"-raw.json"))[0]
        assert expected["id"]==first["id"]
        losses=[]
        try:
            prefix=prompt.copy()
            for expected_id in expected["greedy"]["ids"]:
                z=model.decode(prefix,[len(prefix)])[0][0]
                assert int(z.argmax())==expected_id
                prefix.append(expected_id)
            gold=np.load(d/(n+"-gold.npy"),mmap_mode="r",allow_pickle=False)
            for j,t in enumerate(targets[1:],1):
                prefix=prompt+targets[:j]
                z=model.decode(prefix,[len(prefix)])[0][0].astype(float)
                y=gold[j-1].astype(float)
                def nll(x):
                    return float((x.max()-x[t])+np.log(np.exp(x-x.max()).sum()))
                losses.append(abs(nll(y)-nll(z)))
        finally:
            model.close()
        record[n]=dict(greedy_ids_reproduced=len(expected["greedy"]["ids"]),teacher_forced_absolute_nll_errors=losses)
        print(f,n,record[n],flush=True)
    save(HERE/(f+"-prefix-check.json"),dict(id=first["id"],family=f,forecast_lock=lock,models=record))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("--lock",required=True)
    a=p.parse_args()
    main(a.family,a.lock)
