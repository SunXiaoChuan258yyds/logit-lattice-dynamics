"""Separate later-token content and output-request shape for an observed NLL discrepancy."""
import argparse
import numpy as np

from capture_qa import DLL, Model, Runtime, git_binding
from inputs import BASE, FAMILIES, HERE, PUBS, WORK, read, save


def nll(z,k):
    a=z.astype(float)
    a-=a.max()
    return float(np.log(np.exp(a).sum())-a[k])


def main(f,lock):
    git_binding(lock,"forecasts.json")
    src=read(WORK/f/"rows.json")["documents"]
    row=next(x for x in src if len(x["target_ids"])>=3)
    target=row["target_ids"]
    prefix=row["prompt_ids"]+target[:1]
    i=len(prefix)
    rt=Runtime(DLL)
    values={}
    for n in ("teacher",*PUBS):
        rec=read(WORK/f/(n+"-first.json"))
        model=Model(rt,BASE/"publisher-transfer/weights"/(f+"-"+n+".gguf"),threads=4,context_size=rec["context"],embeddings=False)
        try:
            full=prefix+target[1:-1]
            positions=list(range(i,len(full)+1))
            cases=[("prefix_last",prefix,[i]),("prefix_two_outputs",prefix,[i-1,i]),
                   ("full_one_output",full,[i]),("full_multiple_outputs",full,positions),
                   ("changed_future",prefix+[(k+179)%model.v for k in target[1:-1]],positions)]
            outputs={name:model.decode(tokens,where)[0][where.index(i)] for name,tokens,where in cases}
            values[n]=dict(nll={name:nll(z,target[1]) for name,z in outputs.items()},
                           changed_future_max_logit_delta=float(np.abs(outputs["changed_future"]-outputs["full_multiple_outputs"]).max()))
        finally:
            model.close()
    save(HERE/(f+"-causality-check.json"),dict(id=row["id"],family=f,model_values=values))
    print(values)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("--lock",required=True)
    a=p.parse_args()
    main(a.family,a.lock)
