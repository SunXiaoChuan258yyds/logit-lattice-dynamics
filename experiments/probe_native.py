"""Paired terminal BF16 control on the same held-out checkpoint documents."""
import argparse
import time
from pathlib import Path

import numpy as np
from probe_experiment import ROOT, write_csv


def main(args):
    import torch
    torch.set_num_threads(4)
    with np.load(args.rows,allow_pickle=False) as dataset:
        scores = torch.from_numpy(dataset["scores"])
        labels = torch.from_numpy(dataset["targets"]).long()
        docs = dataset["docs"]
    def ce(z):
        z = z.double()
        return torch.logsumexp(z,dim=-1)-z.gather(-1,labels.unsqueeze(-1)).squeeze(-1)
    base = ce(scores)
    rows = []
    for offset in (0.,1024.):
        cast = (scores+offset).bfloat16().float()
        delta = ce(cast)-base
        for j,doc in enumerate(docs):
            for k in range(labels.shape[1]):
                rows.append(dict(model=args.name,doc=str(doc),position=8*(k+1),offset=offset,
                                 clean=float(base[j,k]),change=float(delta[j,k])))
    write_csv(ROOT/"results/coupling"/(args.name+"-native.csv.gz"),rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name",choices=("14m","70m"))
    ap.add_argument("--rows",type=Path,required=True)
    main(ap.parse_args())
