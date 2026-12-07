"""Compute the other two registered scopes concurrently with the full-panel reader."""
from itertools import combinations
from pathlib import Path
from archive import HERE,WORK,read,save,sha
from market_score import certified_softmax
from predict_late import candidate,pair,scope_dirs


def run():
    for scope in ("wiki","other"):
        start,stop,names=scope_dirs("qwen")[scope]
        folder=WORK/"packets/qwen"/scope;m=read(folder/"manifest.json")
        assert sha(folder/"manifest.json")==read(WORK/"producer.json")["families"]["qwen"]["scopes"][scope]["manifest_sha256"]
        arr={};rec={};part={}
        for n in names:
            rows,rec[n]=candidate("qwen",n);arr[n]=rows[start:stop]
            part[n]=[certified_softmax(row)[2] for row in arr[n]]
        target=WORK/"packet-decisions/qwen"/scope;target.mkdir(exist_ok=True,parents=True)
        for a,b in combinations(sorted(names),2):
            path=target/(a+"_"+b+".json")
            if path.exists():continue
            binding=dict(m=sha(folder/"manifest.json"),left=rec[a]["documents_sha256"],right=rec[b]["documents_sha256"],
                reader=sha(HERE/"predict_late.py"))
            r=pair(folder,m,arr,a,b,part[a],part[b]);tmp=path.with_suffix(".ready")
            save(tmp,dict(binding=binding,numbers=r));tmp.replace(path)
            print(scope,a,b,flush=True)


if __name__=="__main__":run()
