"""Truncate the fitted operator and compare every RFC packet and menu."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
import json
import numpy as np
from audit import logsoftmax, bm, r
from native_state import HERE, RAW, STUDY, WORK, read
from head import SharedHead


def run():
    ranks = (0,1,2,4,6,8,9,11,12)
    z = np.load(RAW / "native-logits.npy", allow_pickle=False)[12:]
    h = np.load(RAW / "hidden.npy", allow_pickle=False)[12:]
    meta = read(STUDY / "heldout-layout/lfm350-packets.json")
    previous = read(HERE / "linear-results.json")
    menus = previous["menus"]
    candidate_lps = {name:logsoftmax(np.load(WORK / (name+".npy"),allow_pickle=False)[12:]) for name in previous["candidates"]}
    src = previous["results"]["source-native"]["panels"]["rfc"]["menu_winners"]
    rt = r.qeval(r.QEV)
    report = {}
    for w in read(RAW / "fit.json")["heads"]:
        full = SharedHead.load(RAW / (w+".npz"), np.float64)
        u, s, vt = np.linalg.svd(full.decoder, full_matrices=False)
        report[w] = {}
        for k in ranks:
            truncated = SharedHead(full.basis @ u[:,:k], s[:k,None]*vt[:k])
            scores = np.stack([truncated(hi,zi) for hi,zi in zip(h,z)])
            lp = logsoftmax(scores)
            mean_kl = {n:float(np.mean(np.sum(np.exp(lp)*(lp-lq),axis=1))) for n,lq in candidate_lps.items()}
            choices = {m:min(m.split("/"),key=mean_kl.get) for m in menus}
            files = []
            for i in range(6):
                doc = f"doc{i+7:02d}"
                path = RAW / "packets" / (w+f"-svd-{k}-"+doc+".pure")
                out,_ = bm.write_doc(path,"pure",doc,[2*i,2*i+1],65536,meta["rows_sha256"],scores,None,rt)
                files.append(dict(**out, exact=path.read_bytes()==(WORK/"packets"/(doc+".pure")).read_bytes()))
            report[w][str(k)] = dict(files=files, exact=sum(f["exact"] for f in files), point_kl=mean_kl,
                           point_winner_changes=sum(choices[m]!=src[m] for m in choices),choices=choices)
    (RAW/"ranks.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    for w,allk in report.items():
        print(w,[(k,allk[str(k)]["exact"],allk[str(k)]["point_winner_changes"]) for k in ranks])


if __name__=="__main__":
    run()
