"""New native inference, byte-level packet check and interval risks on selected heads."""
from basis import RAW,WIT,WORK,SharedHead,arrays,bm,digest_file,native_state,np,prob,read,runtime,save,source,verifier
import hashlib

def run(forward):
    selected=read(RAW/"selection.json")
    heads={w:SharedHead.load(RAW/(w+"-winner.npz"),np.float64) for w,x in selected.items() if x["best"]}
    out={w:[] for w in heads}
    def process(h,z):
        for i in range(len(h)):
            for w,head in heads.items():out[w].append(head(h[i],z[i]))
    if forward:
        native_state.RAW=RAW
        native_state.perform(process)
        for w,values in out.items():
            np.save(RAW/(w+"-fresh.npy"),np.stack(values))
        return
    out={w:np.load(RAW/(w+"-fresh.npy"),allow_pickle=False) for w in heads}
    _,src=source()
    m,_,_=arrays()
    meta=read(WIT.parent/"lfm350-packets.json")
    old=read(WIT/"verified.json");rt=runtime()
    results={}
    for w in heads:
        a=np.stack(out[w]);y=a[12:];f=RAW/(w+"-winner.npy")
        assert np.array_equal(y.view("<u4"),np.load(f).view("<u4"))
        diff=a.astype(float)-src
        files=[]
        for i in range(12):
            doc=f"doc{i+1:02d}"; file=RAW/(w+"-"+doc+".pure")
            rec,_=bm.write_doc(file,"pure",doc,[2*i,2*i+1],65536,meta["rows_sha256"],a,None,rt)
            given=WORK/"packets"/(doc+".pure")
            assert digest_file(given)==meta["files"][doc]["pure"]["sha256"]
            files.append(dict(**rec,identical=file.read_bytes()==given.read_bytes()))
        assert all(f["identical"] for f in files[6:])
        kl=verifier.losses({w:y.astype(float)},{k:m[k].astype(float) for k in m if k!="teacher"})[w]
        menus={}
        for name,rec in old["menus"].items():
            actions=sorted(name.split("/"),key=lambda k:kl[k][0])
            win=actions[0]
            margin=min(float(np.nextafter(kl[g][0]-kl[win][1],-np.inf)) for g in actions[1:])
            assert margin>.0001
            menus[name]=dict(winner=win,lower_gap=margin)
        stats={}
        for key,sl in (("rfc",slice(12,24)),("python",slice(0,12))):
            v=diff[sl]
            stats[key]=dict(rms=float(np.sqrt(np.mean(v*v))),row_rms=np.sqrt(np.mean(v*v,axis=1)).tolist(),
                row_oscillation=np.ptp(v,axis=1).tolist(), tv_mean=float(np.abs(prob(a[sl])-prob(src[sl])).sum(axis=1).mean()/2),
                top1_changed=int((a[sl].argmax(1)!=src[sl].argmax(1)).sum()))
        results[w]=dict(parameters_sha256=digest_file(RAW/(w+"-winner.npz")),output_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
            files=files,selected=selected[w]["best"],stats=stats,menus=menus,certified_kl=kl)
        print(w,stats,flush=True)
    save(RAW/"verified.json",results)

if __name__=="__main__":
    import sys
    run("--forward" in sys.argv)
