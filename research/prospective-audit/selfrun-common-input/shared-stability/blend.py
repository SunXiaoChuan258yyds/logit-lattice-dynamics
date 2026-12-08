"""Search the registered interpolation family, retaining every failed row and trial count."""
from basis import HERE, RAW, WORK, WIT, arrays, model, np, physical_row, prob, read, runtime, save, source
import math

GRID=(0.75,0.8,0.85,0.9,0.925,0.95,0.975)

def matched(original,old,ids,d,lam,expected,rt,capped=False):
    tail=np.ones(len(original),bool)
    tail[ids]=False
    idx=np.flatnonzero(tail)
    raw=np.asarray(np.logaddexp(original[idx].astype(float)+np.log1p(-lam),old[idx].astype(float)+np.log(lam)))
    anchor=int(original.argmax())
    torch=rt[0]
    peak=lambda a:float(torch.from_numpy(a).log_softmax(-1)[anchor])
    correct=peak(original)
    threshold=float(original[ids].min())
    lo=-.002
    hi=min(.002,float(np.nextafter(np.float32(threshold),np.float32(-np.inf)))-float(raw.max()))
    if capped:lo,hi=-.125,.125
    trials=[]
    proposal=original.copy()
    def check(vals,action):
        proposal[idx]=vals
        if float(vals.max())>=threshold:
            trials.append([action,"cutoff"])
            return 1
        p=peak(proposal)
        if p==correct:
            good=physical_row(rt,proposal,len(ids))==expected
            trials.append([action,"identical" if good else "peak only"])
            return 0 if good else 2
        trials.append([action,"peak below" if p<correct else "peak above"])
        return 1 if p<correct else -1
    ends={}
    def attempt(shift):
        vals=(raw+shift).astype("<f4")
        if capped: np.minimum(vals,np.nextafter(np.float32(threshold),np.float32(-np.inf)),out=vals)
        status=check(vals,shift)
        if status in (-1,1): ends[status]=(shift,vals.copy())
        return status
    for candidate in (0.,lo,hi):
        if candidate>hi: continue
        if attempt(candidate)==0:return proposal.copy(),trials
    if set(ends)!={-1,1}:return original.copy(),trials
    for _ in range(32):
        a,b=ends[-1][0],ends[1][0]
        shift=(a+b)/2
        if shift==a or shift==b:break
        status=attempt(shift)
        if status==0:return proposal.copy(),trials
        if status==2:break
    low,high=ends[-1][1],ends[1][1]
    for label,order in (("id",np.arange(len(idx))),("objective",np.lexsort((idx,-d[idx])))):
        a,b=0,len(idx)
        while a<=b:
            mid=(a+b)//2
            vals=low.copy()
            vals[order[:mid]]=high[order[:mid]]
            status=check(vals,[label,mid])
            if status==0:return proposal.copy(),trials
            if status==2:break
            if status<0:a=mid+1
            else:b=mid-1
    return original.copy(),trials

def run(capped=False):
    tag="capped-" if capped else ""
    h,z=source()
    h,z=h[12:],z[12:]
    mats,targets,paid=arrays()
    ref=read(WIT/"verified.json")
    rt=runtime()
    ledger={}
    expected=[]
    for i in range(6):
        data=(WORK/"packets"/f"doc{i+7:02d}.pure").read_bytes()[44:]
        stride=len(data)//2
        expected.extend([data[:stride],data[stride:]])
    assert all(physical_row(rt,row,len(ids))==wire for row,ids,wire in zip(z,paid,expected))
    for w,old in targets.items():
        block={}
        a,b=w.split("-")
        for lam in GRID:
            rows=[]; attempts=[]
            for i,row in enumerate(z):
                d=mats[b][i].astype(float)-mats[a][i]
                target,trials=matched(row,old[i],paid[i],d,lam,expected[i],rt,capped)
                rows.append(target);attempts.append(trials)
            y=np.stack(rows)
            head=model(h,z,y)
            executed=np.stack([head(hi,zi) for hi,zi in zip(h,z)])
            equal=bool(np.array_equal(executed.view("<u4"),y.view("<u4")))
            file_ok=[all(physical_row(rt,executed[i],len(paid[i]))==expected[i] for i in (j,j+1)) for j in range(0,12,2)]
            risks={}
            p=prob(executed)
            for n,s in mats.items():
                if n!="teacher":risks[n]=float(np.mean(np.sum(p*(np.log(p)-np.log(prob(s))),axis=1)))
            wanted=[(m,g) for m,g in ref["menus"].items() if w in g["worlds"]]
            gap=min(min(risks[k]-risks[b] for k in m.split("/") if k!=b) for m,_ in wanted)
            key=str(lam)
            block[key]=dict(matched_files=file_ok,changed_rows=int(np.any(y!=z,axis=1).sum()), norm=float(np.linalg.norm(head.decoder)),
                rms=float(np.sqrt(np.mean((executed.astype(float)-z)**2))), oscillation=np.ptp(executed.astype(float)-z,axis=1).tolist(),
                intended_bits=equal,gap=gap,risks=risks,attempts=attempts)
            np.save(RAW/(tag+w+"-"+key+".npy"),y,allow_pickle=False)
            print(w,lam,block[key]["changed_rows"],sum(file_ok),round(block[key]["norm"],5),round(gap,8),flush=True)
        ledger[w]=block
    save(RAW/(tag+"blend.json"),ledger)

if __name__=="__main__":
    import sys
    run("--capped" in sys.argv)
