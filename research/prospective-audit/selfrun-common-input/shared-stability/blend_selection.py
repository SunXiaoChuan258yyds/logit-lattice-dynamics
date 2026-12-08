"""Enumerate the breakpoints of a row-separable gain minus squared-change search."""
from basis import RAW, WIT, arrays, model, np, prob, read, save, source
from blend import GRID
import itertools

def run():
    h,z=source();h,z=h[12:],z[12:]
    mats,_,_=arrays()
    old=read(WIT/"verified.json")
    results={}
    for w in ("ddd-dug","ugd-udg"):
        left,right=w.split("-")
        d=np.log(prob(mats[right]))-np.log(prob(mats[left]))
        base=float(np.mean(np.sum(prob(z)*d,axis=1)))
        labels=["source"]+[pre+str(g) for pre in ("","capped-") for g in GRID]
        by=[z]+[np.load(RAW/(pre+w+"-"+str(g)+".npy"),allow_pickle=False) for pre in ("","capped-") for g in GRID]
        g=np.stack([np.sum((prob(q)-prob(z))*d,axis=1) for q in by]).T
        c=np.stack([np.sum((q.astype(float)-z)**2,axis=1) for q in by]).T
        prices={0.}
        for row in range(12):
            for a,b in itertools.combinations(range(len(by)),2):
                if c[row,a]!=c[row,b]:
                    price=(g[row,a]-g[row,b])/(c[row,a]-c[row,b])
                    if price>0:prices.add(price)
        sorted_p=sorted(prices)
        prices.update((a+b)*.5 for a,b in zip(sorted_p,sorted_p[1:]))
        choices={tuple([i]*12) for i in range(len(by))}
        choices.update(tuple(np.argmax(g-k*c,axis=1)) for k in prices)
        comps=[]
        lefts,sd,vr=np.linalg.svd(h.astype(float),full_matrices=False)
        inv=(lefts/sd**2)@lefts.T
        # Compute true minimum-norm fit via the residual row Gram matrix.
        deltas=np.stack([v.astype(float)-z for v in by]).transpose(1,0,2)
        gram=np.empty((12,12,len(by),len(by)))
        for i in range(12):
            for j in range(12):gram[i,j]=deltas[i]@deltas[j].T
        for choice in sorted(choices):
            gap=base+float(np.mean(g[np.arange(12),choice]))
            norm=float(np.sqrt(max(0,sum(inv[i,j]*gram[i,j,choice[i],choice[j]] for i in range(12) for j in range(12)))))
            comps.append(dict(rows=[labels[k] for k in choice],gap=gap,norm=norm))
        valid=[(obj,choice) for obj,choice in zip(comps,sorted(choices)) if obj["gap"]>.00010001]
        if valid:
            obj,ch=min(valid,key=lambda p:p[0]["norm"])
            y=np.stack([by[k][i] for i,k in enumerate(ch)])
            use=model(h,z,y)
            assert abs(np.linalg.norm(use.decoder)-obj["norm"])<1e-7
            np.savez(RAW/(w+"-winner.npz"),basis=use.basis,decoder=use.decoder)
            np.save(RAW/(w+"-winner.npy"),y)
            best=obj
        else:best=None
        results[w]=dict(best=best,panels=comps)
        print(w,"best",best,flush=True)
    save(RAW/"selection.json",results)

if __name__=="__main__":run()
