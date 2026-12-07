"""Exact integer knapsack bounds and an optional exhaustive search for the cheapest certificate."""
from itertools import product
import numpy as np

COST=(0,1,2,4,6)
S=1<<40

def find(raw,nrows,initial_assignment,limit=180000):
    upp=np.asarray(raw,dtype=np.int64)
    docs,_,k=upp.shape
    threshold=nrows*S//10000
    gain=upp[:,:1,:]-upp
    if np.min(gain)<0:raise ValueError('Unnested integer upper bounds')
    need=upp[:,0,:].sum(axis=0)-threshold
    def check(assignment):
        u=upp[np.arange(docs),assignment].sum(0)
        return all(10000*int(a)<=nrows*S for a in u)
    def price(a):return sum(COST[i] for i in a)
    allmax=[4]*docs
    if not check(allmax):return {'censored':True}
    incumbent=list(map(int,initial_assignment))
    if not check(incumbent):incumbent=allmax
    if check([0]*docs):return {'lower_units':0,'upper_units':0,'exact':True,'assignment':[0]*docs,'nodes':0}
    cap=price(incumbent)
    # Every direction supplies a valid inequality by nonnegative combination of rival constraints.
    vals=(0,1,2,4,8,16)
    directions=[a for a in product(vals,repeat=k) if max(a) and min(x for x in a if x)>0 and 1 in a]
    W=np.array(directions,dtype=np.int64)
    largest=max(abs(int(v)) for v in np.r_[upp.ravel(),need,gain.ravel()])
    if largest*max(int(W.sum(1).max()),1)*docs*4>=2**63:raise OverflowError('Use wider integer arithmetic')
    rank=sorted(range(docs),key=lambda i:-max(gain[i,-1,j]/max(1,int(need[j])) for j in range(k) if need[j]>0))
    g=gain[rank];wg=g@W.T
    # dp[i,b,h] = largest improvement in direction h from suffix i at cost at most b.
    dp=np.zeros((docs+1,cap+1,len(W)),dtype=np.int64)
    for i in reversed(range(docs)):
        dp[i]=dp[i+1]
        for level,c in enumerate(COST[1:],1):
            if c<=cap:dp[i,c:]=np.maximum(dp[i,c:],dp[i+1,:cap+1-c]+wg[i,level])
    required=W@need
    allowed=np.array([np.all(dp[0,b]>=required) for b in range(cap+1)])
    low=int(np.flatnonzero(allowed)[0])
    if low:
        cut=int(np.flatnonzero(dp[0,low-1]<required)[0])
        lower_witness={'budget':low-1,'weights':W[cut].tolist(),'upper_weighted_gain':int(dp[0,low-1,cut]),'required_weighted_gain':int(required[cut])}
    else:lower_witness=None
    # Reconstruct the optimal single-direction packing for hard competitors.
    if low<cap:
        for idx in np.argsort((dp[0,low]-required)/np.maximum(1,np.abs(required)))[:min(22,len(W))]:
            b=low;a=[0]*docs
            for i in range(docs):
                for lev,c in enumerate(COST):
                    if c<=b and dp[i,b,idx]==wg[i,lev,idx]+dp[i+1,b-c,idx]:
                        a[rank[i]]=lev;b-=c;break
            if check(a):incumbent=a;cap=price(a);break
    visits=0;exclusions=[];interrupted=False
    class Cutoff(Exception):pass
    def dfs(i,b,remaining):
        nonlocal visits
        visits+=1
        if visits>limit:raise Cutoff()
        if np.all(remaining<=0):return [0]*(docs-i)
        if i>=docs or b<=0 or np.any(dp[i,b] < W@remaining):return None
        pool=[]
        for lvl,c in enumerate(COST):
            if c>b:continue
            r=remaining-g[i,lvl];cap_rem=dp[i+1,b-c]
            req=W@r
            if np.any(cap_rem<req):continue
            key=max(req/np.maximum(1.,cap_rem))
            pool.append((key,c,lvl,r))
        for _,c,lvl,r in sorted(pool,key=lambda q:(q[0],q[1])):
            solution=dfs(i+1,b-c,r)
            if solution is not None:return [lvl]+solution
        return None
    for budget in range(low,cap):
        prior=visits
        try:solution=dfs(0,budget,need)
        except Cutoff:
            interrupted=True;break
        if solution is not None:
            a=[0]*docs
            for i,lvl in enumerate(solution):a[rank[i]]=lvl
            assert check(a) and price(a)<=budget
            incumbent=a;break
        exclusions.append({'budget':budget,'complete_search_nodes':visits-prior})
        low=budget+1
    high=price(incumbent)
    assert low<=high and check(incumbent)
    return {'lower_units':low,'upper_units':high,'exact':low==high,'assignment':incumbent,
            'final_upper_ticks':upp[np.arange(docs),incumbent].sum(0).tolist(),'integer_threshold':threshold,
            'directional_lower_bound_witness':lower_witness,'explicitly_rejected_budgets':exclusions,
            'nodes':visits,'node_limit':limit,'interrupted':interrupted,'dp_directions':len(W)}

