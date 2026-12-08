"""Exact finite-population decision calculations. No data source is accessed here."""
from fractions import Fraction as Fr


LOOKS=(8,16,32,64,128,256)


def crossing(obs,total,n,limit,side):
    """Does the direction reject this hypothesized total at capital 40?"""
    seen=sum(obs)
    if total<seen+(n-len(obs))*13:
        return side=="above"
    if total>seen+(n-len(obs))*limit:
        return side=="below"
    # Try outward-rounded 52-bit fixed point first. It encloses the exact
    # rational product. Only a threshold-straddling interval needs big ratios.
    precision=1<<52
    lo=hi=precision
    s=0
    for j,x in enumerate(obs):
        mu=Fr(total-s,n-j)
        if side=="below":
            if mu==limit:
                if x!=limit:return True
                factor=1
            else:
                factor=Fr(1,10)+Fr(9,10)*Fr(limit-x,limit-mu)
        else:
            factor=Fr(1,10)+Fr(9,10)*Fr(x,mu)
        factor=Fr(factor)
        numerator,denominator=factor.as_integer_ratio()
        lo=lo*numerator//denominator
        hi=(hi*numerator+denominator-1)//denominator
        s+=x
    if lo>=40*precision:return True
    if hi<40*precision:return False
    capital=Fr(1)
    s=0
    for j,x in enumerate(obs):
        mu=Fr(total-s,n-j)
        if side=="below":factor=1 if mu==limit else Fr(1,10)+Fr(9,10)*Fr(limit-x,limit-mu)
        else:factor=Fr(1,10)+Fr(9,10)*Fr(x,mu)
        capital*=factor
        s+=x
    return capital>=40


def choose(observations,q,n,framing,limit,k,setup,method):
    if k==1:
        return dict(action="retain",rows=0,bill=0,accessed_row_bytes=0,estimator="structural",trace=[])
    samples=[]
    bill=setup
    trace=[]
    for j,(e,read) in enumerate(observations,1):
        samples.append(e)
        bill+=read
        if j not in (LOOKS if method=="certificate" else (32,)):
            continue
        h=max(Fr(bill),Fr(q+bill,k))
        buy_total=q-h-framing
        keep_total=Fr((k-1)*q,k)-framing
        if method=="certificate":
            buy=crossing(samples,buy_total,n,limit,"below")
            keep=crossing(samples,keep_total,n,limit,"above")
        else:
            estimated=Fr(n*sum(samples),j)
            buy=estimated<buy_total
            keep=estimated>keep_total
        if buy and keep:
            # Opposite confidence ends crossed at the same look. Abstain.
            outcome="wait"
        elif buy:outcome="convert"
        elif keep:outcome="retain"
        else:outcome=None
        trace.append(dict(rows=j,spent=bill,buy=buy,keep=keep,packet_sum=sum(samples)))
        if outcome or method!="certificate" or j==LOOKS[-1]:
            return dict(action=outcome or "wait",rows=j,bill=bill,accessed_row_bytes=bill-setup,
                        estimator=method,trace=trace)
    raise ValueError("Fewer observations than the registered cap")


def value(action,q,e,k):
    delta=q-e
    if action=="convert":return k*delta-q
    if action=="wait":return max(0,(k-1)*delta-q) if k>1 else 0
    if action=="retain":return 0
    raise ValueError(action)


def outcomes(decision,q,e,k):
    gross=value(decision["action"],q,e,k)
    oracle=max(0,value("convert",q,e,k))
    lag=value("wait",q,e,k)
    return dict(net_saved=gross-decision["bill"],oracle_regret=oracle-gross+decision["bill"],
                wrong_or_deferred_opportunity=oracle-gross,pilot_bill=decision["bill"],
                net_over_wait=gross-decision["bill"]-lag,oracle_saved=oracle,wait_saved=lag)
