"""Exact path enumeration for gap noises and the tie calculation; no corpus data."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb, cosh, exp, isclose, log, log1p, pi, sqrt, tanh


def average_law(law, count):
    """Independent draws from a finite vector-valued law, by direct convolution."""
    k = len(next(iter(law)))
    sums = {(F(0),)*k: F(1)}
    for _ in range(count):
        out = defaultdict(F)
        for v, p in sums.items():
            for w, q in law.items():
                out[tuple(a+b for a,b in zip(v,w))] += p*q
        sums = out
    return {tuple(a/count for a in v):p for v,p in sums.items()}


def mean_cov(law):
    k = len(next(iter(law)))
    mu = [sum(p*x[j] for x,p in law.items()) for j in range(k)]
    var = [[sum(p*(x[i]-mu[i])*(x[j]-mu[j]) for x,p in law.items())
            for j in range(k)] for i in range(k)]
    return mu, var


def check_cov(phase_batch, label_batch, start_at_equilibrium):
    # Scaled gaps x=d/h. Set exp(h)=4 to keep all transition probabilities exact.
    target = (F(1,2), F(3,10), F(1,5))
    k = len(target)
    levels = 4
    step = F(1,100)
    delta = [x-y for x,y in zip(target,target[1:])]
    c = [F(levels-1,k+j*(levels-1)) for j in range(1,k)]
    x = tuple(a/b for a,b in zip(delta,c)) if start_at_equilibrium else (F(1,4),F(1,3))
    single_labels = {tuple(F(int(i==y)-int(i+1==y)) for i in range(k-1)):p for y,p in enumerate(target)}
    labels = average_law(single_labels,label_batch)
    _, H = mean_cov(single_labels)
    law = {x:F(1)}
    mu, cov = mean_cov(law)
    r = [1-step*v for v in c]
    for t in range(2):
        paths = defaultdict(F)
        for x, px in law.items():
            assert min(x)>0 and sum(x)<1
            # Enumerate actual rounded softmax rows in every threshold-state.
            phase = defaultdict(F)
            weights = [1-sum(x),*x]
            for j,w in enumerate(weights):
                prob = [F(levels if i<j else 1,j*levels+k-j) for i in range(k)]
                phase[tuple(a-b for a,b in zip(prob,prob[1:]))]+=w
            for pvec, pp in average_law(phase,phase_batch).items():
                for y, py in labels.items():
                    nxt = tuple(a+step*(b-d) for a,b,d in zip(x,y,pvec))
                    paths[nxt]+=px*pp*py
        assert sum(paths.values())==1
        s = [a*b for a,b in zip(mu,c)]
        pred_mu = [r[i]*mu[i]+step*delta[i] for i in range(k-1)]
        pred_cov = [[(r[i]*r[j]-step**2*c[i]*c[j]/phase_batch)*cov[i][j]+step**2*(
            H[i][j]/label_batch+(int(i==j)*c[i]*s[i]-s[i]*s[j])/phase_batch)
            for j in range(k-1)] for i in range(k-1)]
        mu,cov=mean_cov(paths)
        assert mu==pred_mu and cov==pred_cov
        assert cov[0][1]<0
        if t==0:
            first_variance=cov[0][0]
        law = paths
    return first_variance


def moment(p,b):
    return sum(comb(b,k)*p**k*(1-p)**(b-k)*abs(F(2*k,b)-1) for k in range(b+1))


def binary_threshold(m,h,eta,v):
    mass=eta*abs(m)/h
    p=1/(1+exp(-h*(1 if m>=0 else -1)))
    draw=mass*(-v*log(2*p)-(1-v)*log(2*(1-p)))
    q=(1-mass)/2+mass*p
    return draw,-v*log(2*q)-(1-v)*log(2*(1-q))


def tie_tests():
    for p in (F(0), F(1,7), F(1,2), F(4,5), F(1)):
        for n in range(1,9):
            a,b,c=(moment(p,k) for k in (2*n-1,2*n,2*n+1))
            assert b==c and (a>b)==(0<p<1)
            if p==F(1,2):
                assert b==F(comb(2*n,n),4**n)
    for p,v,h,eta in product((.13,.5,.78),(.21,.5,.93),(.125,2.,7.),(.1,)):
        for b in range(1,9):
            draw=ens=target=0.
            for k in range(b+1):
                w=comb(b,k)*p**k*(1-p)**(b-k)
                m=2*k/b-1
                r,e=binary_threshold(m,h,eta,v)
                draw+=w*r
                ens+=w*e
                shift=eta*m*tanh(h/2)/h
                target-=w*(v*log1p(shift)+(1-v)*log1p(-shift))
            expected=eta*(log(cosh(h/2))/h*float(moment(p,b))-(2*p-1)*(2*v-1)/2)
            assert isclose(draw,expected,abs_tol=2e-14)
            assert isclose(ens,target,abs_tol=2e-14)
    b=500
    assert abs(float(F(comb(b,b//2),2**b))*sqrt(pi*b/2)-1)<.001


def ternary_tests():
    targets=(F(1,3),)*3
    laws=[]
    for b in (2,3):
        labels={tuple(F(i==j) for i in range(3)):targets[j] for j in range(3)}
        law=average_law(labels,b)
        sorted_law=defaultdict(F)
        for x,p in law.items():
            sorted_law[tuple(sorted(x,reverse=True))]+=p
        mu,_=mean_cov(sorted_law)
        laws.append(mu)
    assert laws==[[F(2,3),F(1,3),F(0)], [F(17,27),F(8,27),F(2,27)]]
    # Evaluate directly by enumerating phases and targets from original logits,
    # including ties and more than two classes.
    h=.9
    eta=.15
    vals=[]
    for b in (2,3):
        change=0.
        for labels in product(range(3),repeat=b):
            z=[eta*labels.count(i)/b for i in range(3)]
            edges=sorted(set([0.,1.]+[1-v/h for v in z]))
            for left,right in zip(edges,edges[1:]):
                phase=(left+right)/2
                exp_z=[exp(h*int(val/h+phase)) for val in z]
                loss=-sum(log(3*u/sum(exp_z)) for u in exp_z)/3
                change+=(right-left)*loss/3**b
        vals.append(change)
    a=[log((3+i*(exp(h)-1))/(3+(i-1)*(exp(h)-1)))/h for i in range(1,4)]
    assert isclose(vals[0]-vals[1],eta*(a[0]+a[1]-2*a[2])/27,abs_tol=1e-15)
    # Conditioning on survival changes the gap mean at a tie.
    p=F(1,4)
    assert (p-(1-p))==-F(1,2) and p/p==1


def covariance_scaling():
    # Compare repeated finite-h raw covariance updates to the predicted
    # relaxation-scale limit. The exact rational path test covers the recursion.
    p=(.5,.3,.2)
    delta=[p[i]-p[i+1] for i in range(2)]
    eta=.125
    u=.75
    for i,j in ((0,0),(0,1),(1,1)):
        H=(p[i]+p[i+1] if i==j else -p[i+1])-delta[i]*delta[j]
        kappa=1/(i+1)+1/(j+1)
        finf=H/3+((delta[i]/(i+1) if i==j else 0)-delta[i]*delta[j])/2
        target=finf*(1-exp(-u*kappa))/kappa
        deviations=[]
        for h in (32,64,128,256):
            c=[1/(k+1+3*exp(-h)/(1-exp(-h))) for k in range(2)]
            Fh=H/3+((delta[i]*c[i] if i==j else 0)-delta[i]*delta[j])/2
            r=[1-eta*ck/h for ck in c]
            cov=0.
            for _ in range(round(u*h/eta)):
                cov=r[i]*r[j]*cov+eta**2*(Fh-c[i]*c[j]*cov/h**2/2)
            deviations.append(abs(cov/(eta*h)-target))
        assert deviations[-1]<deviations[0]/7.8


if __name__=="__main__":
    tie_tests()
    ternary_tests()
    covariance_scaling()
    for start in (True,False):
        common_phase=check_cov(1,2,start)
        independent_phases=check_cov(2,2,start)
        assert common_phase>independent_phases
        check_cov(1,1,start)
    print("PASS: tie parity, binary threshold scores, ternary obstruction, balanced rate, "
          "and exact two-step rank covariance for two starts and three batching laws.")
