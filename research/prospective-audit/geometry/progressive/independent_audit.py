"""Independent checks of the seven-logit hierarchy. Python standard library, no model data."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
import hashlib,itertools,json,math,random,struct
from pathlib import Path

def fl(x):return struct.unpack('<f',struct.pack('<f',float(x)))[0]
def fp(x):return D.from_float(x)
def codebits(x):return struct.pack('<f',x).hex()
def writer(z):
    low=max(min(z),fl(max(z)-16));scale=fl(fl(max(z)-low)/65535)
    expterms=[fl(math.exp(fl(a-max(z)))) for a in z]
    exact=sum(map(F.from_float,expterms))
    assert F.from_float(sum(expterms))==exact
    floor=fl(fl(low-max(z))-fl(math.log(sum(expterms))))
    inv=fl(1/scale)
    def quant(x):
        if x<=low:return 0
        magic=fl(fl(inv*fl(x-low))+12582912.)
        return (struct.unpack('<I',struct.pack('<f',magic))[0]&0x7fffff)-0x400000
    return struct.pack('<ff',scale,floor),[quant(x) for x in z]

def results():
    with localcontext() as ctx:
        ctx.prec=80
        N=24;T=61439;s=D(1)/8192;u=D(2)**-24
        assert D(65535)/(1+u)**2>D(65535)-D(1)/64
        assert (D(T)+D('.5'))*u/(1-u)<D(1)/256
        theta=(s*(D(T)+D('.5')+D(1)/256-65535+D(1)/64)).exp()
        C=D('-.00038');L=D(80)
        qa7=D(1)/8;qa1=(C.exp()-1+(1-(-L*theta).exp())*qa7)/(L.exp()-1)
        qa=[qa1]+[(1-qa7-qa1)/5]*5+[qa7]
        v=[D(1)]+[D(0)]*5+[-theta]
        qb=[q*(L*t-C).exp() for q,t in zip(qa,v)]
        assert abs(sum(qa)-1)<D('1e-76') and abs(sum(qb)-1)<D('1e-76')
        A,B=[[fl(q.ln()) for q in side] for side in (qa,qb)]
        assert max(abs(q.ln()) for q in qa+qb)<90
        logpart=lambda z:sum(fp(x).exp() for x in z).ln()
        aa=logpart(A);bb=logpart(B)
        delta=[fp(b)-fp(a)+aa-bb-(L*t-C) for a,b,t in zip(A,B,v)]
        err=max(map(abs,delta));assert err<D(2)**-16
        base=[fl(s*(D(T)+D('.5')-D(1)/256))]+[fl(s*k) for k in [57344,60416,61184,61424,0,65535]]
        h,c=writer(base);P=[fp(x).exp() for x in base];total=sum(P)
        P=[x/total for x in P]
        value=sum(p*t for p,t in zip(P,v))
        bad_lower=L*value-C-D(2)**-16
        good_upper=-L*theta*(1-(-15*s).exp())/(7*N)-C+D(2)**-16
        assert bad_lower>D('.0001') and good_upper< -D('.0001')
        alternatives=[]
        for r,w in enumerate([6,8,12,16],1):
            y=base[:];y[0],y[r]=y[r],y[0]
            hs,cs=writer(y);assert hs==h
            old=[p>>(16-w) for p in c];new=[p>>(16-w) for p in cs]
            prev=[4,6,8,12][r-1]
            assert [p>>(16-prev) for p in c]==[p>>(16-prev) for p in cs] and old!=new
            M=((cs[0]>>(16-w))+1)*(1<<(16-w))-1
            assert M<=T-15
            delta_logits=[fp(b)-fp(a)+aa-bb for a,b in zip(A,B)]
            q=[fp(x).exp() for x in y];com=sum(q)
            realgood=sum(x*y for x,y in zip(q,delta_logits))/com
            realbad=sum(x*y for x,y in zip(P,delta_logits))
            assert (realgood+(N-1)*realbad)/N<=good_upper
            alternatives.append({'first_visible_bits':w,'max_target_code':M,'raw_teacher_codes':cs})
        def payload(code):
            return (h+struct.pack('<8H',*code,0))*4
        all_bad=payload(c)
        hashbook={hashlib.sha256(all_bad*N).hexdigest():None}
        for i in range(N):
            for r,alt in enumerate(alternatives):
                variant=all_bad*i+payload(alt['raw_teacher_codes'])+all_bad*(N-1-i)
                digest=hashlib.sha256(variant).hexdigest()
                assert digest not in hashbook
                hashbook[digest]=[i,r]
        costs=(2,2,4,4);depth=(2,4,8,12)
        assert tuple(math.ceil(7*b/8) for b in costs)==costs
        samples=0
        def ratio(order,n):
            ptr=[0]*n;now=0;num=0
            for i in order:
                r=ptr[i];now+=costs[r];num+=costs[r]*now;ptr[i]+=1
            assert set(ptr)=={4}
            return F(num,n*sum(a*h for a,h in zip(costs,depth)))
        for first in itertools.combinations(range(8),4):
            assert ratio([int(i in first) for i in range(8)],2)==F(41,23)
            samples+=1
        rand=random.Random(112)
        for _ in range(250):
            sequence=list(range(N))*4;rand.shuffle(sequence);assert ratio(sequence,N)==19;samples+=1
        return {'teacher_header_hex':h.hex(),'actual_fp32_logits_A_bits_le':[codebits(x) for x in A],
            'actual_fp32_logits_B_bits_le':[codebits(x) for x in B], 'max_abs_ideal_log_prob':str(max(abs(q.ln()) for q in qa+qb)),
            'exact_candidate_log_ratio_max_error':str(err),'all_bad_gap_uniform_rounding_lower':str(bad_lower),
            'one_good_gap_uniform_rounding_upper':str(good_upper),'base_codes':c,'alternatives':alternatives,
            'examined_chain_orders':samples,'N24_expected_ratio':19,'different_full_payload_hashes':len(hashbook)}
if __name__=='__main__':
    x=results();print(json.dumps(x,indent=2))

