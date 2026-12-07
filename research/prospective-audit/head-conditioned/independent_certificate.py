"""Independent six-bit material certificate: exact fixed-point matrix residuals and decimal endpoint envelopes."""
from decimal import Decimal, localcontext
from fractions import Fraction
import io
import json
import math
from pathlib import Path
import struct

import numpy as np
from reader import BASE,HERE,PublicMatrix,PUBS,candidate_contrast,canonical,digest,prepare,propose,unpack

D=Decimal.from_float
Q=Fraction
BASE_INT=4096


def exact_matmul_scaled(left,right):
    # Both inputs are exact integers. Every matrix product below has integer operands and
    # sum of absolute products below 2^53, so all binary64 partial sums and products are exact.
    # Combine the limbs as Python arbitrary-precision integers.
    shape=(left.shape[0],right.shape[1])
    hi=np.asarray(left,dtype=np.int64)
    right=np.asarray(right,dtype=np.int64)
    sign=np.sign(hi)
    rem=np.abs(hi)
    result=np.zeros(shape,dtype=object)
    factor=1
    if int(np.max(np.abs(right)))*(BASE_INT-1)*left.shape[1]>=2**53:
        raise ValueError("Unverified integer matrix product")
    while rem.any():
        block=((rem%BASE_INT)*sign).astype(float)@right.astype(float)
        result+=factor*block.astype(np.int64).astype(object)
        rem//=BASE_INT
        factor*=BASE_INT
    return result


def real_exp_bounds(t):
    e=t.exp()
    return e.next_minus(),e.next_plus()


def outward_floats(run,depth):
    # Decimal accumulated errors bounded by 10^-60 for the screened magnitudes and 80 significant digits.
    allowance=Decimal("1e-60")
    return run-allowance if depth=="lower" else run+allowance


def compute(freeze=False):
    import hashlib
    cp=json.loads((HERE/"candidate-rows.json").read_bytes())
    tp=json.loads((HERE/"teacher-packets.json").read_bytes())
    source=tp["models"]["teacher"]["rows"][0]
    if source["document"]!="lambada-1632":raise ValueError("Wrong document")
    item=source["bits"]["6"]
    packet=(HERE/"data"/item["file"]).read_bytes()
    if digest(packet)!=item["paid_sha256"]:raise ValueError("Wrong packet")
    eps=struct.unpack("<f",packet[-4:])[0]
    scale,_,code=unpack(packet[:-4],49152,6)
    midpoint=lambda k: Q.from_float(scale)*(k*1024-Q(1,2))
    lq=[midpoint(k)-Q.from_float(scale)/32-16 for k in range(64)]
    uq=[midpoint(k+1)+Q.from_float(scale)/32-16 for k in range(64)]
    ll=np.asarray([float(lq[k]) if k else -np.inf for k in code])
    uu=np.asarray([float(uq[k]) for k in code])
    W=PublicMatrix(BASE/"publisher-transfer/weights/smol135-teacher.gguf")
    A=np.column_stack((W.rows(slice(None)),np.ones(len(code))))
    ints=np.rint(A*2**24).astype(np.int64)
    if not np.array_equal(ints.astype(float)*2**-24,A):raise ValueError("Head differs from exact integer grid")
    order=np.array(sorted(range(len(A)),key=lambda i:hashlib.sha256(f"head-slab-v1|{i}".encode("ascii")).digest()))
    geom=prepare(A,ll,uu,eps,order)
    ids=geom[0]
    B=ints[ids[:A.shape[1]]]
    C=np.rint(np.linalg.inv(B.astype(float)*2**-24)*2**28).astype(np.int64)
    CB=exact_matmul_scaled(C,B)
    mismatch=np.eye(len(C),dtype=np.int64).astype(object)*2**52-CB
    rho=Q(int(max(sum(abs(v) for v in row) for row in mismatch)),2**52)
    if rho>=1:raise ValueError("Anchor did not prove nonsingularity")
    cn=Q(int(np.abs(C).sum(1).max()),2**28)
    # Localize at a dyadic point. A zero-centered anchor was valid but too loose for this certificate.
    x0=geom[2]@(geom[1].T@geom[3])
    xi=np.rint(x0*2**24).astype(np.int64)
    bx=exact_matmul_scaled(xi.reshape(1,-1),B.T)[0]
    bound=max(max(abs(lq[int(code[i])]-Q(int(q),2**48)),abs(uq[int(code[i])]-Q(int(q),2**48)))
              for i,q in zip(ids[:len(C)],bx))
    hbound=Q(int(np.abs(xi).max()),2**24)+cn*(bound+Q.from_float(eps))/(1-rho)
    cs=[]
    for pub in ("bartowski","quantfactory"):
        row=cp["models"][pub]["rows"][0];data=(HERE/"data"/row["row"]).read_bytes()
        if digest(data)!=row["row_sha256"]:raise ValueError("Candidate digest mismatch")
        cs.append(np.load(io.BytesIO(data),allow_pickle=False))
    # Direct minus sign means KL(teacher || second) minus KL(teacher || first).
    data,off=candidate_contrast(*cs)
    artifact=HERE/"six-bit-dual.i64"
    if freeze:
        lm=propose(geom,-data-off[1],ll,uu,eps)
        exponent=min(60,int(math.floor(math.log2(2**50/max(abs(lm))))))
        im=np.rint(lm*2.**exponent).astype("<i8")
    else:
        raw=artifact.read_bytes()
        if digest(raw)!="cb89834bf396d9e756ae9c0574c2dce2c1d92cec1ee0d20caa72bd3eab6f6b6f":
            raise ValueError("Frozen dyadic multiplier digest differs")
        n,exponent=struct.unpack("<II",raw[:8])
        im=np.frombuffer(raw[8:],dtype="<i8")
        if n!=len(ids) or len(im)!=n or exponent>60:raise ValueError("Invalid dual coefficients")
    residue=exact_matmul_scaled(im.reshape(1,-1),ints[ids])[0]
    residual=Q(sum(abs(x) for x in residue),2**(exponent+24))
    mass=Q(sum(abs(int(x)) for x in im),2**exponent)
    penalty=residual*hbound+Q.from_float(eps)*mass
    lam=dict(zip(ids,map(int,im)))
    with localcontext() as ctx:
        ctx.prec=80
        def dec(x):return Decimal(x.numerator)/Decimal(x.denominator)
        left=list(map(dec,lq));right=list(map(dec,uq))
        exp_l=[real_exp_bounds(v) for v in left]
        exp_u=[real_exp_bounds(v) for v in right]
        # Verify candidate log normalizers independently with Decimal exp/log and outward guards.
        partitions=[]
        for z in cs:
            top=float(max(z))
            if min(z)<-4096 or top>4096:raise ValueError("Numerical magnitude guard")
            mass_z=sum(((D(float(x))-D(top)).exp() for x in z),Decimal(0))
            partitions.append(D(top)+mass_z.ln())
        off_exact=partitions[1]-partitions[0]-Decimal("1e-60")
        acc=Decimal(0);den_hi=Decimal(0)
        for i,codeword in enumerate(code):
            k=int(codeword);sl=Decimal(lam.get(i,0))/Decimal(2**exponent)
            c=D(float(cs[0][i]))-D(float(cs[1][i]))+off_exact-Decimal("0.0001")
            den_hi+=exp_u[k][1]
            if k==0:
                if sl:raise ValueError("Unexpected clipped multiplier")
                val=Decimal(0) if c>=0 else c*exp_u[k][1]
            elif c<=0:
                val=min(c*exp_l[k][1]-sl*left[k],c*exp_u[k][1]-sl*right[k])
            elif sl<=0:
                val=c*exp_l[k][0]-sl*left[k]
            else:
                r=(sl/c).ln()
                if r<=left[k]:val=c*exp_l[k][0]-sl*left[k]
                elif r>=right[k]:val=c*exp_u[k][0]-sl*right[k]
                else:val=sl*(1-r)
            acc+=val
        total=outward_floats(acc-dec(penalty),"lower")
        den_hi=outward_floats(den_hi,"upper")
        if total<=0:
            raise ValueError(f"Independent material certificate failed: numerator={acc} penalty={float(penalty)} H={float(hbound)} residual={float(residual)} eps={eps} L1={float(mass)}")
        answer=outward_floats(Decimal("0.0001")+total/den_hi,"lower")
        result={"document":source["document"],"bits":6,"orientation":"KL(teacher||QuantFactory)-KL(teacher||bartowski)",
            "exact_anchor_contraction":str(rho),"hidden_maximum_upper":math.nextafter(float(hbound),math.inf),
            "dual_fraction_bits":exponent,"exact_affine_residual_l1":str(residual),"weighted_penalty_upper":math.nextafter(float(penalty),math.inf),
            "signed_numerator_lower":str(total),"KL_gap_lower":str(answer),"threshold":"0.0001",
            "candidate_partitions":"80-digit decimal; independent exact integer residual and anchored inverse"}
        if freeze:
            if canonical(result)!=(HERE/"six-bit-independent.json").read_bytes():
                raise ValueError("Proposed coefficients differ from the original independent witness")
            with artifact.open("xb") as f:f.write(struct.pack("<II",len(ids),exponent)+im.tobytes())
        return result


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--verify",action="store_true");p.add_argument("--freeze-dual",action="store_true");a=p.parse_args()
    result=compute(a.freeze_dual);data=canonical(result);out=HERE/"six-bit-independent.json"
    if a.verify or a.freeze_dual:
        if out.read_bytes()!=data:raise ValueError("Independent certificate differs")
    else:
        with out.open("xb") as f:f.write(data)
    print(digest(data),result["KL_gap_lower"])
