"""Independent checks on generated arrays only, using exact dyadic dots and Decimal softmax."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codec import PublicMatrix, certified_softmax, contrast_interval, decode, encode


def dec(x):
    return D.from_float(float(x))


def probabilities(values):
    peak = max(values)
    weights = [(v-peak).exp() for v in values]
    total = sum(weights)
    return [v/total for v in weights], peak + total.ln()


def tv(a, b):
    return sum(abs(x-y) for x,y in zip(a,b))/2


class Matrix(PublicMatrix):
    def __init__(self, array, kind):
        if kind == "BF16":
            self.data = (array.astype("<f4").view("<u4") >> 16).astype("<u2")
            # Fraction*power-of-two independently interprets finite BF16 bit fields.
            self.values = []
            for row in self.data:
                vals = []
                for item in row:
                    bits = int(item)
                    s, e, m = 1 - 2*(bits >> 15), (bits >> 7) & 255, bits & 127
                    vals.append(s * Q(m + (128 if e else 0)) * Q(2)**((e or 1)-127-7))
                self.values.append(vals)
        else:
            self.data = array.astype({"F16":"<f2", "F32":"<f4"}[kind])
            self.values = [[Q(float(x)) for x in row] for row in self.data]
        self.vocab, self.width = self.data.shape
        self.info = {"type":kind, "sha256":sha256(self.data.tobytes()).hexdigest()}


def dots(matrix, coefficients):
    h = [Q(float(x)) for x in coefficients]
    return [sum(x*y for x,y in zip(row,h)) for row in matrix.values]


def as_decimal(q):
    return D(q.numerator)/D(q.denominator)


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def check_kind(kind, precision):
    with localcontext() as ctx:
        ctx.prec = precision
        rng = np.random.default_rng(7331)
        v, d = 37, 4
        array = rng.standard_normal((v,d)).astype("<f4")
        array[:,3] = 1
        matrix = Matrix(array, kind)
        binding = "ab"*32
        base = (matrix.rows(range(v)) @ np.array([.75, -3.125, 2.2, 4.])).astype("<f4")
        sampled = np.random.Generator(np.random.PCG64(20261207)).choice(v,6*d,replace=False)
        held = next(i for i in range(v) if i not in sampled)
        off = base.copy()
        off[held] += 18.
        z = np.stack([base, base + np.float32(64), off, np.zeros(v,"<f4")])
        data, rank, _ = encode(matrix,z,binding)
        require(rank==3, "constant column must disappear with the intercept")
        header = struct.Struct("<4sIII32s32s")
        require(len(data)==80+4*(2*d+4), "wire size")
        require(header.unpack_from(data)==(b"PH01",4,v,d,bytes.fromhex(matrix.info["sha256"]),bytes.fromhex(binding)), "header fields")
        center, dr = decode(matrix,data,binding,len(z))
        try:
            decode(matrix,data,binding,len(z)+1)
        except ValueError:
            pass
        else:
            raise AssertionError("self-consistent row count differs from document panel")
        candidates = [rng.normal(0,20,v).astype("<f4") for _ in range(4)]
        candidates += [np.linspace(-700,10,v,dtype="<f4"), np.full(v,8192,dtype="<f4")]
        checked=0
        before=[]
        for i in range(len(z)):
            offset = 80+i*(2*d+4)
            h = np.frombuffer(data,dtype="<f2",count=d,offset=offset)
            r, = struct.unpack_from("<f",data,offset+2*d)
            exact = dots(matrix,h)
            rounded, eta = matrix.reconstruct(h[None,:])
            observed = [Q(float(x)) for x in rounded[0]]
            require(max(abs(a-b) for a,b in zip(exact,observed))<=Q(float(eta[0])), "dot radius")
            target, _ = probabilities(list(map(dec,z[i])))
            exact_center, _ = probabilities(list(map(as_decimal,exact)))
            decoded_center, _ = probabilities(list(map(dec,center[i])))
            require(tv(target,exact_center)<=dec(r), "stored radius misses exact matrix product")
            require(tv(target,decoded_center)<=dec(dr[i]), "decoder radius misses rounded center")
            before.append(r)
            approximate = certified_softmax(center[i])
            for a,b in combinations(candidates,2):
                actual_a = list(map(dec,a))
                actual_b = list(map(dec,b))
                _, za = probabilities(actual_a)
                _, zb = probabilities(actual_b)
                ref = sum(p*(y-x) for p,x,y in zip(target,actual_a,actual_b)) + za-zb
                low,high = contrast_interval(approximate,dr[i],a,b,certified_softmax(a)[2],certified_softmax(b)[2])
                require(dec(low)<=ref<=dec(high), "pair interval misses Decimal reference")
                checked+=1
        require(before[2]>.99, "an unsampled off-subspace perturbation should be detected")
        return checked


def exact_stress():
    raw=np.array([[2.0**62,1.,-2.0**62],[2.0**-140,2.0**-149,0.],
                  [0.,0.,0.],[-3.,4.,5.]], dtype="<f4")
    matrix=Matrix(raw,"F32")
    h=np.array([[1.,1.,1.],[2.0**-24,-2.0**-24,2.0**-24]],dtype="<f2")
    center,eta=matrix.reconstruct(h)
    for i,coeff in enumerate(h):
        expected=dots(matrix,coeff)
        require(all(abs(x-Q(float(y)))<=Q(float(eta[i])) for x,y in zip(expected,center[i])), "cancellation/subnormal dot")
    require(Q(float(raw[1,1]))==Q(2)**-149, "local FP32 subnormal conversion")
    gamma=Q(1,10000)
    above=Q(.0001)
    below=Q(float(np.nextafter(.0001,-np.inf)))
    require((below+above)/2<gamma<above, "threshold and neighbor")
    return 8


if __name__=="__main__":
    tested=sum(check_kind(k,p) for k in ("F16","BF16","F32") for p in (85,130))
    print(f"Independent generated-data checks passed: {tested} pair intervals, 24 stored and decoded radii, {exact_stress()} cancellation/subnormal dot bounds.")
