"""Small exhaustive variance/rounding fixtures and an independent physical reader cross-check."""
import argparse
import ctypes
from fractions import Fraction as F
from itertools import product
import os
from pathlib import Path
import struct

from evaluate import dot_counts
from score_archive import score
from writer import CROSS,D,FILES,HERE,MASS_UNIT,Q,RAW,V,counts,kernel,levels,load,nearest,np,packet,read,save,sha,stream


def fixtures():
    # At -16 exactly the coordinate is omitted. The next FP32 value toward zero is active.
    ucrt = ctypes.CDLL(str(Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll"))
    ucrt.expf.argtypes,ucrt.expf.restype = [ctypes.c_float],ctypes.c_float
    ucrt.log.argtypes,ucrt.log.restype = [ctypes.c_double],ctypes.c_double
    with kernel() as (extract,normalizer,_):
        raw = struct.pack("<ff4H",2**-20,-16,0,1,2,65535)
        obtained = extract(raw,3)
        assert obtained.tolist() == [0,ucrt.expf(-16+2**-20),ucrt.expf(-16+2**-19)]
        assert normalizer(np.full(4,100,dtype="<f4")) == float(np.float32(100+np.float32(ucrt.log(4))))
    # Every quarter-grid rounding law is enumerated, independently of a PRNG.
    probabilities = np.array([2**-8,2**-9,3*2**-9,0],dtype=np.float32)
    ids,_,total,base,r = levels(probabilities)
    weights = [F(float(probabilities[i])) for i in ids]
    frac = [F(int(v),D) for v in r]
    if frac != [F(1,2),F(1,4),F(3,4)] or F(total,MASS_UNIT) != sum(weights):
        raise AssertionError("Incorrect dyadic counts or exact mass")
    zA,zB = [-3,0,5,11],[-1,4,7,2]
    a,b = [F(min(z)+max(z),2) for z in (zA,zB)]
    ca,cb = F(12),F(9)
    coeff = [(zB[i]-b)-(zA[i]-a) for i in ids]
    expected = sum(p*((ca-zA[i])-(cb-zB[i])) for i,p in zip(ids,weights))
    outcomes = []
    for mask in product((0,1),repeat=3):
        chance = F(1)
        for bit,u in zip(mask,frac):
            chance *= u if bit else 1-u
        approx = sum(weights)*((ca-a)-(cb-b))
        approx += sum((int(k)+bit)*x for k,bit,x in zip(base,mask,coeff))/Q
        outcomes.append((approx,chance))
    assert sum(x*u for x,u in outcomes) == expected
    assert sum(u*(x-expected)**2 for x,u in outcomes) == sum(u*(1-u)*(z/Q)**2 for u,z in zip(frac,coeff))
    assert np.array_equal(nearest(np.array([2,3],dtype="u8"),np.array([D//2]*2,dtype="u8")),[2,4])
    one = counts(stream(3,9),base,r,2)
    rng = stream(3,9)
    assert np.array_equal(one,np.vstack([counts(rng,base,r,1),counts(rng,base,r,1)]))
    for k in [np.array([2**60,-2**59],dtype="i8"), np.array([-2**93,2**85],dtype=object)]:
        y = np.array([[100000,200000],[1,3]],dtype="i8")
        assert dot_counts(y,k).tolist() == [sum(int(i)*int(j) for i,j in zip(row,k)) for row in y]
    # Dense branch and a zero-positive sparse row both have valid headers.
    assert packet(0,np.array([],int),np.array([],int))[16] == 0
    dense = ((np.arange(V,dtype="u4") % 2)*100000 + 1)
    assert packet(MASS_UNIT,np.arange(V),dense)[16] == 1
    for index,name in enumerate(FILES):
        buf = bytearray((HERE/name).read_bytes())
        assert read(buf)[0] == index
        buf[10] ^= 4
        try:
            read(buf)
        except ValueError:
            pass
        else:
            raise AssertionError("Integrity failure was accepted")
    print("Exhaustive dyadic expectation/variance, nearest ties, stream blocks, both codecs, wide integer dot and corruption checks passed.")


def physical():
    path = HERE/("results.json" if (HERE/"results.json").exists() else "partial.json")
    receipt = load(path)
    names = [name for pair in receipt["pairs"] for name in pair["pair"]]
    inputs = [(CROSS/"forwards"/(n+".json"),RAW/"candidate-rows"/n) for n in names]
    comparisons = []
    for index,key in enumerate(["physical_first","physical_nearest"]):
        values = dict(zip(names,score(HERE/FILES[index],inputs)))
        for row in receipt["pairs"]:
            a,b = row["pair"]
            rec = row[key]["contrast"]
            assert values[a]-values[b] == F(int(rec["numerator"]),int(rec["denominator"]))
            comparisons.append(dict(archive=FILES[index],pair=[a,b],numerator=rec["numerator"],denominator=rec["denominator"]))
            print(key,a,b,float(values[a]-values[b]),flush=True)
    if receipt["status"] == "complete":
        save(HERE/"verification.json",dict(result_sha256=sha(path.read_bytes()),checked_exact_physical_contrasts=comparisons))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--physical",action="store_true",help="Also read actual count archives against each registered ready menu.")
    args = parser.parse_args()
    fixtures()
    if args.physical:
        physical()

