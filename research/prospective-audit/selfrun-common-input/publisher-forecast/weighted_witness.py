"""After dense reveal, enumerate all two-position purchase weights for the two fixed physical worlds."""
import importlib.util
from fractions import Fraction
from pathlib import Path
import tempfile

from study import (HERE, RAW, STUDY, admitted, certify, digest, framehash, getrows, matrix,
                   np, partitions, r, read, read_packet, rounding, runtime, save, write_packet)
from native_ops import binding

G = Fraction(1,10000)


def weighted(xs,t):
    return t*Fraction(xs[0])+(1-t)*Fraction(xs[1])


def sweep():
    binding(HERE/"witness.json","180577c")
    audit = read(HERE/"witness.json")
    fam, d = audit["family"],audit["document"]
    a,b = audit["menu"]
    key = a+"/"+b
    frame = read(HERE/"frame.json")[fam]
    orig = read(HERE/"prediction.json")["documents"][fam][d]["seal"]
    records = getrows(fam,"pure",d,frame,orig)
    j = [v["id"] for v in frame["rows"]["documents"]].index(d)
    ix = slice(2*j,2*j+2)
    ref = matrix(fam,"teacher",read(HERE/"teacher-capture.json"))[ix]
    cap = read(HERE/"candidates-capture.json")
    mat = {n:matrix(fam,n,cap)[ix] for n in (a,b)}
    srcpath = STUDY/"heldout-layout/real-menu-witness/search.py"
    spec = importlib.util.spec_from_file_location("frozen_recipe",srcpath)
    search = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(search)
    rows = []
    for i,(ids,_,_) in enumerate(records):
        order = search.ordered(ref[i],ids,mat[a][i].astype(float)-mat[b][i].astype(float))
        rows.append(search.construct(ref[i],ids,order,audit["recipe"][i]["recipe"]))
    env = runtime()
    parts = partitions(mat)
    endpoints,systems = {Fraction(0),Fraction(1)},{}
    raw = {}
    def system(n, bounds):
        out = {}
        raw[n] = {k:[[str(Fraction(t)) for t in interval] for interval in v] for k,v in bounds.items()}
        for typ,intervals in bounds.items():
            for k,sgn in ((0,1),(1,-1)):
                vec = tuple(Fraction(interval[k])*sgn for interval in intervals)
                out[(typ,k)] = vec
                if vec[0]!=vec[1]:
                    for target in [G,-G]:
                        x = (target-vec[1])/(vec[0]-vec[1])
                        if 0<x<1:
                            endpoints.add(x)
        systems[n] = out
    with r.compiled_writer(r.WRITER,r.ZIG) as (emit,prov):
        assert admitted(prov)
        rounding()
        for name,z in [("reference",ref),("alternative",np.stack(rows))]:
            w = audit["outcomes"][name]
            assert search.sha(z.tobytes())==w["teacher_rows_sha256"]
            scores = w["dense"]["row_kl"]
            dense_rows = [[Fraction(l[0])-Fraction(u[1]),Fraction(l[1])-Fraction(u[0])]
                          for l,u in zip(scores[a],scores[b],strict=True)]
            system(name+"_dense",{"direct":dense_rows})
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                for k in ["pure","mixed"]:
                    n = name+"_"+k
                    seal = write_packet(folder,k,d,z,z.shape[1],framehash(frame),env,emit)
                    assert seal == w["wire"][k]
                    if k=="pure":
                        assert (folder/(d+".pure")).read_bytes()==(RAW/fam/"packets"/(d+".pure")).read_bytes()
                    pack = read_packet(folder,k,d,2,z.shape[1],framehash(frame),seal)
                    box = certify(k,pack,mat,{key:(a,b)},parts,True)
                    banks = {"base":box["row_base"][key]}
                    if key in box["row_header"]:
                        banks["header"]=box["row_header"][key]
                    system(n,banks)
    def interval(name,x):
        s = systems[name]
        return [max(weighted(vec,x) for (_,k),vec in s.items() if k==0),
                -max(weighted(vec,x) for (_,k),vec in s.items() if k==1)]
    def tests(x):
        true0,true1 = interval("reference_dense",x),interval("alternative_dense",x)
        m0,m1 = interval("reference_mixed",x),interval("alternative_mixed",x)
        truth = true0[0]>G and true1[1]<-G
        return dict(disjoint_truth=truth,source_mixed_and_disjoint=truth and m0[0]>G,
                    both_mixed_and_disjoint=truth and m0[0]>G and m1[1]<-G)
    segments = {k:[] for k in tests(Fraction(0))}
    values = sorted(endpoints)
    for left,right in zip(values,values[1:]):
        conditions = tests((left+right)/2)
        for k,yes in conditions.items():
            if yes:
                if segments[k] and segments[k][-1][1]==left and tests(left)[k]:
                    segments[k][-1][1]=right
                else:
                    segments[k].append([left,right])
    intervals = {k:[dict(exact=[str(a),str(b)],approx=[float(a),float(b)],
                         included=[tests(a)[k],tests(b)[k]]) for a,b in v] for k,v in segments.items()}
    # Exhaustively choose the simplest rational strictly inside the two-sided interval, if any,
    # else the simplest rational in the one-sided interval. All intervals are retained.
    metric = "both_mixed_and_disjoint" if intervals["both_mixed_and_disjoint"] else "source_mixed_and_disjoint"
    sample = next(Fraction(n,m) for m in range(1,10001) for n in range(m+1) if tests(Fraction(n,m))[metric])
    return dict(post_reveal=True, first_position_weight=str(sample), sample_interval=metric, phase=intervals,
                signed_bounds_at_sample={n:[float(v) for v in interval(n,sample)] for n in systems},
                signed_bounds_at_one_half={n:[float(v) for v in interval(n,Fraction(1,2))] for n in systems},
                endpoint_convention="exact rational arithmetic on outward row intervals; lower > gamma and upper < -gamma",
                raw_row_intervals=raw, input_witness_sha256=digest(HERE/"witness.json"))


if __name__=="__main__":
    save(HERE/"weighted-witness.json",sweep())

