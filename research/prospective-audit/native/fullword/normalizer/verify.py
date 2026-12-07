"""Read only the published mass endpoints, per-position certificates and arithmetic receipts."""
import ast
from decimal import Decimal, localcontext
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

import numpy as np
from normalizer import HEADER, MAGIC, MassSupport, certified_mass, exp_hat, header_radius
from normalizer import header_mass
import ucrt_log
import verify_contract

HERE = Path(__file__).resolve().parent
E = HERE/"evidence"


def read(path):
    return json.loads(path.read_bytes())


def demand(value):
    if not value:
        raise ValueError("Published normalizer check failed")


def vertices(lo, hi, L, U):
    # Vertices of a box intersected with two parallel half spaces have at
    # most one coordinate strictly between its two endpoints.
    for v in product(*zip(lo, hi)):
        if L <= sum(v) <= U:
            yield v
        for j in range(len(v)):
            rest = sum(v)-v[j]
            for endpoint in (L, U):
                x = endpoint-rest
                if lo[j] <= x <= hi[j]:
                    yield (*v[:j], x, *v[j+1:])


def small_exact_programs():
    r = Random(2026120724)
    comparisons = 0
    for case in range(225):
        n = 2+case%4
        lo = [F(r.randrange(5), 8) for _ in range(n)]
        lo[0] += F(1,8)
        hi = [x+F(r.randrange(9), 8) for x in lo]
        d = [F(r.randrange(-15,16), 4) for _ in lo]
        if case%7 == 0:
            d = [-abs(x) for x in d]
        if case%11 == 0:
            d = [F(-7,8)]*n
        if case%3 == 0:
            L,U = sum(lo),sum(hi)
        else:
            t = sorted(r.choices(range(9),k=2))
            L,U = [sum(lo)+(sum(hi)-sum(lo))*F(x,8) for x in t]
        corners = list(vertices(lo,hi,L,U))
        for sign in (1,-1):
            y = [sign*x for x in d]
            exact = max(sum(q*t for q,t in zip(y,v))/sum(v) for v in corners)
            arr = np.array(y,dtype=np.float64)
            outer = MassSupport(arr,np.array(lo,float),np.array(hi,float),np.argsort(-arr)).upper((float(L),float(U)))
            demand(outer is not None and exact <= F(outer) <= exact+F(1,10**9))
            comparisons += 1
    with localcontext() as ctx:
        ctx.prec = 90
        for data in ([0], [1.25,1.25], [-128.,-80.,0.,16.],[-144.,-64.00001,-64.,-.001,0.], [4096.,-4096.,4094.]):
            z = np.array(data,"<f4")
            a,b,_ = certified_mass(z)
            floor = max(z.min(),np.float32(z.max()-np.float32(16)))
            D = lambda v: Decimal.from_float(float(v))
            vals = [(D(x)-D(floor)-16).exp() for x in z]
            demand(D(a) <= sum(x.next_minus() for x in vals) <= sum(x.next_plus() for x in vals) <= D(b))
    return comparisons


def published():
    p = E/"qwen16-total.bin"
    raw = p.read_bytes()
    writer = read(E/"writer.json")
    stage = read(E/"supplemental-reader.json")
    head = read(E/"ucrt-header-reader.json")
    dense = read(HERE.parents[2]/"qwen-stress/results/results.json")
    sample = dense["per_article_dense_kl"]
    s, n, v, native = HEADER.unpack_from(raw)
    demand((s,n,v)==(MAGIC,96,248320) and len(raw)==48+96*8==writer["file_bytes"])
    demand(native.hex()==writer["native_sha256"]==stage["native_sha256"]==head["native_sha256"])
    demand(sha256(raw).hexdigest()==writer["sidecar_sha256"]==stage["sidecar_sha256"])
    demand(writer["teacher_sha256"]==dense["teacher_sha256"])
    wire = np.frombuffer(raw,dtype="<f4",offset=HEADER.size).reshape(n,2)
    demand(np.isfinite(wire).all() and np.all(wire[:,0]>0.) and np.all(wire[:,0]<=wire[:,1]))
    conditional = read(E/"header-conditional.json")
    cases = 0
    for receipt in (stage,head,conditional):
        demand(receipt["orientation"]==["rom","static"] and len(receipt["rows_observed"])==n)
        demand(receipt["teacher_packet_bytes"]==44+n*(8+2*v)+(len(raw) if receipt is stage else 0))
        for name, bounds in receipt["mean_signed_pair_bounds"].items():
            rows = receipt["rows_observed"]
            if name != "supplemental":
                _,_,exp_error,_,log_error = name.split("_")
                demand(receipt["header_log_mass_radii"][name]==header_radius(float(exp_error),float(log_error),v))
            exact = []
            grouped = {}
            for i,row in enumerate(rows):
                demand(i==row["row"] and row["anchor_count"]>0)
                ml,mu = row["mass_intervals"][name]
                if name=="supplemental":
                    demand((ml,mu)==tuple(map(float,wire[i])))
                else:
                    demand(0<ml<=mu)
                interval = list(map(F,row["pair_bounds"][name]))
                demand(interval[0]<=interval[1])
                exact.append(interval)
                grouped.setdefault(str(row["scored_document"]),[]).append(interval)
            demand(set(grouped)==set(sample))
            for doc, parts in grouped.items():
                observed=F(sample[doc]["rom"])-F(sample[doc]["static"])
                demand(len(parts)==4 and sum(x[0] for x in parts)/4<=observed<=sum(x[1] for x in parts)/4)
            demand(F(bounds[0])<=sum(x[0] for x in exact)/n<=sum(x[1] for x in exact)/n<=F(bounds[1]))
            demand(receipt["certified_actions"][name]==[a for a,g in zip(["rom","static"],(bounds[1],-bounds[0])) if g<=.0001])
            cases+=1
    crt = read(E/"ucrt-expf.json")
    demand(crt["negative_sign_native_calls"]==0x7f800001 and crt["native_function_calls"]==0x7f800002)
    demand(crt["all_domain_mismatches"]==0 and crt["expf_positive_zero"]==1. and crt["worker_fegetround"]==[0])
    driver=next(n.value for n in ast.parse((HERE/"audit_expf.py").read_bytes()).body
                if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="DRIVER")
    demand(sha256(ast.literal_eval(driver).encode()).hexdigest()==crt["wrapper_sha256"])
    for k, size, denom in (("hi",32769,512),("lo",1024,524288)):
        table = exp_hat(-np.arange(size,dtype=np.float64)/denom)
        demand(sha256(table.astype("<f8",copy=False).tobytes()).hexdigest()==crt["table_"+k+"_sha256"])
    demand(crt["ucrt_sha256"]==ucrt_log.DLL_SHA)
    logarithm=read(HERE/"ucrt-log-tables.json")
    demand(logarithm["fegetround"]==0 and logarithm["dispatch"]==3)
    errors=ucrt_log.assess(logarithm)
    demand(max(errors)<1e-7)
    num = read(E/"numpy-math.json")
    demand(num["negative_patterns"]==0x7f800001 and num["checked_negative_pattern_lane_pairs"]==8*0x7f800001)
    demand(num["failures"]==0 and num["near_relative_error_bound"]==crt["certified_near_relative_error_bound"])
    demand(num["ucrt_sha256"]==crt["ucrt_sha256"] and num["log_import_ucrt_rva"]=="0xa8c60")
    return cases,n


def twelve_bits():
    reader=read(E/"prefix12-reader.json")
    witness=read(E/"prefix12-witness.json")
    binding=reader["inputs"]
    demand(binding==witness["inputs"] and reader["orientation"]==witness["orientation"]==["rom","static"])
    audit=HERE.parents[2]/"qwen-stress"
    pred=read(audit/"predictions/predictions.json")["inputs_sha256"]
    manifest_file=audit/"predictions/native-packet-manifest.json"
    manifest=read(manifest_file)
    demand(sha256(manifest_file.read_bytes()).hexdigest()==pred["native_manifest"])
    demand(binding==read(HERE/"prefix12-inputs.json") and
           set(binding)=={"rows","vocab","prefix12_read_bytes","prefix12_sha256","candidate_sha256","meta_sha256","ordered_article_ids"})
    demand(binding["meta_sha256"]==manifest["meta_sha256"])
    cell=manifest["cells"]["simplewiki"]
    demand({k:pred["candidates"][k] for k in ("rom","static")}==binding["candidate_sha256"])
    demand(binding["prefix12_sha256"]==cell["prefix_sha256"]["12"]==witness["physical_paid_prefix_sha256"])
    demand(binding["prefix12_read_bytes"]==cell["prefix_bytes"]["12"]==44+96*(8+248320*12//8))
    demand(witness["input_teacher_npy_sha256"]==manifest["teacher_sha256"])
    demand(witness["accepted_rows"]==len(reader["rows"])==len(witness["rows"])==96)
    demand(witness["cpp"]["upstream_source_sha256"]=="393eebf0974352aa5906aaef5051d1350090492b9102c60c1ce75b1aec65bd24")
    demand(witness["cpp"]["ucrtbase_sha256"]==ucrt_log.DLL_SHA)
    rad=header_radius(6e-6,1e-7,248320)
    demand(rad==reader["header_log_radius"])
    for i,(a,b) in enumerate(zip(reader["rows"],witness["rows"])):
        demand(i==a["row"]==b["row"] and a["document"]==b["document"]==binding["ordered_article_ids"][i//4]
               and a["header_hex"]==b["header_hex"])
        s,h=np.frombuffer(bytes.fromhex(a["header_hex"]),dtype="<f4")
        demand(a["anchor_count"]>0 and list(header_mass(h,rad))==a["mass_bounds"])
        demand(b["tried"]==1 and b["selected_offset"]==0 and b["source_row_sha256"]!=b["witness_row_sha256"])
        demand(b["source_cpp_and_numpy_match"] and b["witness_cpp_and_numpy_match"])
        for j in ("source_interval","witness_interval"):
            demand(a["signed_bounds"][0]<=b[j][0]<=b[j][1]<=a["signed_bounds"][1])
    for receipt,key,rowkey in ((reader,"signed_gap_interval","signed_bounds"),(witness,"source_interval","source_interval"),
                               (witness,"witness_interval","witness_interval")):
        lo,hi=map(F,receipt[key])
        demand(lo<=sum(F(r[rowkey][0]) for r in receipt["rows"])/96
               <=sum(F(r[rowkey][1]) for r in receipt["rows"])/96<=hi)
    demand(witness["witness_interval"][1]<-1e-4<1e-4<witness["source_interval"][0])
    # Every randomized decision selects Rom with the same p in the two worlds.
    # min_p max(p*A,(1-p)*B) = A*B/(A+B). Extract lower endpoints exactly.
    A=sum(F(r["source_interval"][0]) for r in witness["rows"])/96
    B=-sum(F(r["witness_interval"][1]) for r in witness["rows"])/96
    threshold=F(197119,1000000000)
    demand(A*B/(A+B)>threshold>F(1,10000))
    demand(read(E/"ucrt-header-reader.json")["certified_actions"]=={"header_exp_6e-06_log_1e-07":["static"]})


if __name__ == "__main__":
    small=small_exact_programs()
    cases,rows=published()
    twelve_bits()
    verify_contract.verify(read(E/"fullword-contract.json"))
    print(f"{small} exact small LP directions, {cases} full-word mass contracts and both incompatible "
          f"12-bit actions checked on {rows} rows. Randomized worst expected regret exceeds "
          f"1.97119 gamma at 12 bits. First adequate menu width: 16.")
