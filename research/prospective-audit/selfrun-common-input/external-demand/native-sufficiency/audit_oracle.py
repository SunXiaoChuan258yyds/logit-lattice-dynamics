"""Independent per-token replay, boundaries, finite-arithmetic counterexamples and real GGUF rows."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from native_oracle import HERE,ROOT,SOURCE,ZIG,compiled_oracle,subset,NAMES

sys.path.insert(0,str(ROOT/"research/prospective-audit/native/orbits"))
from check_cpp_writer import compiled_writer


def check(oracle,z,w,t):
    _,lp,ids=subset(w,len(z))
    ref=oracle.score(z,w,t)
    got=oracle.sparse_score(z,ids,lp[ids],t,lp[t],int(lp.argmax()))
    assert np.array_equal(np.asarray(list(ref.values()),"<f8").view("<u8"),np.asarray(list(got.values()),"<f8").view("<u8"))
    return ref,lp,ids


def run():
    result={"fixtures":{},"real":[]}
    with compiled_oracle() as oracle,compiled_writer(SOURCE,ZIG) as (write,writer):
        result["oracle"]=oracle.metadata
        result["writer"]={k:v for k,v in writer.items() if "sha256" in k}
        # Three exact decoded values straddle the strict cutoff by one unit of the chosen scale.
        w=np.zeros(10,"<u2")
        w[:4].view("<f4")[:]=[2**-19,-16.0000019073486328125]
        w[4:9]=[0,1,2,5,5];w[-1]=65535
        z=np.array([1,1,-3,3,3],"<f4")
        ref,logs,ids=check(oracle,z,w,1)
        assert ids.tolist()==[2,3,4] and logs[1]==-16 and ref["same_top"]==1
        result["fixtures"]["cutoff_odd_padding_ties"]={"logps":logs.tolist(),"active":ids.tolist(),"score":ref}
        w[:4].view("<f4")[:]=[0.,-16.]
        ref,logs,ids=check(oracle,z,w,4)
        assert not len(ids) and ref["kld"]==0
        result["fixtures"]["syntactic_empty"]={"kld":ref["kld"],"nll_base":ref["nll_base"]}
        flat=write(np.array([0,-1,-2,-3],"<f4"))
        first,_,_=check(oracle,np.zeros(4,"<f4"),flat,0)
        shifted,_,_=check(oracle,np.full(4,2.**27,"<f4"),flat,0)
        assert first["kld"]!=shifted["kld"] and first["nll"]!=shifted["nll"]
        result["fixtures"]["equivalent_candidate_softmax_shift"]={"native_zero":first,"native_plus_2pow27":shifted}
        # Candidate-independent source term and label evidence when only ID 0 is active.
        bases=[]
        singleton_words=[]
        for tail in (-17.,-18.):
            raw=np.full(1024,tail,"<f4");raw[0]=0.
            packed=write(raw);uniform=np.zeros(1024,"<f4")
            singleton_words.append(packed)
            ref,lp,ids=check(oracle,uniform,packed,2)
            assert ids.tolist()==[0]
            bases.append(dict(raw_tail=tail,active_log=float(lp[0]),real_mass=float(np.exp(float(lp[0]))),
                              dropped_target_log=float(lp[2]),score=ref))
        assert bases[0]["real_mass"]!=bases[1]["real_mass"]
        result["fixtures"]["genuine_nonunit_ordinal_scale"]=bases
        offsets=(-1024.,-430.538970947265625)
        scores=[[check(oracle,np.full(1024,s,"<f4"),packed,2)[0]["kld"] for s in offsets]
                for packed in singleton_words]
        gaps=[a-b for a,b in scores]
        assert gaps==[-2.**-15,2.**-15]
        result["fixtures"]["proportional_weights_opposing_machine_orders"]=dict(
            constant_candidate_logits=offsets,source_tails=[-17.,-18.],native_scores=scores,
            score_a_minus_b=gaps)
        # The fixed two-level source family has exactly k unit source exponentials
        # for every support of cardinality k, hence an exactly integer denominator.
        lg=oracle.crt.log
        expf=oracle.crt.expf
        lg.argtypes=[C.c_double];lg.restype=C.c_double
        expf.argtypes=[C.c_float];expf.restype=C.c_float
        assert expf(-128.)==0 and expf(0.)==1
        v=248320
        logk=np.asarray([lg(k) for k in range(1,v)],dtype="<f4")
        bottoms=np.float32(-16.)-logk
        tops=(np.float32(16/65535)*np.float32(65535))+bottoms
        assert np.all(bottoms<=-16.) and np.all(tops>-16.) and max(tops)<=1
        top_weights=[expf(float(l)) for l in tops]
        assert min(top_weights)>1e-7 and max(top_weights)<3.
        result["fixtures"]["fixed_support_family"]=dict(k_checked=v-1,min_top=float(min(tops)),max_top=float(max(tops)),
            min_bottom=float(min(bottoms)),max_bottom=float(max(bottoms)),min_active_weight=min(top_weights),
            max_active_weight=max(top_weights))
        probes=[]
        for peak in (0,1):
            raw=np.full(248320,-128.,"<f4")
            raw[peak]=0.
            packed=write(raw)
            row_scores=[]
            for power in (45,46):
                z=np.zeros(248320,"<f4")
                z[0]=-2.**power
                ref,_,ids=check(oracle,z,packed,2)
                assert ids.tolist()==[peak]
                row_scores.append(ref["kld"])
            probes.append(row_scores)
        assert probes[0][1]>probes[0][0]+3500000 and probes[1][0]==probes[1][1]
        result["fixtures"]["ordinal_support_membership"]=dict(
            queried_id=0,teacher_peaks=[0,1],suppressed_powers=[45,46],native_scores=probes)
        work=ROOT.parent/"selfrun-common-input/heldout-layout/lfm350"
        manifest=ROOT/"research/prospective-audit/selfrun-common-input/heldout-layout/real-menu-witness/recipes.json"
        pins=json.loads(manifest.read_bytes())["source_hashes"]
        rows=json.loads((work/"rows.json").read_bytes())["rows"]
        mats={}
        for name in ("teacher","ddd","dug","ugd","udg"):
            path=work/(name+".npy")
            assert hashlib.sha256(path.read_bytes()).hexdigest()==pins[name]
            mats[name]=np.load(path,mmap_mode="r",allow_pickle=False)
        for i in (12,15,20,23):
            w=write(mats["teacher"][i])
            for name in ("ddd","dug","ugd","udg"):
                ref,_,ids=check(oracle,mats[name][i],w,rows[i]["target_id"])
                result["real"].append(dict(row=i,name=name,k=len(ids),v=mats[name].shape[1],kld=ref["kld"],target=rows[i]["target_id"],
                    nll=ref["nll"],nll_base=ref["nll_base"],p_diff=ref["p_diff"],same_top=ref["same_top"],
                    native_row_sha256=hashlib.sha256(w.tobytes()).hexdigest(),native_array_sha256=pins[name]))
    return result

if __name__=="__main__":
    data=run()
    print(data["oracle"]["dll_sha256"],len(data["real"]))
    if "--save" in sys.argv:
        (HERE/"oracle-check.json").write_bytes((json.dumps(data,indent=2,sort_keys=True)+"\n").encode())
