"""Replay the Qwen and Smol eight- and sixteen-bit orbit witnesses through the upstream row writer.

Uses Zig's Windows clang/lld and the system UCRT for expf/log. No model forwards.
Every unaccepted proposal is replaced with the original for the C++-original target.
For the released Python observation, a fallback is allowed only if its C++ bytes match.
"""
import argparse
from contextlib import contextmanager
import ctypes
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"geometry/progressive"))
from check_progressive import SOURCE_SHA, upstream_core
import replay

HEADER = r"""
using uint16_t = unsigned short;
namespace std {
    template<class T> T max(T a,T b) {return a>b?a:b;}
    template<class T> T min(T a,T b) {return a<b?a:b;}
}
using EF = float(*)(float);
using LG = double(*)(double);
static EF expf;
static LG log;
static void *copy_bytes(void *d,const void *s,unsigned long long n) {
    for (unsigned long long j=0;j<n;++j) static_cast<unsigned char *>(d)[j]=static_cast<const unsigned char *>(s)[j];
    return d;
}
namespace std {
    static void *zero_bytes(void *d,int x,unsigned long long n) {
        for(unsigned long long j=0;j<n;++j) static_cast<unsigned char *>(d)[j]=static_cast<unsigned char>(x);
        return d;
    }
}
#define memcpy copy_bytes
#define memset zero_bytes
extern "C" { int _fltused=0; }
"""
ENTRY = r"""
extern "C" __declspec(dllexport) void audit_row(int n,const float *input,uint16_t *out,EF e,LG l) {
    expf=e; log=l; log_softmax(n,input,out,0);
}
"""


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def require(truth, message):
    if not truth:
        raise ValueError(message)


@contextmanager
def compiled_writer(source,zig):
    from _ctypes import FreeLibrary
    if os.name!="nt" or platform.machine().upper() not in {"AMD64","X86_64"}:
        raise ValueError("This replay targets the x64 Windows UCRT")
    core = upstream_core(source)  # refuses a source file with any other hash
    with tempfile.TemporaryDirectory(prefix="b13032-orbit-") as temp:
        scratch=Path(temp)
        code=scratch/"row.cpp"
        code.write_bytes((HEADER+core+ENTRY).encode())
        compile_args=["clang","-target","x86_64-pc-windows-msvc","-nostdinc","-ffreestanding",
                      "-fno-exceptions","-fno-rtti","-fno-fast-math","-ffp-contract=off","-O1","-c","row.cpp","-o","row.obj"]
        link_args=["lld-link","/dll","/noentry","/nodefaultlib","/timestamp:0","/export:audit_row","/out:row.dll","row.obj"]
        for args in (compile_args,link_args):
            subprocess.run([str(zig),*args],cwd=scratch,check=True)
        runtime=Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll"
        crt=ctypes.CDLL(str(runtime))
        dll=ctypes.CDLL(str(scratch/"row.dll"))
        fn=dll.audit_row
        fn.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
        fn.restype=None
        def encode(row):
            z=np.ascontiguousarray(row,dtype="<f4")
            words=np.zeros(4+len(z)+len(z)%2,dtype="<u2")
            fn(len(z),z.ctypes.data,words.ctypes.data,crt.expf,crt.log)
            return words
        provenance={"upstream_source_sha256":SOURCE_SHA,"unchanged_core_sha256":digest_bytes(core.encode()),
                    "wrapper_and_core_sha256":replay.digest(code),"compiler_args":compile_args,"linker_args":link_args,
                    "zig_version":subprocess.check_output([str(zig),"version"],text=True).strip(),
                    "zig_sha256":replay.digest(zig),"ucrtbase_sha256":replay.digest(runtime),
                    "row_dll_sha256":replay.digest(scratch/"row.dll"),"operating_system":platform.platform(),
                    "compiler_mode":"source-compiled scalar b13032 writer, Windows UCRT expf and log"}
        try:
            yield encode,provenance
        finally:
            FreeLibrary(dll._handle)


def compare(x,y,width,v):
    scale=np.array_equal(x[:2],y[:2])
    floor=np.array_equal(x[2:4],y[2:4])
    word_diffs=int(np.count_nonzero((x[4:4+v]>>(16-width))!=(y[4:4+v]>>(16-width))))
    return bool(scale),bool(floor),word_diffs


def match(comparison):
    scale,floor,word_diffs=comparison
    return scale and floor and word_diffs==0


def count(items):
    return {"rows":len(items),"scale_field_mismatch_rows":sum(not c[0] for c in items),
            "min_log_prob_field_mismatch_rows":sum(not c[1] for c in items),
            "high_code_mismatch_rows":sum(c[2]!=0 for c in items),"high_code_coordinate_mismatches":sum(c[2] for c in items),
            "any_visible_byte_mismatch_rows":sum(not match(c) for c in items)}


def observation(words,v,width):
    # Canonical representation for equality fingerprints: literal header, uint16 high codes.
    return words[:4].tobytes()+(words[4:4+v]>>(16-width)).tobytes()


def evaluate_market(encode,market,path):
    is_q=market=="qwen-stress"
    pair=("rom","static") if is_q else ("layer26","layer08")
    widths=(8,16)
    z,arrays,raw,words,_,_,_,_,inputs=replay.setup(market,path)
    n,v=z.shape
    require(n==96 and v%2==0,"Unsupported case dimensions")
    data={}
    for w in widths:
        data[w]={"cpp_original_vs_python_packet":[],"original_obs":hashlib.sha256(),"archived_obs":hashlib.sha256()}
        for side in ("min","max"):
            data[w][side]={"cpp_proposal_vs_cpp_original":[],"cpp_proposal_vs_python_original":[],
                           "cpp_proposal_vs_python_proposal":[],"rows":[],
                           "cpp_choice_sha":hashlib.sha256(),"released_choice_sha":hashlib.sha256(),
                           "all_proposals_sha":hashlib.sha256()}
    direct=[]
    for i,row in enumerate(z):
        src=encode(row)
        old=np.ascontiguousarray(raw[i]).view("<u2")
        p,rel,_=replay.certified_softmax(row)
        qa,qb=(arrays[k][i].astype(float) for k in pair)
        d,offset=replay.contrast_with_partitions(qa,qb,replay.certified_softmax(qa)[2],replay.certified_softmax(qb)[2])
        tmp=d-qb
        rem=(qb-(d-tmp))+(-qa-tmp)
        sorted_idx=np.argsort(row,kind="stable")
        sorted_z,sorted_p=row[sorted_idx],p[sorted_idx]
        original_bounds=replay.enclosed_projection(p,rel,d,offset)
        direct.append(original_bounds)
        for w in widths:
            t=data[w]
            base=compare(src,old,w,v)
            t["cpp_original_vs_python_packet"].append(base)
            t["original_obs"].update(observation(src,v,w))
            t["archived_obs"].update(observation(old,v,w))
            high=words[i]>>(16-w)
            require(np.all(high[sorted_idx][1:]>=high[sorted_idx][:-1]),"Unordered code cells")
            for side in ("min","max"):
                sign=1 if side=="max" else -1
                keys=(sign*d,high) if not np.any(rem) else (sign*rem,sign*d,high)
                idx=np.lexsort(keys)
                proposal=np.empty_like(row)
                proposal[idx]=sorted_z
                cpp=encode(proposal)
                py=np.frombuffer(replay.encode_source_row(proposal),dtype="<u2")
                own=compare(cpp,src,w,v)
                target=compare(cpp,old,w,v)
                replayer=compare(cpp,py,w,v)
                r=t[side]
                r["cpp_proposal_vs_cpp_original"].append(own)
                r["cpp_proposal_vs_python_original"].append(target)
                r["cpp_proposal_vs_python_proposal"].append(replayer)
                r["all_proposals_sha"].update(proposal.tobytes())
                alt_bounds=replay.enclosed_projection(sorted_p,rel,d[idx],offset)
                r["cpp_choice_sha"].update((proposal if match(own) else row).tobytes())
                sealed=None
                if match(target):
                    sealed="proposal"
                    r["released_choice_sha"].update(proposal.tobytes())
                elif match(base):
                    sealed="original"
                    r["released_choice_sha"].update(row.tobytes())
                r["rows"].append({"row":i,"cpp_original_match":match(base),
                                  "cpp_proposal_match":match(own),"released_source_via_cpp":sealed,
                                  "cpp_interval":alt_bounds if match(own) else original_bounds,
                                  "released_interval":alt_bounds if sealed=="proposal" else original_bounds if sealed else None,
                                  "proposal_sha256":digest_bytes(proposal.tobytes())})
    def panel(bounds):
        return [replay.lower_mean([x[0] for x in bounds],False),replay.lower_mean([x[1] for x in bounds],True)]
    output={"market":market,"ordered_pair":list(pair),"rows":n,"vocab":v,"inputs":inputs,
            "original_dense_gap_enclosure":panel(direct),"widths":{}}
    for w in widths:
        state=data[w]
        level={"original_cpp_vs_python_packet":count(state["cpp_original_vs_python_packet"]),
               "cpp_original_visible_sha256":state["original_obs"].hexdigest(),
               "python_packet_visible_sha256":state["archived_obs"].hexdigest(),"directions":{}}
        for side in ("min","max"):
            h=state[side]
            rows=h["rows"]
            used=[r["released_source_via_cpp"] for r in rows]
            own=[r["cpp_interval"] for r in rows]
            stored=[r["released_interval"] for r in rows if r["released_interval"] is not None]
            level["directions"][side]={
                **{k:count(h[k]) for k in ("cpp_proposal_vs_cpp_original","cpp_proposal_vs_python_original",
                                           "cpp_proposal_vs_python_proposal")},
                "proposal_rows_sha256":h["all_proposals_sha"].hexdigest(),
                "ordered_proposal_hashes_sha256":digest_bytes(b"".join(bytes.fromhex(r["proposal_sha256"]) for r in rows)),
                "cpp_original_target":{"accepted_rows":sum(r["cpp_proposal_match"] for r in rows),
                  "fallback_original_rows":[r["row"] for r in rows if not r["cpp_proposal_match"]],
                  "witness_rows_sha256":h["cpp_choice_sha"].hexdigest(),"signed_gap_bounds":panel(own)},
                "released_python_target_via_cpp":{"accepted_rows":used.count("proposal"),
                  "fallback_original_rows":[r["row"] for r in rows if r["released_source_via_cpp"]=="original"],
                  "no_matching_original_or_proposal_rows":[r["row"] for r in rows if r["released_source_via_cpp"] is None],
                  "witness_rows_sha256":h["released_choice_sha"].hexdigest() if len(stored)==n else None,
                  "signed_gap_bounds":panel(stored) if len(stored)==n else None}}
        for key in ("cpp_original_target","released_python_target_via_cpp"):
            low=level["directions"]["min"][key]["signed_gap_bounds"]
            high=level["directions"]["max"][key]["signed_gap_bounds"]
            level[key+"_both_actions_can_exceed_gamma"]=low[1]<-1e-4 and high[0]>1e-4 if low and high else None
            level[key+"_constructed_positive_and_negative"]=low[1]<0<high[0] if low and high else None
        output["widths"][str(w)]=level
        desc=level["directions"]
        print(market,w,"base mismatch rows",level["original_cpp_vs_python_packet"]["any_visible_byte_mismatch_rows"],
              "cpp min/max",*[desc[k]["cpp_original_target"]["signed_gap_bounds"] for k in ("min","max")],flush=True)
    return output


def compare_records(receipt):
    result=json.loads(receipt.read_bytes())
    comparisons=0
    for case in result["cases"]:
        market=case["market"]
        prior=json.loads((receipt.parent/(market+".json")).read_bytes())
        evidence=receipt.parent/prior["row_record"]
        require(replay.digest(evidence)==prior["row_record_sha256"],"Earlier orbit records changed")
        pair="/".join(case["ordered_pair"])
        rows={}
        with gzip.open(evidence,"rt",encoding="ascii") as f:
            for line in f:
                name,bits,side,i,h,c,proposal,l,u=json.loads(line)
                if name==pair and str(bits) in case["widths"]:
                    group=rows.setdefault((str(bits),side),{})
                    require(i not in group,"Duplicate row")
                    group[i]=(proposal,h and c,float.fromhex(l),float.fromhex(u))
        for width,level in case["widths"].items():
            for side,r in level["directions"].items():
                g=rows[width,side]
                require(set(g)==set(range(case["rows"])),"Missing proposed row")
                val=digest_bytes(b"".join(bytes.fromhex(g[i][0]) for i in range(case["rows"])))
                require(val==r["ordered_proposal_hashes_sha256"],"The two studies proposed different rows")
                stage=prior["pair_stage_witnesses"][pair][width][side]
                require(stage["proposed_teacher_rows_sha256"]==r["proposal_rows_sha256"],"Raw proposal stream changed")
                info=r["cpp_original_target"]
                if info["fallback_original_rows"]==[i for i in range(case["rows"]) if not g[i][1]]:
                    bounds=[replay.lower_mean([g[i][j] for i in range(case["rows"])],j==3) for j in (2,3)]
                    require(info["signed_gap_bounds"]==bounds==stage["interval"],"Outward scores disagree on the same selected teacher")
                    require(info["witness_rows_sha256"]==stage["attained_teacher_rows_sha256"],"Selected teacher differs")
                comparisons+=len(g)
    require(comparisons==768,"Expected four pair/widths and both directions")
    print("Matched all 768 row proposals to the independent orbit archive.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-receipt",type=Path,help="Compare a completed compact receipt to archived proposal and score records")
    for name in ("source","zig","qwen-work","smol-work","output"):
        ap.add_argument("--"+name,type=Path)
    args=ap.parse_args()
    if args.check_receipt:
        compare_records(args.check_receipt)
        return
    if any(getattr(args,k) is None for k in ("source","zig","qwen_work","smol_work","output")):
        ap.error("Specify source, zig, qwen-work, smol-work and output to replay the C++ writer.")
    with compiled_writer(args.source,args.zig.resolve()) as (encode,prov):
        outcomes=[evaluate_market(encode,"qwen-stress",args.qwen_work),evaluate_market(encode,"smol-pair",args.smol_work)]
    out={"writer":prov,"gamma":1e-4,"scope":"Four observed pair/width cases with both directed proposals per row.",
         "visible_sha_scheme":"Literal eight header bytes then each high code as an unsigned little-endian uint16; equality is equivalent to physically packed prefix equality.",
         "cases":outcomes}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_bytes((json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())

if __name__=="__main__":
    main()
