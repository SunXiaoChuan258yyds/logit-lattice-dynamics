"""One physical five-word row separates FP contraction from an archive round-trip."""
import ctypes as C
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "native-sufficiency"))
from native_oracle import ROOT, SOURCE, ZIG, compiled_oracle
sys.path.insert(0,str(ROOT / "research/prospective-audit/native/orbits"))
from check_cpp_writer import compiled_writer
from archive import pack, restore

def contrast(oracle, row, coordinate):
    scores = []
    for logit in (-256., -4352.):
        candidate = np.zeros(5,"<f4")
        candidate[coordinate] = logit
        scores.append(oracle.score(candidate,row,0)["kld"])
    return scores[1] - scores[0]


def recovered(app, row, directory, label):
    hdr=struct.pack("<8sIii3i",b"_logits_",3,4,1,0,0,0)
    source=directory/"top.native"
    source.write_bytes(hdr+row)
    archive=directory/(label+".nka")
    dest=directory/(label+".native")
    for args in (("pack",source,archive),("restore",archive,dest)):
        subprocess.run([sys.executable,"-I",str(app),*args],check=True,stdout=subprocess.DEVNULL)
    return dest.read_bytes()[len(hdr):]


def all_inactive(oracle):
    crt=oracle.crt
    crt.expf.argtypes=[C.c_float];crt.expf.restype=C.c_float
    crt.log.argtypes=[C.c_double];crt.log.restype=C.c_double
    logits=np.frombuffer(bytes.fromhex("01efffb502de7fb50000000001efffb5"),"<f4")
    with compiled_writer(SOURCE,ZIG) as (write,_):
        rows=write(logits)
    assert rows[4:].tolist()==[0,32776,65535,0]
    # For V-2 copies of the minimum, one middle and one maximum, the writer
    # sums binary32 exponentials near 1. The sum in 2^-24 units is exact in binary64.
    v=24154953
    counts=(v-2,1,1)
    total=sum(n*Fraction(crt.expf(float(x))) for n,x in zip(counts,logits[:3]))
    ticks=total*2**24
    assert ticks.denominator==1 and ticks<2**53
    rows[:4].view("<f4")[1]=np.float32(logits[0]-np.float32(crt.log(float(total))))
    scale,minimum=rows[:4].view("<f4")
    assert minimum==-17. and Fraction(float(scale))*32776-Fraction(1,2**20)==Fraction(1,2**56)
    # A four-code projection has the same teacher first maximum as the expanded
    # writer row; every omitted coordinate has the already represented minimum word.
    original=rows.tobytes()
    legacy_path=HERE.relative_to(ROOT).as_posix()+"/native-archive.pyz"
    legacy=subprocess.check_output(["git","show","479dffa:"+legacy_path],cwd=ROOT)
    old_hash=hashlib.sha256(legacy).hexdigest()
    assert old_hash=="babca2eff9782f950c02dc6417f30df76d102b60acf7fd8a05177ae0977c6d32"
    app=HERE/"native-archive.pyz"
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        (d/"old.pyz").write_bytes(legacy)
        old=recovered(d/"old.pyz",original,d,"old")
        new=recovered(app,original,d,"fixed")
    z=np.array([0.,1.,0.,0.],"<f4")
    outputs=[oracle.score(z,r,0) for r in (original,old,new)]
    assert [o["same_top"] for o in outputs]==[1.,0.,1.] and all(o["kld"]==0 for o in outputs)
    assert new==original and np.frombuffer(old,"<u2")[4:].tolist()==[0,0,65535,0]
    return dict(physical_vocab=v,physical_input_prefix=logits.tolist(),remaining_input="repeat first raw logit",
                native_partition=str(total),four_code_projection_hex=original.hex(),
                legacy_four_code_hex=old.hex(),corrected_four_code_hex=new.hex(),
                exact_fma_residual_above_midpoint="2^-56",fused_same_top_original_old_new=[1,0,1],
                legacy_tool_sha256=old_hash,corrected_tool_sha256=hashlib.sha256(app.read_bytes()).hexdigest())


def run():
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        from numpy.core._multiarray_umath import __cpu_features__ as features
    if not (features.get("AVX2") and features.get("FMA3")):
        raise RuntimeError("This compiled audit requires an x86-64 AVX2/FMA3 host")
    # Fixed binary32 source includes a cutoff probe, a dispensable tail word and odd padding.
    z = np.array([0., -0.3545554578304291, -15.468497276306152, -15.95, -16.], "<f4")
    with compiled_writer(SOURCE,ZIG) as (write,_):
        words = write(z)
    assert words[4:9].tolist()==[65535,64083,2177,205,0]
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        hdr=struct.pack("<8sIii3i",b"_logits_",3,5,1,0,0,0)
        (d/"original").write_bytes(hdr+words.tobytes())
        pack(d/"original",d/"archive")
        restore(d/"archive",d/"restored")
        canonical=np.frombuffer((d/"restored").read_bytes()[len(hdr):],"<u2")
    assert canonical[4:9].tolist()==[65535,64083,2177,0,0]
    scale,minimum=map(float,words[:4].view("<f4"))
    exact=Fraction(scale)*2177+Fraction(minimum)
    threshold_middle=(Fraction(-16)+Fraction(float(np.nextafter(np.float32(-16),np.float32(0)))))/2
    assert exact-threshold_middle==Fraction(1,2**28)
    # Local DLLs compile the unchanged b13032 score function. Keep libm and host rounding fixed.
    modes={
        "unfused":("-mavx2","-mfma","-fno-fast-math","-ffp-contract=off"),
        "fma":("-mavx2","-mfma","-fno-fast-math","-ffp-contract=fast"),
        "fast_math":("-mavx2","-mfma","-ffast-math","-ffp-contract=fast"),
    }
    runs={}
    for name,flags in modes.items():
        with compiled_oracle(arithmetic_flags=flags) as o:
            a=contrast(o,words,2)
            b=contrast(o,canonical,2)
            assert a==b
            assert (a==0. if name=="unfused" else a>0.00046)
            runs[name]=dict(flags=flags,dll_sha256=o.metadata["dll_sha256"],original_gap=a,restored_gap=b)
            if name=="fma":
                top_case=all_inactive(o)
            if name=="unfused":
                fma=o.crt.fmaf
                fma.argtypes=[C.c_float]*3
                fma.restype=C.c_float
                sep=lambda n:float(np.float32(np.float32(scale*np.float32(n))+np.float32(minimum)))
                fused=float(fma(scale,2177,minimum))
                assert sep(2177)==-16. and fused==float(np.nextafter(np.float32(-16),np.float32(0)))
                # The specified alternative reader changes the cutoff alone. The normalizer of
                # either candidate is log(4), since both corresponding expf inputs underflow.
                ef=o.crt.expf
                ef.argtypes=[C.c_float]
                ef.restype=C.c_float
                assert ef(-256.)==ef(-4352.)==0.
                log4=np.float32(np.log(4.))
                terms=[]
                for n in (205,0):
                    lp=np.float32(sep(n))
                    term=lambda x:float(np.float32(ef(float(lp)) * np.float32(np.float32(lp-np.float32(x))+log4)))
                    terms.append(term(-4352.)-term(-256.) if lp>-16.5 else 0.)
                assert sep(205)>-16.5>sep(0) and terms[0]>0.0001 and terms[1]==0.
                altered=dict(cutoff=-16.5,original_log=sep(205),restored_log=sep(0),
                             original_coordinate_term_gap=terms[0],restored_coordinate_term_gap=terms[1])
                meta={k:o.metadata[k] for k in ("source_sha256","compiler_sha256","compiler_version","ucrt_sha256")}
    release=(ROOT.parent/"native-cache/bin/llama-perplexity-impl.dll").read_bytes()
    release_hash=hashlib.sha256(release).hexdigest()
    assert release_hash=="215700c3e11f2682f85f832c1d36d5de66103dbc571ef1a77f2445f8fa9d12a2"
    spans={0x14523:"f3450f59c6f3450f58c766450f57ed440f2e051af10000762a",
           0x145d6:"f3450f59cef3450f58cf450f2ec8448d6e01440f46e8440f2e0d60f0000076ba",
           0x23454:"000080c1"}
    for off,value in spans.items():
        assert release[off:off+len(value)//2]==bytes.fromhex(value)
    result=dict(source_fp32=z.tolist(),native_row_hex=words.tobytes().hex(),restored_row_hex=canonical.tobytes().hex(),
                probe_word=2177,unfused_log=-16.,fused_log=fused,exact_above_midpoint=str(exact-threshold_middle),
                candidate_changed_coordinate_logits=[-256.,-4352.],pinned_reader_runs=runs,
                alternative_cutoff_calculation=altered,all_inactive=top_case,build=meta,
                release_impl_sha256=release_hash,release_verified_file_spans={hex(k):v for k,v in spans.items()})
    print(json.dumps(result,indent=2))
    if "--save" in sys.argv:
        (HERE/"arithmetic-boundary.json").write_bytes((json.dumps(result,indent=2,sort_keys=True)+"\n").encode())


if __name__=="__main__":
    run()
