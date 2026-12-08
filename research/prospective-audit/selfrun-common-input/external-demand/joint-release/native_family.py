"""Certify all positions of a two-level, 248320-token native top-agreement witness by exact dyadics."""
from ctypes import c_float,c_double
from fractions import Fraction as F
from math import comb,lcm
from pathlib import Path
import json
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/"experiments/rank_native_api.py").exists())
sys.path.insert(0,str(HERE.parent/"native-sufficiency"))
from native_oracle import SOURCE,ZIG,compiled_oracle,subset
sys.path.insert(0,str(ROOT/"research/prospective-audit/native/orbits"))
from check_cpp_writer import compiled_writer

V=248320
D=1/16
N=512


def proof():
    def z(index):
        row=np.zeros(V,dtype="<f4")
        row[index]=D
        return row
    with compiled_writer(SOURCE,ZIG) as (write,wmeta), compiled_oracle() as oracle:
        ex=oracle.crt.expf;ex.argtypes=[c_float];ex.restype=c_float
        lg=oracle.crt.log;lg.argtypes=[c_double];lg.restype=c_double
        terms=[F(ex(-D)),F(ex(0.))]
        grid=lcm(*(t.denominator for t in terms))
        partition=(V-1)*terms[0]+terms[1]
        assert V*max(t*grid for t in terms)<2**53
        normal=np.float32(np.float32(D)+np.float32(lg(float(partition))))
        default=write(z(0))
        _,lp,active=subset(default,V)
        assert len(active)==V and int(lp.argmax())==0 and lp[0]>lp[1] and np.all(lp[1:]==lp[1])
        header=default[:4].tobytes().hex()
        coords={}
        for t,u in enumerate((lp[1],lp[0])):
            for c,v in enumerate((np.float32(0),np.float32(D))):
                diff=np.float32(np.float32(u-v)+normal)
                coords[t,c]=F(float(np.float32(np.float32(ex(float(u)))*diff)))
        unit=lcm(*(x.denominator for x in coords.values()))
        assert V*max(abs(x*unit) for x in coords.values())<2**53
        same=coords[0,0]*(V-1)+coords[1,1]
        different=coords[0,0]*(V-2)+coords[1,0]+coords[0,1]
        assert 0<=same<different and different<F(1,10000)
        assert N*max(abs(x*unit) for x in (same,different))<2**53
        for a in (0,V//2,V-1):
            words=write(z(a))
            assert words[:4].tobytes().hex()==header
            for b in (0,V//2,V-1):
                result=oracle.score(z(b),words,5)
                assert F(result["kld"])==(same if a==b else different)
                assert result["same_top"]==float(a==b)
        ball=sum(comb(N,i)*(V-1)**i for i in range(N//200+1))
        # Minimum integer b such that 2^b >= V^N / ball.
        b=((V**N+ball-1)//ball-1).bit_length()
        return dict(vocabulary=V,positions=N,delta=str(F(D)),writer_source=wmeta["upstream_source_sha256"] if "upstream_source_sha256" in wmeta else wmeta,
                    native_header=header,low_log=str(F(float(lp[1]))),high_log=str(F(float(lp[0]))),
                    partition=str(partition),term_unit=unit,terms={str(k):str(v) for k,v in coords.items()},
                    same_kld=str(same),different_kld=str(different),worst_kl_choice_gap=str(different-same),
                    top_gate="1/200",binary64_partial_sum_exact=True,gate_packing_lower_bits=b,
                    exact_top_vector_bits=(V**N-1).bit_length(),native_scalar_build=oracle.metadata)


if __name__=="__main__":
    result=proof()
    path=HERE/"native-family.json"
    output=(json.dumps(result,indent=2)+"\n").encode()
    if path.exists():
        assert path.read_bytes()==output
    else:
        path.write_bytes(output)
    print(result["same_kld"],result["different_kld"],result["gate_packing_lower_bits"],result["exact_top_vector_bits"])
