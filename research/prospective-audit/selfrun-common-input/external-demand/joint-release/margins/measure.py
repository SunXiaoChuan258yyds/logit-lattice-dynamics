"""Measure the mathematical KL margin floor on the signed 512-position Qwen frame."""
from hashlib import sha256
from math import fsum, log, log1p
from pathlib import Path
import json
import os
import sys

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
JOINT = HERE.parent
TRIAL = JOINT.parent/"block-holdout"
sys.path.insert(0,str(TRIAL))
from plan import NAMES, V, freeze, read, file_hash, RAW
from seal_records import native_row, oracle
from predict import indexes, candidates, meter
sys.path.insert(0,str(JOINT))
from replay import tops


def main():
    draw, _, signed = indexes()
    ingress = read(TRIAL/"teacher.json")
    source = read(JOINT/"candidate-tops.json")
    for seg in ingress["captured"]:
        assert file_hash(RAW/"teacher"/seg["file"]) == seg["sha256"]
    output = {}
    for c in draw["blocks"]:
        arrays = candidates(NAMES,c,signed,meter())
        points = draw["frames"][str(c)]["positions"]
        signed_tops = source[str(c)]
        assert signed_tops["positions"] == points
        digest = sha256((TRIAL/"messages"/(str(c)+".qcert")).read_bytes()).digest()
        actual_top = tops((JOINT/"messages"/(str(c)+".topid")).read_bytes(),c,digest)
        records = []
        for i,pos in enumerate(points):
            _,lp,active = oracle.subset(native_row(ingress["captured"],c,pos),V)
            top = int(lp.argmax())
            assert top == actual_top[i]
            ell = lp[active].astype(np.float64)
            weight = np.exp(ell)
            mass = float(weight.sum())
            two = np.sort(np.partition(weight,-2)[-2:])
            b, a = map(float,two)
            delta = (a-b)/(a+b)
            price = a*log1p(delta) + b*log1p(-delta)
            assert price >= 0
            scores, matches = {}, {}
            for name in NAMES:
                z = arrays[name][i].astype(np.float64)
                ct = int(z.argmax())
                assert ct == signed_tops["ids"][name][i]
                peak = z[ct]
                relative = z-peak
                log_z = log(float(np.exp(relative).sum()))
                value = float((weight * (ell-log(mass)-relative[active]+log_z)).sum())
                assert value >= 0
                scores[name] = value.hex()
                matches[name] = int(ct==top)
            records.append(dict(pos=pos,kappa=price.hex(),mass=mass.hex(),top=[a.hex(),b.hex()],
                                scores=scores,matches=matches))
        output[str(c)] = records
        print("Recovered natural margins on block",c,flush=True)
    freeze(HERE/"rows.json",dict(
        score="sum prior weights times log normalized retained probability minus candidate log probability",
        float_format="binary64 hexadecimal", rows=output,
        source_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in (
            TRIAL/"teacher.json",TRIAL/"draw.json",JOINT/"candidate-tops.json",JOINT/"results.json")}))
    

if __name__ == "__main__":
    main()
