"""Run the preregistered magnitude gate and optional FP32 scalar calibration."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
import argparse
import json
import sys
import numpy as np
from head import SharedHead
from native_state import HERE, RAW, WORK, perform, read
sys.path.insert(0, str(HERE.parent / "heldout-layout/real-menu-witness"))
from search import physical_row, r

GRID = [0] + [s*i for i in range(1,257) for s in (1,-1)]
UNIT = np.float32(2.0**-22)


class GatedHead:
    def __init__(self, path, calibration=None):
        self.head = SharedHead.load(path, np.float32)
        self.common = np.float32(0)
        self.projection = None
        if calibration is not None:
            raw = np.load(calibration, allow_pickle=False)
            if raw.size == 1:
                self.common = np.float32(raw.item())
            else:
                self.projection = raw.astype(np.float32)

    def inputs(self, h, z):
        code = h @ self.head.basis
        residual = code @ self.head.decoder
        return code, np.abs(residual) >= np.float32(0.001), z + residual

    def __call__(self, h, z):
        code, active, proposal = self.inputs(h, z)
        shift = self.common if self.projection is None else np.dot(code, self.projection)
        return np.where(active, proposal + shift, z)


def expected_rows():
    out = []
    for i in range(6,12):
        src = (WORK / "packets" / f"doc{i+1:02d}.pure").read_bytes()
        stride = (len(src)-44)//2
        out.extend(src[44+j*stride:44+(j+1)*stride] for j in range(2))
    return out


def prepare():
    rt = r.qeval(r.QEV)
    torch = rt[0]
    assert torch.backends.cpu.get_cpu_capability() == "AVX2" and torch.get_num_threads() == 1
    z = np.load(RAW / "native-logits.npy", allow_pickle=False)[12:]
    h = np.load(RAW / "hidden.npy", allow_pickle=False)[12:]
    targets = expected_rows()
    report = {}
    for w in read(RAW / "fit.json")["heads"]:
        model = GatedHead(RAW / (w + ".npz"))
        cached = [model.inputs(hi,zi) for hi,zi in zip(h,z)]
        def check(i, shift):
            code, active, proposal = cached[i]
            output = np.where(active, proposal + np.float32(shift), z[i])
            return physical_row(rt, output, 14337) == targets[i]
        success = [check(i,0) for i in range(12)]
        rec = {"zero_accepted":success}
        if all(success):
            params = np.zeros(1, np.float32)
            rec["selected"] = "zero"
        else:
            # Cheap necessary filter: the peak ID and its stored log probability have to match.
            # Successful peak checks are always followed by a comparison of the entire row.
            peak_ids = z.argmax(1)
            peak = [torch.from_numpy(row).log_softmax(-1)[j].item() for row,j in zip(z,peak_ids)]
            tested = []
            for i, (_, active, proposal) in enumerate(cached):
                accept = []
                prefiltered = 0
                for k in GRID:
                    a = np.where(active, proposal + np.float32(k)*UNIT, z[i])
                    if torch.from_numpy(a).log_softmax(-1)[peak_ids[i]].item() != peak[i]:
                        prefiltered += 1
                        continue
                    if physical_row(rt,a,14337) == targets[i]:
                        accept.append(k)
                tested.append(dict(accepted=accept, rejected=len(GRID)-len(accept), prefiltered=prefiltered))
            rec["shift_trials"] = tested
            common = next((k for k in GRID if all(k in t["accepted"] for t in tested)), None)
            if common is not None:
                params = np.array([common*UNIT], dtype=np.float32)
                rec["selected"] = "common"
            elif all(t["accepted"] for t in tested):
                codes = np.stack([c for c,_,_ in cached])
                nearest = [t["accepted"][0] for t in tested]
                for mode in ("nearest","midpoint"):
                    desired = []
                    for k,t in zip(nearest,tested):
                        lo=hi=k
                        if mode=="midpoint":
                            while lo-1 in t["accepted"]: lo-=1
                            while hi+1 in t["accepted"]: hi+=1
                        desired.append((lo+hi)/2*float(UNIT))
                    params = np.linalg.solve(codes.astype(float), np.array(desired)).astype(np.float32)
                    accepts = [check(i, np.dot(c, params)) for i,c in enumerate(codes)]
                    rec[mode] = dict(accepts=accepts, achieved=[float(np.dot(c,params)) for c in codes], desired=desired)
                    if all(accepts):
                        break
                rec["selected"] = mode
            else:
                params = np.zeros(1, np.float32)
                rec["selected"] = "unreached; zero retained"
        np.save(RAW / (w + "-shift.npy"), params, allow_pickle=False)
        print(w, rec["selected"], sum(success), flush=True)
        report[w] = rec
    (RAW / "gate-calibration.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")


def execute():
    models = {}
    for w in read(RAW / "fit.json")["heads"]:
        path = RAW / (w + ".npz")
        models[w + "-gate-zero"] = GatedHead(path)
        models[w + "-gate-final"] = GatedHead(path, RAW / (w + "-shift.npy"))
    outputs = {key:[] for key in models}
    def consume(hidden, native):
        for h, z in zip(hidden, native, strict=True):
            for name,model in models.items():
                outputs[name].append(model(h,z))
    perform(consume)
    for key,values in outputs.items():
        np.save(RAW / (key+".npy"), np.stack(values), allow_pickle=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","execute"))
    a=p.parse_args()
    {"prepare":prepare,"execute":execute}[a.stage]()
