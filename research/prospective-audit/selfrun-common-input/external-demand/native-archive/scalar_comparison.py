"""Compare the scalar per-token scorer on preexisting physical forward rows and both native files."""
import hashlib
import json
import math
import sys

import numpy as np
from cli import two_cpus
from fixture import HERE, ROOT, RAW
from archive import NATIVE, layout, take


def hash_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""):
            h.update(block)
    return h.hexdigest()


def run():
    two_cpus()
    sys.path.insert(0,str(HERE.parent/"native-sufficiency"))
    from native_oracle import compiled_oracle
    work=ROOT.parent/"native-archive-validation"
    physical=RAW/"candidate-rows/target/147.npy"
    logits=np.load(physical,allow_pickle=False,mmap_mode="r")
    digest=hash_file(physical)
    manifest=HERE.parent/"cross-evaluator/forwards/target.json"
    if manifest.exists():
        entry,=[v for v in json.loads(manifest.read_bytes())["arrays"] if v["chunk"]==147]
        assert entry["sha256"]==digest
    h=hashlib.sha256()
    values=[]
    with (work/"chunk147.native").open("rb") as x,(work/"restored.native").open("rb") as y,compiled_oracle() as oracle:
        hdr=take(x,NATIVE.size)
        dims=layout(hdr)
        tokens=take(x,dims.table_size)
        assert hdr==take(y,NATIVE.size) and tokens==take(y,dims.table_size) and dims.chunks==1
        labels=np.frombuffer(tokens,"<i4")
        assert logits.shape==(dims.rows,dims.vocab) and logits.dtype==np.dtype("<f4")
        for i,z in enumerate(logits):
            label=int(labels[dims.context//2+1+i])
            a=oracle.score(z,take(x,dims.row_size),label)
            b=oracle.score(z,take(y,dims.row_size),label)
            ab=np.fromiter(a.values(),dtype="<f8").tobytes()
            assert ab==np.fromiter(b.values(),dtype="<f8").tobytes()
            h.update(ab)
            values.append(a)
        assert not x.read(1) and not y.read(1)
        n=len(values)
        avg=lambda k:sum(v[k] for v in values)/n
        q,base=avg("nll"),avg("nll_base")
        cov=avg("nll_nll_base")-q*base
        corr=cov/math.sqrt((avg("nll2")-q*q)*(avg("nll_base2")-base*base))
        report=dict(rows=n,fields_per_row=len(values[0]),all_per_token_bits_identical=True,
                    common_result_sha256=h.hexdigest(),physical_forward_array_sha256=digest,
                    forward_script="../cross-evaluator/forward.py",forward_runtime_threads=4,
                    scalar_metadata=oracle.metadata,aggregate=dict(mean_kld=avg("kld"),mean_ppl_q=math.exp(q),
                    mean_ppl_base=math.exp(base),correlation_percent=100*corr,same_top_percent=100*avg("same_top")))
    (HERE/"scalar-check.json").write_bytes((json.dumps(report,indent=2,sort_keys=True)+"\n").encode())
    print(report["aggregate"],flush=True)


if __name__=="__main__":
    run()
