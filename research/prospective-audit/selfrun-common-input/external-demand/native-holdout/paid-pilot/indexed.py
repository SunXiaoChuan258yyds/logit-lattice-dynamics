"""Seal the two compressed-stock inspections before the new archive's canonical census."""
import json
import time
from input import DATA,HERE,ROOT,event,put,sha
from pilot_eval import bind,make_index,raw_uniform_comparator,structural,trial


def seal(label="devvexus"):
    here=DATA if label=="devvexus" else ROOT.parent/"native-holdout-whole"/"ttindall"
    stock=here/"lossless.nka"
    index=here/"lossless.idx" if label=="devvexus" else DATA/"retrospective-existing.idx"
    if label=="devvexus":
        while not (DATA/"stock.json").exists():time.sleep(4)
        identity=json.loads((DATA/"stock.json").read_bytes())["sha256"]
    else:
        identity=json.loads((HERE.parent/"whole-archive/result.json").read_bytes())["archives"]["lossless"]["archive_sha256"]
        make_index(stock,index,identity)
    if sha(stock)!=identity:raise ValueError("Stock identity changed")
    address=DATA/(label+"-constructed.idx")
    rebuilt=make_index(stock,address,identity)
    if sha(address)!=sha(index):raise ValueError("Underlying directory differs")
    rs=[]
    for storage,directory,creation in (("indexed",index,None),("build-index",address,rebuilt)):
        for k in ((14,3) if label=="devvexus" else (3,2)):
            for m in ("certificate","mean32"):
                rs.append(trial(label,storage,k,m,stock,directory,creation))
    if label=="devvexus":
        for k in (14,3):rs.append(raw_uniform_comparator(k))
    p=HERE/(label+"-indexed-seal.json")
    put(p,dict(source_sha256=identity,physical_directory_sha256=sha(index),trials=rs,
               shared=structural(stock.stat().st_size),directory_generation=rebuilt,
               cold_file_validation_bytes=stock.stat().st_size,created_utc_ns=time.time_ns()))
    event("indexed_sealed",label=label,sha256=sha(p))
    return p


if __name__=="__main__":
    import sys
    bind()
    seal(sys.argv[1] if len(sys.argv)>1 else "devvexus")
