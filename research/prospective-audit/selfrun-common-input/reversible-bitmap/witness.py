"""Physically re-emit original and refined bytes on the two published LFM alternative teachers."""
import importlib.util
import hashlib
import json
from pathlib import Path

from codec import STUDY, TAG, encode, np, ref, unpack_envelope
from frames import RAW, WORK, read


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run():
    historical=STUDY/"heldout-layout/real-menu-witness"
    reconstruct=load_module("reconstruct_altered_teachers",historical/"reconstruct.py")
    # The original bitmap writer imports its own qeval environment.
    import sys
    sys.path.insert(0,str(STUDY/"census/qeval-certificate"))
    bm=load_module("old_bitmap_writer",STUDY/"census/mixed-record/bitmap/run.py")
    source=WORK/"heldout-layout/lfm350"
    spec=read(historical/"recipes.json")
    mats, paid=reconstruct.corpus(spec,source)
    runtime=ref.qeval(ref.QEV)
    seal=read(STUDY/"heldout-layout/lfm350-packets.json")
    report={}
    for name in spec["worlds"]:
        rows=reconstruct.alternative(name,spec["worlds"],mats,paid)
        teacher=np.frombuffer(b"".join(rows),"<f4").reshape(12,-1)
        dest=RAW/"witness"/name
        dest.mkdir(parents=True,exist_ok=True)
        result={}
        for j,doc in enumerate(spec["pure_files"]):
            path=dest/(doc+".pure")
            bm.write_doc(path,"pure",doc,[2*j,2*j+1],65536,seal["rows_sha256"],teacher,None,runtime)
            orig=path.read_bytes()
            assert orig==(source/"packets"/(doc+".pure")).read_bytes()
            child={}
            for kind in TAG:
                altered=encode(orig,teacher[2*j:2*j+2],kind)
                assert len(altered)==len(orig) and unpack_envelope(altered)[0]==orig
                observed=(RAW/"lfm350"/(doc+"."+kind)).read_bytes()
                child[kind]=dict(altered_sha256=hashlib.sha256(altered).hexdigest(),
                                 observed_sha256=hashlib.sha256(observed).hexdigest(),
                                 different=observed!=altered)
            result[doc]=child
        report[name]=result
        print(name,{k:sum(x[k]["different"] for x in result.values()) for k in TAG},flush=True)
    (RAW/"witness/physical-rewrite.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
