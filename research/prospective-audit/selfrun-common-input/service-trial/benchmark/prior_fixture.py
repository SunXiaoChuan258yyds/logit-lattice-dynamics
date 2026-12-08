"""Check the new offset-only implementation against real, previously revealed rows."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile

from forecast import runtime
from decisions import certify, partitions, point, roster
from packets import KINDS, STUDY, admitted, np, r, read_packet, rounding, write_packet


def check(family):
    ref = STUDY/"heldout-layout"
    folder = r.BASE/"selfrun-common-input/heldout-layout"/family
    receipts = r.read(ref/(family+"-packets.json"))
    first = r.read(folder/"blind-rows.json")
    saved = json.loads(gzip.decompress((ref/"header-control"/(family+".json.gz")).read_bytes()))["rows"]
    rowsha, v = r.digest(folder/"rows.json"), receipts["v"]
    assert rowsha == receipts["rows_sha256"]
    z = np.load(folder/"teacher.npy",mmap_mode="r",allow_pickle=False)
    env = runtime()
    menus = {"ddd/dgu/uuu":("ddd","dgu","uuu")}
    arrays = {a:np.load(folder/(a+".npy"),mmap_mode="r",allow_pickle=False)[:2] for a in roster(menus)}
    parts = partitions(arrays)
    with r.compiled_writer(r.WRITER,r.ZIG) as (emit,prov), tempfile.TemporaryDirectory() as tmp:
        assert admitted(prov)
        rounding()
        for k in KINDS:
            rec = write_packet(Path(tmp),k,"doc01",z[:2],v,rowsha,env,emit)
            assert rec == receipts["files"]["doc01"][k]
            assert (Path(tmp)/("doc01."+k)).read_bytes() == (folder/"packets"/("doc01."+k)).read_bytes()
            rows = read_packet(Path(tmp),k,"doc01",2,v,rowsha,rec)
            result = certify(k,rows,arrays,menus,parts,True,ablation=True)
            scores = point(k,rows,arrays,menus,env)
            tag = {"pure":"bitmap.offset","mixed":"bitmapmix.offset","native":"native8"}[k]
            ptag = {"pure":"bitmap","mixed":"bitmapmix","native":"native8"}[k]
            for i in range(2):
                assert all(list(b[i]) == first[i]["bounds"][tag][key] for key,b in result["row_base"].items())
                assert all(vals[i] == first[i]["points"][ptag][a] for a,vals in scores["rows"].items())
                if k != "pure":
                    for state, bank in (("on",result["row_header"]),("off",result["single_field"]["row_header"])):
                        assert all(list(b[i]) == saved[i]["bounds"][tag+"."+state][key] for key,b in bank.items())
            print(family,k,"identical bytes, points and endpoints",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family",choices=("smol360","lfm350"))
    check(p.parse_args().family)
