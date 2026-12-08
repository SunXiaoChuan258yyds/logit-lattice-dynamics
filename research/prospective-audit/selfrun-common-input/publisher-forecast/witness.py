"""Post-reveal physical audit of the sole mixed-only published pair."""
import argparse
import importlib.util
from pathlib import Path
import tempfile

from study import (HERE, RAW, STUDY, admitted, binding, dense_certificate, digest, framehash,
                   getrows, matrix, np, partitions, r, read, rounding, runtime, save, write_packet)

REL = "a83cc6830b4e7e5d4f0b40a320d373f34b4a97a7"


def audit():
    binding(HERE/"dense.json",REL)
    binding(HERE/"decisions.json",REL)
    script = STUDY/"heldout-layout/real-menu-witness/search.py"
    spec = importlib.util.spec_from_file_location("physical_witness_search",script)
    search = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(search)
    fam, doc, a,b = "pythia","doc07","I1","P1"
    pred = read(HERE/"prediction.json")
    receipt = pred["documents"][fam][doc]["seal"]
    frame = read(HERE/"frame.json")[fam]
    j = [d["id"] for d in frame["rows"]["documents"]].index(doc)
    ix = slice(2*j,2*j+2)
    src = np.asarray(matrix(fam,"teacher",read(HERE/"teacher-capture.json"))[ix]).copy()
    cap = read(HERE/"candidates-capture.json")
    mats = {n:matrix(fam,n,cap)[ix] for n in [a,b]}
    paid = getrows(fam,"pure",doc,frame,receipt)
    rt = runtime()
    original = (RAW/fam/"packets"/(doc+".pure")).read_bytes()
    stride = (len(original)-r.WIRE.size)//2
    worlds = {"reference":src,"alternative":src.copy()}
    recipes = []
    for i in range(2):
        contrast = mats[a][i].astype(float)-mats[b][i].astype(float)
        ids = paid[i][0]
        block = original[r.WIRE.size+i*stride:r.WIRE.size+(i+1)*stride]
        got = search.find(src[i],ids,contrast,rt,block,True)
        alt = search.construct(src[i],ids,search.ordered(src[i],ids,contrast),got["recipe"])
        assert np.array_equal(src[i,ids],alt[ids]) and search.physical_row(rt,alt,len(ids))==block
        worlds["alternative"][i] = alt
        recipes.append({k:v for k,v in got.items() if k!="trials"})
    outcomes = {}
    m = {a+"/"+b:(a,b)}
    with r.compiled_writer(r.WRITER,r.ZIG) as (emit,provenance):
        assert admitted(provenance)
        rounding()
        for name,z in worlds.items():
            outcome = dense_certificate(z,mats,m,partitions(mats))
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                files = {k:write_packet(folder,k,doc,z,z.shape[1],framehash(frame),rt,emit) for k in ["pure","mixed"]}
                assert (folder/(doc+".pure")).read_bytes()==original and files["pure"]==receipt["pure"]
                if name=="reference":
                    assert files==receipt and outcome["bounds"]=={a+"/"+b:read(HERE/"dense.json")["models"][fam][doc]["bounds"][a+"/"+b]}
                outcomes[name]=dict(teacher_rows_sha256=search.sha(z.tobytes()),wire=files,dense=outcome)
    old = outcomes["reference"]["dense"]["bounds"][a+"/"+b]
    new = outcomes["alternative"]["dense"]["bounds"][a+"/"+b]
    return dict(stage="post-reveal mechanism audit",family=fam,document=doc,menu=[a,b],outcomes=outcomes,
                recipe=recipes,search_sha256=digest(script),strict_incompatible=old[0]>.0001 and new[1]<-.0001,
                mixed_changed=outcomes["reference"]["wire"]["mixed"]!=outcomes["alternative"]["wire"]["mixed"])


if __name__=="__main__":
    save(HERE/"witness.json",audit())

