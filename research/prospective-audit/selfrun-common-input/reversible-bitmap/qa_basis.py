"""Rebuild a matched bitmap comparison on archived QA rows with physical 64-bit-ID packets."""
import itertools
import json
import sys

from codec import STUDY, ROOT, np, ref
from frames import RAW, read

sys.path.insert(0,str(STUDY/"census/native-header-control"))
import reader as header
from qeval_bounds import physical, prepare_pair


def setup(family):
    folder=ROOT.parent/"publisher-qa"/family
    path=RAW/("qa-"+family)/"basis"
    path.mkdir(parents=True,exist_ok=True)
    source=read(folder/"packets/packets.json")
    rows=read(folder/"rows.json")
    rowhash=ref.digest(folder/"rows.json")
    assert source["rows_sha256"]==rowhash
    assert ref.digest(folder/"teacher.npy")==source["teacher_sha256"]
    assert all(source["writer"].get(k)==v for k,v in header.CONTRACT.items())
    runtime=ref.qeval(ref.QEV)
    teacher=np.load(folder/"teacher.npy",mmap_mode="r")
    assert len(rows["rows"])==len(teacher)==48
    v=rows["width"]
    files={}
    for i,row in enumerate(rows["rows"]):
        doc=row["doc"]
        assert row["row"]==i and doc not in files
        native=next(ref.native_rows(folder/"packets",doc,1,v,rowhash,source["docs"][doc]["native"]))
        files[doc]={}
        for kind in ("pure","mixed"):
            file=path/(doc+"."+kind)
            files[doc][kind], _=header.bitmap.write_doc(file,kind,doc,[i],v,rowhash,teacher,native,runtime)
    (path/"seal.json").write_text(json.dumps(dict(teacher_sha256=source["teacher_sha256"],docs=files),
                                             indent=2)+"\n",encoding="utf8")
    capture=read(folder/"candidates-capture.json")["array_sha256"]
    arrays={}
    for a,sha in capture.items():
        assert ref.digest(folder/(a+".npy"))==sha
        arrays[a]=np.load(folder/(a+".npy"),mmap_mode="r")
    names=sorted(capture)
    names_pair=list(itertools.combinations(names,2))
    groups={}
    all_rows=[]
    for i,doc in enumerate(files):
        pure=header.bitmap.read_doc(path/(doc+".pure"),"pure",doc,1,v,rowhash,files[doc]["pure"])[0][0]
        purebox=physical(*pure,v,"avx2")
        s,h,codes,head=next(header.mixed_rows(path/(doc+".mixed"),"bitmap",doc,1,v,rowhash,files[doc]["mixed"]))
        mixbox=header.HeaderBox("bitmap",s,h,codes,head,True,True)
        row={"pure":{},"mixed":{},"strong":{}}
        norms={a:ref.certified_softmax(arrays[a][i])[2] for a in names}
        for a,b in names_pair:
            c=prepare_pair(arrays[a][i],arrays[b][i],norms[a],norms[b])
            k=a+"/"+b
            row["pure"][k]=purebox.pair(c)
            weak=mixbox.fallback["avx2"].pair(c)
            direct=mixbox.pair(c)["avx2"]
            row["mixed"][k]=weak
            row["strong"][k]=[max(weak[0],direct[0]),min(weak[1],direct[1])]
        groups[doc]=dict(indices=[i],bounds=row)
        all_rows.append(row)
    groups["all"]=dict(indices=list(range(len(all_rows))),bounds={
        mode:{a+"/"+b:ref.intervals([row[mode][a+"/"+b] for row in all_rows]) for a,b in names_pair}
        for mode in ("pure","mixed","strong")})
    (path/"baseline.json").write_text(json.dumps(dict(groups=groups,candidates=capture,names=names),
                                                 indent=2)+"\n",encoding="utf8")
    print(family,len(files),"QA pure/mixed baselines rebuilt",flush=True)


if __name__=="__main__":
    for family in ("lfm350","smol360"):
        setup(family)
