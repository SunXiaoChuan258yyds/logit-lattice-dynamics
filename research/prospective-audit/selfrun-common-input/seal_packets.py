"""Record physical teacher-cache identities before any local candidate recipe is drawn."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
FAMILIES=("smol135","qwen05")


def digest(p):
    with p.open("rb") as stream:
        h=hashlib.sha256()
        for chunk in iter(lambda:stream.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def seal(work):
    manifests={}
    for family in FAMILIES:
        d=work/family
        rec=json.loads((d/"teacher-capture.json").read_bytes())
        packet_dir=d/"packets"
        pfile=packet_dir/"packets.json"
        pkt=json.loads(pfile.read_bytes())
        assert rec["family"]==pkt["family"]==family and rec["rows_sha256"]==pkt["rows_sha256"]==digest(d/"rows.json")
        assert rec["sha256"]==pkt["teacher_sha256"]==digest(d/"teacher.npy")
        assert sorted(pkt["docs"])==[f"doc{i:02d}" for i in range(1,13)]
        for doc,info in pkt["docs"].items():
            native=packet_dir/(doc+".native")
            assert digest(native)==info["native"]["8"]["sha256"]
            with native.open("rb") as stream:
                prefix=stream.read(info["native"]["4"]["bytes"])
            assert hashlib.sha256(prefix).hexdigest()==info["native"]["4"]["sha256"]
            for bit,q in info["topk"].items():
                assert digest(packet_dir/(doc+".q"+bit))==q["sha256"]
        assert not (d/"candidates-capture.json").exists()
        manifests[family]=dict(packet_manifest_sha256=digest(pfile),teacher_sha256=rec["sha256"],
            rows_sha256=rec["rows_sha256"],teacher_capture_sha256=digest(d/"teacher-capture.json"),
            source_model_sha256=rec["model_sha256"],packet_contents=pkt["docs"])
    if list((work/"weights").glob("*.gguf")):
        raise ValueError("Expected an empty menu before draw")
    return {"preregistration":"9c65b46781712bfe4af0b2029d38adb0aa533103","families":manifests,
            "writer_source_sha256":digest(HERE/"readers.py"),"menu_source_sha256":digest(HERE/"menus.py"),
            "capture_source_sha256":digest(HERE/"capture.py")}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    result=seal(args.work)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write("\n")
    print(digest(args.out))

