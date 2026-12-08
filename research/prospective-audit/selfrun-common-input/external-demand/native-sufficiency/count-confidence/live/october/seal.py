"""Write and seal the one predeclared independent reference record before the new GGUF forward."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from encode import encode
from archive import restore
from runtime import oracle


def main():
    old=json.loads((HERE.parent/"write.json").read_bytes())
    cache=HERE/"secondary.qcert"
    if cache.exists():
        raise SystemExit("A secondary physical record exists. Use its receipt instead of redrawing.")
    packed=oracle.ROOT.parent/"native-archive-validation/lossless.nka"
    assert hashlib.sha256(packed.read_bytes()).hexdigest()==old["compressed_source_sha256"]
    with tempfile.TemporaryDirectory() as tmp:
        raw=Path(tmp)/"registered.kld"
        assert restore(packed,raw)["restored_sha256"]==old["source_sha256"]
        result=encode(raw,cache,old["source_sha256"])
    assert hashlib.sha256(cache.read_bytes()).hexdigest()==result["sha256"]!=old["sha256"]
    result.update(registration="9f95008",compressed_source_sha256=old["compressed_source_sha256"])
    (HERE/"secondary-write.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(result["bytes"],result["sha256"])


if __name__=="__main__":
    main()
