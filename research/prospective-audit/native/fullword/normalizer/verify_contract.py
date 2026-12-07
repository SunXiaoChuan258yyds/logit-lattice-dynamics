"""Validate or repeat the two whole-word queries from physically restricted inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
E=HERE/"evidence"
CASES={"ucrt-header-reader.json":"two native headers","supplemental-reader.json":"supplemental mass file"}


def packed(x):
    return (json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def check(ok):
    if not ok:
        raise ValueError("Full-word input-contract verification failed")


def repeat(work):
    def case(name):
        source=(E/name).read_bytes()
        old=json.loads(source)
        with TemporaryDirectory(prefix="paid-words-only-") as folder:
            d=Path(folder)
            for filename in ("rom.npy","static.npy"):
                os.link(work/"capture"/filename,d/filename)
            os.link(work/"native/cell-0.u16",d/"paid.u16")
            args=["--error","0.000006","0.0000001"]
            if name=="supplemental-reader.json":
                os.link(E/"qwen16-total.bin",d/"mass.bin")
                args=["--sidecar",str(d/"mass.bin")]
            contents=sorted(p.name for p in d.iterdir())
            subprocess.run([sys.executable,"-B",str(HERE/"normalizer.py"),"read","--candidates",str(d),
                            "--packet",str(d/"paid.u16"),"--receipt",str(d/"output.json"),*args],
                           check=True,cwd=d,stdout=subprocess.DEVNULL)
            raw=(d/"output.json").read_bytes()
        new=json.loads(raw)
        changes={k:new[k] for k in ("input_contract","cpu_seconds","wall_seconds")}
        check({**old,**changes}==new and packed(new)==raw)
        return {"original_receipt_sha256":sha256(source).hexdigest(),"strict_receipt_sha256":sha256(raw).hexdigest(),
                "data_inputs":contents,"changed_fields":changes,"rows":len(new["rows_observed"]),
                "paid_bytes":new["teacher_packet_bytes"],"row_results_sha256":sha256(packed(new["rows_observed"])).hexdigest()}
    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(zip(CASES,pool.map(case,CASES)))


def verify(receipt):
    public=(HERE/"fullword-inputs.json").read_bytes()
    desc=json.loads(public)
    check(set(desc)=={"rows","vocab","ordered_article_ids","candidate_sha256","paid_packet_sha256","paid_header_tag"})
    check(set(receipt)==set(CASES))
    for name,checkdata in receipt.items():
        raw=(E/name).read_bytes()
        old=json.loads(raw)
        delta=checkdata["changed_fields"]
        check(set(delta)=={"input_contract","wall_seconds","cpu_seconds"})
        check(delta["input_contract"]=={"mode":"paid-words-and-common-inputs","sha256":sha256(public).hexdigest()})
        check(sha256(raw).hexdigest()==checkdata["original_receipt_sha256"])
        check(sha256(packed({**old,**delta})).hexdigest()==checkdata["strict_receipt_sha256"])
        check(sha256(packed(old["rows_observed"])).hexdigest()==checkdata["row_results_sha256"])
        check(old["candidate_sha256"]==desc["candidate_sha256"] and old["native_sha256"]==desc["paid_packet_sha256"])
        check(old["meta_sha256"]==desc["paid_header_tag"] and desc["vocab"]==old["vocab"] and desc["rows"]==old["rows"])
        check(checkdata["rows"]==len(old["rows_observed"])==96)
        check([r["scored_document"] for r in old["rows_observed"]]==[a for a in desc["ordered_article_ids"] for _ in range(4)])
        side=(name=="supplemental-reader.json")
        check(checkdata["data_inputs"]==sorted(["rom.npy","static.npy","paid.u16"]+(["mass.bin"] if side else [])))
        check(checkdata["paid_bytes"]==old["teacher_packet_bytes"]==47678252+816*side)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path)
    p.add_argument("--receipt",type=Path)
    a=p.parse_args()
    if a.work:
        receipt=repeat(a.work.resolve())
        verify(receipt)
        if a.receipt:
            a.receipt.write_bytes(packed(receipt))
    else:
        verify(json.loads((a.receipt or E/"fullword-contract.json").read_bytes()))
    print("Both 16-bit queries agree on all 96 rows, means, input hashes, paid bytes and actions.")
