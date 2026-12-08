"""Recover after a report-only failure. Verify both full restorations; never fabricate a lost timer."""
import csv
import gzip
import hashlib
import json
import struct
import time
from input import DATA,HERE,N,OBJ,PREFIX,put,sha,event
from pilot_eval import archive,bind
from stock import get_rows
from validate_stock import finish,restore_check


def size_pairs(path,mode):
    sizes=[]
    with path.open("rb") as f:
        assert f.read(9)==archive.PREFIX+mode
        dims=archive.layout(f.read(20))
        f.seek(dims.table_size,1)
        for i,packet in get_rows(f,dims):
            sizes.append(len(packet))
        footer=f.read(104)
        assert footer[:40]==archive.END+bytes.fromhex(OBJ["sha256"]) and not f.read(1)
    return sizes,footer[40:72].hex()


def run():
    bind()
    full=DATA/"lossless.nka"
    eff=DATA/"effective.nka"
    seal=HERE/"devvexus-indexed-seal.json"
    if sha(seal)!="aa61c532c76eb362a5594b90bae13eac29ceaaecb27f7e6dcb7a1f62bf2418b0":
        raise ValueError("Pre-census action seal changed")
    source=json.loads((DATA/"stock.json").read_bytes())
    rowfile=HERE/"row-sizes.csv.gz"
    with gzip.open(rowfile,"rt",encoding="ascii") as t:
        ledger=list(csv.DictReader(t))
    assert [int(x["row"]) for x in ledger]==list(range(N))
    rows=[(int(r["full"]),int(r["effective"])) for r in ledger]
    fs,original=size_pairs(full,b"L")
    es,canonical=size_pairs(eff,b"E")
    assert list(zip(fs,es))==rows and original==OBJ["sha256"]
    event("failure_recovery_started",rows=N,row_manifest=sha(rowfile))
    af=restore_check(full,original)
    put(DATA/"verified-full-restore.json",af)
    ae=restore_check(eff,canonical)
    put(DATA/"verified-effective-restore.json",ae)
    assert af["archive_sha256"]==source["sha256"]
    assert ae["archive_sha256"]=="095747eedb8c7d1ca5b97bd8aa216c23371c7af9ee1023c0a521fd73a3299b47"
    lost=json.loads((HERE/"recovery-timing.json").read_bytes())
    common=dict(source_bytes=full.stat().st_size,bytes_processed=eff.stat().st_size,full_sha256=original,
                canonical_sha256=canonical,file_sha256=ae["archive_sha256"],cpu_s=None,wall_s=None,
                timing_evidence="recovery-timing.json",completion_evidence="Original row ledger was written only after independent count, matching table and both whole restores. Rechecked against both packet streams.")
    true=dict(**common,mode="write",bytes_written=eff.stat().st_size,sufficiency_rows=N,
              semantic_check_sha256=json.loads((HERE.parent/"whole-archive/result.json").read_bytes())["verification_kernel_sha256"],
              semantic_arithmetic=["unfused FP32","true FP32 FMA","double then FP32"],**lost["conversion"])
    count=dict(**common,mode="count_only",bytes_written=0,**lost["count_only"])
    put(DATA/"conversion-receipt.json",true)
    put(DATA/"count-receipt.json",count)
    finish(full,eff,rows,rowfile,seal,true,count,af,ae,source)


if __name__=="__main__":
    run()
