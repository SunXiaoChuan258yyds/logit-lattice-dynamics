"""Verify registered, stronger-native, paid and independent certificates. Optional physical search repeat."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from reader import HERE, canonical, digest
from verify_replay import run as replay
from independent_certificate import compute
from both_headers import run as headers
from search_witness import search


def check(x,msg):
    if not x:raise ValueError(msg)


def compare_sets():
    old=json.loads((HERE/"outcomes.json").read_bytes())["decisions"]
    full=json.loads((HERE/"both-headers.json").read_bytes())["rows"]
    key=lambda r:(r["document"],r["bits"],tuple(r["pair"]))
    maps={key(r):r for r in full}
    check(len(maps)==len(old)==36,"Missing decisions")
    winners=lambda b:1 if b[0]>.0001 else -1 if b[1]<-.0001 else 0
    table=[]
    for bits in (4,6,8):
        group={key(r):r for r in old if r["bits"]==bits}
        check(len(group)==12,"Wrong width denominator")
        native={k for k,r in group.items() if winners(maps[k]["bounds"])}
        paid={k for k,r in group.items() if winners(r["paid"])}
        check(all(winners(maps[k]["bounds"])==winners(group[k]["paid"]) for k in native&paid),"Readers disagree")
        table.append([bits,len(native),len(paid),len(native&paid),len(native|paid)])
    check(table==[[4,0,0,0,0],[6,8,7,6,9],[8,10,10,10,10]],"Intersection or union differs")
    return table


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zig",type=Path,default=Path(tempfile.gettempdir())/"codex-progressive-zig-013/ziglang/zig.exe")
    parser.add_argument("--repeat-search",action="store_true")
    a=parser.parse_args()
    subprocess.run([sys.executable,"-B",str(HERE/"check_theory.py")],check=True)
    reconstruction=replay(a.zig)
    check(canonical(compute())==(HERE/"six-bit-independent.json").read_bytes(),"Independent bound differs")
    check(canonical(headers())==(HERE/"both-headers.json").read_bytes(),"Native header evidence differs")
    physical=json.loads((HERE/"physical-search.json").read_bytes())
    timed=physical.pop("elapsed_seconds")
    data=[r for t in physical["trials"] for r in t["starts"]]
    check(len(physical["trials"])==12 and len(data)==288 and sum(r["calls"] for r in data)==9216,"Physical attempt count")
    check(sum(r["complete_matches"] for r in data)==0 and min(r["best_word_mismatches"] for r in data)==425,"Physical report differs")
    if a.repeat_search:
        check(search(a.zig)==physical,"Recomputed complete physical ledger differs")
    print(json.dumps({"native_paid_intersection_union":compare_sets(),"raw_rows":reconstruction["registered_logit_rows"],
                      "raw_bytes":reconstruction["data_bytes"],"physical_replayed_now":a.repeat_search,
                      "physical_original_seconds":timed,"six_bit_certificate_sha256":digest((HERE/"six-bit-independent.json").read_bytes())}))
