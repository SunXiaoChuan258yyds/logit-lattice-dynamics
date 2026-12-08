"""Freeze mixed-record publisher choices without looking at reference rows or QA outcomes."""
import argparse
from pathlib import Path
from forecast import panel,r,PROTOCOL

PUBLISHERS=("bartowski","mradermacher","quantfactory")
QA_REGISTRATION="a83e92026e6b0edaadaffe8cc246c5deff40b168"


def run(work,family,out):
    base=work/family
    packet=r.read(base/"packets/packets.json")
    row_file=base/"rows.json"
    rows=r.read(row_file)
    rows_hash=r.digest(row_file)
    r.require(rows_hash==packet["rows_sha256"] and rows["family"]==packet["family"]==family,"Row binding")
    docs={x["doc"]:[x["row"]] for x in rows["rows"]}
    r.require(len(docs)==len(rows["rows"])==48,"Expected one position per title")
    paths={k:base/(k+".npy") for k in PUBLISHERS}
    receipts={k:r.read(base/(k+"-first.json")) for k in PUBLISHERS}
    r.require(all(x["rows_sha256"]==rows_hash and x["registration"]==QA_REGISTRATION for x in receipts.values()),
              "Wrong QA candidate frame")
    result=panel(base/"packets",base/"mixed-packets",docs,rows["width"],rows_hash,packet["docs"],
                 paths,{"all":PUBLISHERS},True)
    r.require(all(result["candidates"][k]==receipts[k]["first_logits_sha256"] for k in PUBLISHERS),"Wrong candidate file")
    result.update(family=family,qa_registration=QA_REGISTRATION,packet_manifest_sha256=r.digest(base/"packets/packets.json"))
    out.parent.mkdir(parents=True,exist_ok=True); r.save(out,result)
    print(family,result["decisions"]["all"],"bytes",result["bytes"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--family",choices=("lfm350","smol360"),required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.work,a.family,a.out)
