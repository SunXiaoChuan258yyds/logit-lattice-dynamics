"""Check every new row and scope against archived dense enclosures and replay the finite-menu ledger."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]
MIX=HERE.parent/"mixed-record"
SEAL="8d26b67ff960944eac63d709c112f81221eaf6c6"
MODES=("native","indexed_offset","indexed_avx2","bitmap_offset","bitmap_avx2")
GAMMA=F(1,10000)


def read(path):
    return json.loads(path.read_bytes())


def outward_mean(xs,up):
    direction=math.inf if up else -math.inf
    return math.nextafter(math.nextafter(math.fsum(xs),direction)/len(xs),direction)


def mean_interval(xs):
    return [outward_mean([x[i] for x in xs],bool(i)) for i in (0,1)]


def regrets(menu,bounds):
    def bound(a,b):
        return 0. if a==b else bounds[a+"/"+b][1] if a<b else -bounds[b+"/"+a][0]
    return {a:max(bound(a,b) for b in menu) for a in menu}


def actions(menu,bounds):
    return sorted(a for a,x in regrets(menu,bounds).items() if F(x)<=GAMMA)


def intersect(a,b):
    c=[max(a[0],b[0]),min(a[1],b[1])]
    assert c[0]<=c[1]
    return c


def dense_rows(panel,family,pairs):
    if panel=="census":
        raw=(STUDY/"records/dense-rows.jsonl").read_bytes()
        assert hashlib.sha256(raw).hexdigest()=="6dab86d32911abe96b2c5e44a893e0e9551295e6ab79220d49068a1bb8769fe7"
        objs=map(json.loads,raw.splitlines())
        by={r["candidate"]:r["rows"] for r in objs if r.get("family")==family and "candidate" in r}
        return {a+"/"+b:[[F(x[2])-F(y[3]),F(x[3])-F(y[2])] for x,y in zip(by[a],by[b],strict=True)] for a,b in pairs}
    raw=(STUDY/"natural/records/position-risks.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="5f4f73df626074f28f8e712f9cd87c49af4f39483c40ab2272416967cd866c5f"
    obj=json.loads(raw)
    rows=obj["units"][panel+"/"+family]
    cols=obj["columns"]
    return {a+"/"+b:[[F(x[cols.index(f"{a}-{b}_lower")]),F(x[cols.index(f"{a}-{b}_upper")])] for x in rows] for a,b in pairs}


def combine_scope(items,pairs):
    return {m:{k:mean_interval([row[m][k] for row in items]) for k in pairs} for m in MODES}


def collect(panel,family,ablation=False,thresholds=False):
    tag=panel+"-"+family
    folder="ablation-records" if ablation else "records"
    obj=json.loads(gzip.decompress((HERE/folder/(tag+".json.gz")).read_bytes()))
    if ablation:
        assert obj["ablation"]=="9d697685a6dc48bc3ce5cf019c142a81735a1abf"
    else:
        assert "ablation" not in obj
    is_c=panel=="census"
    published=STUDY/"census/records" if is_c else STUDY/"natural/records"/panel
    pred=read(published/(family+"-forecast.json"))
    native_manifest=(STUDY/"records"/family/"packets.json") if is_c else published/(family+"-packets.json")
    packets=read(native_manifest)
    indexed=read(MIX/"records"/(tag+".json"))
    bitmap=read(MIX/"bitmap"/(tag+".json"))
    pure=read(HERE.parent/"qeval-certificate/upper-bounds"/(tag+".json"))
    menus=bitmap["menus"]
    assert menus==({k:v["names"] for k,v in pred["menus"].items()} if is_c else {"all":pred["names"]})
    assert obj["panel"]==panel and obj["family"]==family and obj["protocol"]==SEAL
    assert obj["rows_sha256"]==pred["rows_sha256"]==packets["rows_sha256"]==indexed["rows_sha256"]==bitmap["rows_sha256"]
    assert obj["candidates"]==pred["candidate_sha256"]==indexed["candidates"]==bitmap["candidates"]
    pairs=sorted({tuple(sorted(pair)) for menu in menus.values() for pair in itertools.combinations(menu,2)})
    truth=dense_rows(panel,family,pairs)
    keys=list(truth)
    docs=obj["documents"]
    assert list(docs)==[f"doc{i:02d}" for i in range(1,13)]
    minimum={m:math.inf for m in MODES}
    row_count=0
    traces=defaultdict(Counter)
    aggregated={}
    all_rows=[]
    for doc,detail in docs.items():
        assert detail["receipts"]=={"native":packets["docs"][doc]["native"]["8"],"indexed":indexed["packets"][doc],
                                    "bitmap":bitmap["packets"][doc]["mixed"]}
        assert len(detail["rows"])==2
        for row in detail["rows"]:
            assert row["index"]==row_count
            for method,info in row["trace"].items():
                traces[method][info["reason"] or "admitted"]+=1
            assert set(row["bounds"])==set(MODES)
            for method,bounds in row["bounds"].items():
                assert set(bounds)==set(keys)
                for k,(lo,hi) in bounds.items():
                    left,right=truth[k][row_count]
                    assert F(lo)<=left<=right<=F(hi),(tag,doc,row_count,k,method)
                    minimum[method]=min(minimum[method],float(left-F(lo)),float(F(hi)-right))
            row_count+=1
            all_rows.append(row["bounds"])
        aggregated[doc]=combine_scope([x["bounds"] for x in detail["rows"]],keys)
    assert row_count==24
    aggregated["all"]=combine_scope(all_rows,keys)
    entries=[]
    scope_checks=0
    stats={}
    for scope in (["all"] if is_c else ["all",*docs]):
        old_native=pred["tiers"]["8"]["paired"] if is_c else pred["scopes"][scope]["tiers"]["8"]["paired"]
        old_indexed=indexed["panel"] if scope=="all" else indexed["documents"][scope]
        old={"native":old_native}
        for m in ("offset","avx2"):
            old["indexed_"+m]=old_indexed["bounds"][m]
            old["bitmap_"+m]=bitmap["bounds"][scope]["mixed"][m]
        final={m:{k:intersect(aggregated[scope][m][k],old[m][k]) for k in keys} for m in MODES}
        rr=range(24) if scope=="all" else [r["index"] for r in docs[scope]["rows"]]
        for m in MODES:
            delta=[]
            for k,box in final[m].items():
                true=[sum(truth[k][j][side] for j in rr)/len(rr) for side in (0,1)]
                assert F(box[0])<=true[0]<=true[1]<=F(box[1]),(tag,scope,k,m)
                delta.append((old[m][k][1]-old[m][k][0])-(box[1]-box[0]))
                scope_checks+=1
            stats.setdefault(m,Counter()).update({"pair_scopes":len(delta),"strictly_narrower":sum(x>0 for x in delta)})
        for label,menu in menus.items():
            before={m:actions(menu,b) for m,b in old.items()}
            after={m:actions(menu,b) for m,b in final.items()}
            assert all(set(before[m]).issubset(after[m]) for m in MODES)
            reference={source+"_"+m:actions(menu,b) for m in ("offset","avx2") for source,b in
                       (("pure_indexed",pure["bounds"][scope]["8"][m]),("pure_bitmap",bitmap["bounds"][scope]["pure"][m]))}
            entries.append({"panel":panel,"family":family,"scope":scope,"menu":label,
                            "old":before,"new":after,"reference":reference})
            if thresholds:
                entries[-1]["thresholds"]={m:min(regrets(menu,bounds).values()) for m,bounds in final.items()}
                entries[-1]["pure_thresholds"]={m:min(regrets(menu,bitmap["bounds"][scope]["pure"][m]).values())
                                                for m in ("offset","avx2")}
    audit={"rows":row_count,"pairs_per_row":len(pairs),"checked_row_pair_intervals":row_count*len(pairs)*len(MODES),
           "checked_final_scope_pair_intervals":scope_checks,"row_minimum_dense_slack":minimum,
           "rows_by_format_and_header_condition":dict(traces),"scope_widths":stats,"seconds":obj["seconds"],
           "total_record_bytes":{m:sum(x["receipts"][m]["bytes"] for x in docs.values()) for m in ("native","indexed","bitmap")}}
    return entries,audit


def summarize(rows):
    summary={"menus":len(rows),"methods":{},"pure_comparators":{},"vs_native_two_headers":{},"vs_pure_same_layout":{}}
    for m in MODES:
        old=sum(bool(row["old"][m]) for row in rows)
        new=sum(bool(row["new"][m]) for row in rows)
        gains=sum(bool(row["new"][m]) and not row["old"][m] for row in rows)
        losses=sum(bool(row["old"][m]) and not row["new"][m] for row in rows)
        summary["methods"][m]={"old":old,"new":new,"gains":gains,"losses":losses,"unresolved":len(rows)-new,
                              "extra_eligible_actions":sum(len(row["new"][m])-len(row["old"][m]) for row in rows)}
        assert new==old+gains-losses
        if m!="native":
            for label,k,slot in (("native","native","vs_native_two_headers"),("pure","pure_"+m,"vs_pure_same_layout")):
                diff=Counter()
                for row in rows:
                    left=bool(row["new"][m])
                    right=bool(row["new" if label=="native" else "reference"][k])
                    diff["both" if left and right else "mixed_only" if left else "comparator_only" if right else "neither"]+=1
                summary[slot][m]={key:diff[key] for key in ("both","mixed_only","comparator_only","neither")}
    if rows:
        for name in rows[0]["reference"]:
            summary["pure_comparators"][name]=sum(bool(r["reference"][name]) for r in rows)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only",choices=("natural","census"))
    p.add_argument("--summary",type=Path)
    p.add_argument("--ledger",type=Path)
    args=p.parse_args()
    groups=defaultdict(list)
    audits={}
    ledger=[]
    for panel in ("census","panel1","panel2"):
        if args.only and (panel=="census")!=(args.only=="census"):
            continue
        for family in ("smol135","qwen05"):
            rows,audits[panel+"/"+family]=collect(panel,family)
            ledger.extend(rows)
            for row in rows:
                group="census" if panel=="census" else "natural-panels" if row["scope"]=="all" else "natural-documents"
                groups[group].append(row)
                groups[group+"/"+family].append(row)
    result={"protocol":SEAL,"gamma":"1/10000","audit":audits,"groups":{g:summarize(rows) for g,rows in groups.items()}}
    for group,rec in result["groups"].items():
        print(group,rec["menus"]," ".join(f"{m}:{v['old']}>{v['new']}" for m,v in rec["methods"].items()))
    for path,data in ((args.summary,result),(args.ledger,ledger)):
        if path:
            raw=(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
            if path.exists():
                if path.read_bytes()!=raw:
                    raise FileExistsError(path)
            else:
                path.write_bytes(raw)


if __name__=="__main__":
    main()
