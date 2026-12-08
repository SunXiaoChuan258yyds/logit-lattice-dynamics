"""Audits every native document/batch and teacher cell without the original replay."""
from collections import Counter
import csv
from fractions import Fraction
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import time

from edges import ALL, IDS, PAIRS, TRIPLES, EdgeAudit, own_pairs

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent
FILES = ["gum",*[f"panel-{i:02d}" for i in range(1,9)]]


def load():
    by_label = {}
    provenance = {}
    for label in FILES:
        raw = (INPUT/(label+".f64.gz")).read_bytes()
        blob = gzip.decompress(raw)
        meta = json.loads((INPUT/(label+".json")).read_bytes())
        assert meta["ledger_sha256"] == hashlib.sha256(blob).hexdigest()
        positions = list(struct.iter_unpack("<36d",blob))
        assert len(positions)*36 == meta["row_scores"] and len(positions)==len(meta["documents"])
        by_label[label] = list(zip(meta["documents"],positions))
        provenance[label] = {"gzip_sha256":hashlib.sha256(raw).hexdigest(),"uncompressed_sha256":meta["ledger_sha256"],
                             "compressed_bytes":len(raw),"uncompressed_bytes":len(blob),"positions":len(positions)}
    return by_label,provenance


def units(groups):
    for family,labels in (("gum",FILES[:1]),("tiny",FILES[1:])):
        accumulated = []
        for name in labels:
            rows = groups[name]
            accumulated.extend(rows)
            for doc in dict.fromkeys(s for s,_ in rows):
                sample = [v for s,v in rows if s==doc]
                yield family,doc,"document",sample
            if family=="tiny":
                yield family,name,"batch",[v for _,v in rows]
        yield family,"all","pooled",[v for _,v in accumulated]


def integer_table(rows):
    # as_integer_ratio supplies the exact dyadic rational for each source double.
    ratios = [[v.as_integer_ratio() for v in x] for x in rows]
    denom = max(d for row in ratios for _,d in row)
    total = [sum(row[i][0]*(denom//row[i][1]) for row in ratios) for i in range(36)]
    return [total[i:i+6] for i in range(0,36,6)],denom*len(rows)


def cert(audit,cell,menu,pair,full):
    mid = Fraction(pair+full,2)
    sinks, edges, cycle = audit.edges_at(cell,menu,mid)
    assert not sinks and len(cycle)==3
    for m in own_pairs(menu):
        assert audit.edges_at(cell,m,mid)[0]
    return [(a,*edges[a][:2]) for a in cycle]


def main():
    start,cpu = time.perf_counter(),time.process_time()
    inputs,provenance = load()
    original_path = INPUT/"audit.json.gz"
    original = json.loads(gzip.decompress(original_path.read_bytes()))
    previous = {(family,x["unit"]):x for family,entries in original["results"].items() for x in entries}
    seen = set()
    counters = {}
    positive = []
    csv_text = io.StringIO(newline="")
    writer = csv.writer(csv_text,lineterminator="\n")
    writer.writerow(["family","unit","unit_type","scope","cell_mask","menu_mask","worst_pair_exact","full_exact","gap_exact"])
    for family,name,kind,rows in units(inputs):
        unit = previous[family,name]
        seen.add((family,name))
        assert kind==unit["kind"] and len(rows)==unit["positions"]
        table,scale = integer_table(rows)
        assert all(table[t][a]*unit["scale"]==scale*unit["table"][t][a] for t in range(6) for a in range(6))
        audit = EdgeAudit(table)
        counts = counters.setdefault(family+"/"+kind,Counter())
        counts["units"] += 1
        for scope in ("complete","restricted"):
            published = {x["cell"]:x for x in unit[scope]}
            cells = range(1,64) if scope=="complete" else TRIPLES
            assert set(cells)==set(published)
            for cell in cells:
                saved = published[cell]
                if scope=="complete":
                    pair,full,values = audit.maxima(cell)
                    assert values[saved["menu"]]==full
                    menu = next((m for m in TRIPLES if values[m]==full),saved["menu"])
                else:
                    menu = ALL ^ cell
                    assert saved["menu"] == menu
                    pair = max(audit.threshold(cell,m) for m in own_pairs(menu))
                    full = audit.threshold(cell,menu)
                gap = full-pair
                assert all(x*unit["scale"]==saved[k]*scale for x,k in [(pair,"binary"),(full,"full"),(gap,"signed_gap")])
                tests = {"positive":gap>0, "registered":pair*10000<=scale<full*10000, "material":gap*5000>=scale}
                assert all(saved[k]==v for k,v in tests.items())
                counts[scope+"_records"] += 1
                counts[scope+"_"+("positive" if gap>0 else "negative" if gap<0 else "zero")] += 1
                for key in ("registered","material"):
                    counts[scope+"_"+key] += int(tests[key])
                if gap>0:
                    cycle = cert(audit,cell,menu,pair,full)
                    positive.append({"family":family,"unit":name,"kind":kind,"scope":scope,"cell_mask":cell,"menu_mask":menu,
                                     "pair":str(Fraction(pair,scale)),"full":str(Fraction(full,scale)),"cycle_edges":[list(x) for x in cycle]})
                writer.writerow([family,name,kind,scope,cell,menu,*[str(Fraction(x,scale)) for x in (pair,full,gap)]])
    assert seen==set(previous) and len(seen)==130
    membership = {"gum/document":24,"gum/pooled":1,"tiny/document":96,"tiny/batch":8,"tiny/pooled":1}
    assert {k:v["units"] for k,v in counters.items()} == membership
    raw_csv = csv_text.getvalue().encode("utf-8")
    table_path = HERE/"cell-endpoints.csv.gz"
    if table_path.exists():
        assert gzip.decompress(table_path.read_bytes()) == raw_csv
    else:
        table_path.write_bytes(gzip.compress(raw_csv,mtime=0))
    out={"inputs":provenance,"reference_result_sha256":hashlib.sha256(original_path.read_bytes()).hexdigest(),"units":len(seen),
         "complete_records":len(seen)*63,"restricted_records":len(seen)*20,"exact_endpoint_table_sha256":hashlib.sha256(raw_csv).hexdigest(),
         "counts":dict(counters),"positive_certificates":positive,"edge_indexing":"[losing action, better action, witness teacher]; zero-based historical indices",
         "execution":{"wall_seconds":time.perf_counter()-start,"process_cpu_seconds":time.process_time()-cpu,"model_forwards":0}}
    report_path = HERE/"ledger-check.json"
    if report_path.exists():
        saved = json.loads(report_path.read_bytes())
        assert {k:v for k,v in saved.items() if k!="execution"} == {k:v for k,v in out.items() if k!="execution"}
    else:
        report_path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(out["units"],out["complete_records"],out["restricted_records"],len(positive),out["exact_endpoint_table_sha256"],out["execution"])


if __name__=="__main__":
    main()
