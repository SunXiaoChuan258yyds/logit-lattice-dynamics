"""All 4,095 equal-weight subsets of the 12 actual TinyLlama panel-02 documents."""
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time

from check_ledgers import integer_table, load
from edges import ALL, IDS, PAIRS, MENUS, EdgeAudit

ROOT = Path(__file__).resolve().parent


def menu_risks(table, cell):
    out = {}
    for menu in MENUS:
        teachers = IDS[cell & ~menu]
        actions = IDS[menu]
        if not teachers:
            out[menu]=0
            continue
        best = {t:min(table[t][a] for a in actions) for t in teachers}
        out[menu] = min(max(table[t][a]-best[t] for t in teachers) for a in actions)
    return out


def detail(rows,cell,gamma):
    table,scale=integer_table(rows)
    return result(table,scale,cell,gamma)


def result(table,scale,cell,gamma):
    scores=menu_risks(table,cell)
    pair,full=max(scores[m] for m in PAIRS),max(scores.values())
    p,f=Fraction(pair,scale),Fraction(full,scale)
    return {"B":str(p),"F":str(f),"B_decimal":float(p),"F_decimal":float(f),
            "worst_pairs":[m for m in PAIRS if scores[m]==pair],
            "worst_menus":[m for m in MENUS if scores[m]==full],
            "all_pairs_pass":p<=gamma,"all_menus_pass":f<=gamma,"miss":p<=gamma<f}


def binary_decisions(table,scale,cell,gamma):
    # For each allowed teacher and action, store the alternatives that beat it
    # strictly at gamma. A survivor has no such alternative in the offered set.
    edges = {}
    for t in IDS[cell]:
        for a in range(6):
            edges[t,a] = sum(1<<b for b in range(6) if (table[t][a]-table[t][b])*gamma.denominator > gamma.numerator*scale)
    failed = []
    for m in MENUS:
        ts=IDS[cell & ~m]
        if ts and all(any(edges[t,a]&m for t in ts) for a in IDS[m]):
            failed.append(m)
    return not any(m in PAIRS for m in failed), not failed


def main():
    t0=time.perf_counter()
    cpu=time.process_time()
    groups,provenance=load()
    sample=groups["panel-02"]
    ids=list(dict.fromkeys(d for d,_ in sample))
    assert len(ids)==12 and len(sample)==48
    documents=[[row for name,row in sample if name==x] for x in ids]
    assert all(len(rows)==4 for rows in documents)
    cell,gamma=52,Fraction(74,1000)
    encoded=[integer_table(rows) for rows in documents]
    # All denominators are four times a power of two.
    denom=max(d for _,d in encoded)
    table_sum=[[v*(denom//d) for line in a for v in line] for a,d in encoded]
    assert all(denom%d==0 for _,d in encoded)
    cases,leaveout,by_size,first={}, {}, {}, None
    comparison_digest=hashlib.sha256()
    for k in range(1,13):
        counter=Counter()
        for group in combinations(range(12),k):
            total=[sum(table_sum[j][i] for j in group) for i in range(36)]
            table=[total[i:i+6] for i in range(0,36,6)]
            item=result(table,k*denom,cell,gamma)
            assert binary_decisions(table,k*denom,cell,gamma)==(item["all_pairs_pass"],item["all_menus_pass"])
            comparison_digest.update((",".join(str(j+1) for j in group)+" "+item["B"]+" "+item["F"]+"\n").encode())
            counter["subsets"]+=1
            for f in ("all_pairs_pass","all_menus_pass","miss"):
                counter[f]+=int(item[f])
            counter["pair_already_fails"]+=int(not item["all_pairs_pass"])
            if k==1:
                i=group[0]
                ed=EdgeAudit(table)
                positives=sum(ed.maxima(c)[1]>ed.maxima(c)[0] for c in range(1,64))
                cases[ids[i]]={"ordinal":i+1,"higher_order_cells_at_any_threshold":positives,**item}
            if k==11:
                dropped=next(i for i in range(12) if i not in group)
                leaveout[ids[dropped]]=item
            if item["miss"] and first is None:
                ed=EdgeAudit(table)
                p,full,_=ed.maxima(cell)
                assert Fraction(p,k*denom)==Fraction(item["B"]) and Fraction(full,k*denom)==Fraction(item["F"])
                menu=ALL^cell
                sinks,out,cycle=ed.edges_at(cell,menu,gamma*k*denom)
                assert not sinks and len(cycle)==3
                first={"ordinals":[i+1 for i in group],"ids":[ids[i] for i in group],"comparison":item,
                       "cycle":[{"action":a,"better":out[a][0],"teacher":out[a][1],"excess":str(Fraction(out[a][2],k*denom))} for a in cycle]}
            if k==12:
                complete=item
        by_size[str(k)]=dict(counter)
    assert first and sum(c["subsets"] for c in by_size.values())==4095
    tiny_all=[row for name,rows in groups.items() if name!="gum" for _,row in rows]
    panel1=groups["panel-01"]
    path={"doc71123_mask50":detail([row for d,row in panel1 if d=="71123"],50,Fraction(15,1000)),
          "panel01_mask50":detail([row for _,row in panel1],50,Fraction(15,1000)),
          "all96_mask50":detail(tiny_all,50,Fraction(15,1000)),"all96_mask52":detail(tiny_all,52,gamma)}
    for k,rows in (("panel01",[row for _,row in panel1]),("all96",tiny_all)):
        e=EdgeAudit(integer_table(rows)[0])
        path[k+"_positive_full_cells"]=sum(e.maxima(c)[1]>e.maxima(c)[0] for c in range(1,64))
    saved={"source_ledgers":{k:v["uncompressed_sha256"] for k,v in provenance.items() if k!="gum"},"subset_endpoint_sha256":comparison_digest.hexdigest(),
           "cell":cell,"gamma":str(gamma),"panel02_documents":cases,"whole_panel02":complete,"by_size":by_size,"leave_one_out":leaveout,
           "first_smallest_witness":first,"containing_pools":path,
           "execution":{"wall_seconds":time.perf_counter()-t0,"process_cpu_seconds":time.process_time()-cpu,"new_forwards":0}}
    dest=ROOT/"pooling.json"
    if dest.exists():
        prior=json.loads(dest.read_bytes())
        assert {k:v for k,v in prior.items() if k!="execution"}=={k:v for k,v in saved.items() if k!="execution"}
    else:
        dest.write_text(json.dumps(saved,indent=2)+"\n",encoding="utf-8")
    print("Counts by size",[(k,r["subsets"],r["miss"]) for k,r in by_size.items()])
    print("First witness",first)
    print("Entire panel",complete,"all-scope cells",sum(r["higher_order_cells_at_any_threshold"] for r in cases.values()))
    print("Other pools",[(k,(v["B_decimal"],v["F_decimal"]) if isinstance(v,dict) else v) for k,v in path.items()])
    print(saved["execution"])


if __name__=="__main__":
    main()
