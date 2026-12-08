"""Independent deterministic comparison of all menus and their short cycle witnesses."""
import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from game import HERE, INPUT, members

ALL=127
MENUS=[m for m in range(1,128) if m.bit_count()>=2]


def has_cycle(edges,vertices):
    reach={i:edges[i]&vertices for i in members(vertices)}
    for k in members(vertices):
        for i in members(vertices):
            if reach[i]&(1<<k):
                reach[i]|=reach[k]
    return any(reach[i]&(1<<i) for i in members(vertices))


def graph_fails(table,cell,num,den):
    some=cell
    while some:
        vertices=ALL ^ some
        edges=[0]*7
        for t in members(some):
            for a in members(vertices):
                for b in members(vertices):
                    if (table[t][a]-table[t][b])*den>num:
                        edges[a]|=1<<b
        if has_cycle(edges,vertices):
            return True
        some=(some-1)&cell
    return False


def audit(table,unit,check_graph=True):
    # Direct numerical maxima are independent of the cycle theorem.
    cells=[]
    costs={}
    for m in MENUS:
        ts=members(ALL ^ m)
        choices=members(m)
        best={t:min(table[t][b] for b in choices) for t in ts}
        for C in range(1,128):
            eligible=[t for t in ts if (C>>t)&1]
            if eligible:
                costs[C,m]=min(max(table[t][a]-best[t] for t in eligible) for a in choices)
    for c in range(1,128):
        vals=[(v,m) for (t,m),v in costs.items() if t==c]
        def worst(k):
            return max((v for v,m in vals if m.bit_count()<=k),default=0)
        two,three,full=worst(2),worst(3),worst(7)
        assert three==full and two<=full
        if check_graph:
            assert graph_fails(table,c,unit,10000)==(full*10000>unit)
        cells.append((c,two,full))
    changed=[(c,t,f) for c,t,f in cells if t<f]
    delta,c,t,f=max((f-t,c,t,f) for c,t,f in cells)
    return dict(total_cells=len(cells),ternary_equal_full=len(cells),
                any_threshold_changes=len(changed),
                changes_at_registered_gamma=sum(t*10000<=unit<f*10000 for c,t,f in cells),
                max_increment_exact=str(Fraction(delta,unit)),max_increment_nat=float(Fraction(delta,unit)),
                maximal_cell=c,its_binary_limit=str(Fraction(t,unit)),its_full_limit=str(Fraction(f,unit)),
                changed_cells=[[c,str(Fraction(t,unit)),str(Fraction(f,unit))] for c,t,f in changed])


def native_examples():
    data=json.loads((HERE/"native-cycles.json").read_bytes())
    out=[]
    for case in data["cases"]:
        s=[[Fraction(float.fromhex(x)) for x in row] for row in case["KLD_binary64_hex"]]
        h=case["h"]
        full=(1<<h)-1
        missing=[]
        for mask in range(1,full+1):
            actions=[j for j in range(h) if mask>>j&1]
            feasible=any(all(row[a]-min(row[b] for b in actions)<=Fraction(1,10000) for row in s) for a in actions)
            if not feasible:missing.append(mask)
        assert missing==case["failed_masks"]==[full] and case["full_only"]
        out.append([h,case["vocabulary"],missing])
    return out


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--all-blocks",action="store_true")
    args=cli.parse_args()
    input_data=json.loads(INPUT.read_bytes())
    obj={"block_147":audit(input_data["score_integer_numerators"],input_data["score_units_per_nat"]),
         "native_examples":native_examples()}
    target=HERE/"pair-147.json"
    if args.all_blocks:
        from transfer import ledgers
        _,unit,tables,_,order=ledgers()
        obj["held_out"]={str(b):audit(tables[b],unit) for b in order}
        target=HERE/"pair-heldout.json"
    blob=(json.dumps(obj,indent=2,allow_nan=False)+"\n").encode()
    if target.exists():assert target.read_bytes()==blob
    else:target.write_bytes(blob)
    print(target.name,obj["block_147"]["any_threshold_changes"],obj["block_147"]["max_increment_exact"])


if __name__=="__main__":
    main()
