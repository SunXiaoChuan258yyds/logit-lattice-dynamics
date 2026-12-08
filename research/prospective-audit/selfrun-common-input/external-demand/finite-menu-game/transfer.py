"""Recompute the predeclared passage-transfer tests from the binary64 ledgers, exactly."""
from fractions import Fraction as F
from hashlib import sha256
from math import comb, lcm
from pathlib import Path
from statistics import median
import gzip
import json
import struct
from game import HERE, INPUT, members, partitions

FAMILY=HERE.parent/"reachable-heads-dec"
THRESH=F(1,10000)


def read(path):
    return json.loads(path.read_bytes())


def rational(f):
    return {"exact":str(f),"nat":float(f)}


def hypergeom(k):
    n,N=16,370
    den=comb(N,n)
    accept=[]
    for s in range(k,N-n+k+1):
        weights={j:comb(s,j)*comb(N-s,n-j) for j in range(max(0,n+s-N),min(n,s)+1)}
        if all(40*sum(w for j,w in weights.items() if sign*(j-k)>=0)>=den for sign in (-1,1)):
            accept.append(s)
    return [accept[0],accept[-1]]


def ledgers():
    historical=read(INPUT)
    names=historical["names"]
    old=[[F(x,historical["score_units_per_nat"]) for x in row] for row in historical["score_integer_numerators"]]
    cross=read(HERE/"cross.json")
    draw_path=HERE.parent/"block-holdout/draw.json"
    assert sha256(draw_path.read_bytes()).hexdigest()==cross["draw_sha256"]
    draw=read(draw_path)
    assert cross["blocks"]==draw["blocks"] and len(cross["block_receipts"])==16
    tables={147:old}
    for block,signature in zip(cross["blocks"],cross["block_receipts"]):
        folder=HERE/"cross-ledger"
        meta=folder/(str(block)+".json")
        bind=read(meta)
        assert bind["names"]==names and sha256(meta.read_bytes()).hexdigest()==signature
        assert bind["block"]==block and bind["positions"]==draw["frames"][str(block)]["positions"]
        assert bind["prediction_commit"]==cross["prediction_commit"]
        blob=(folder/(str(block)+".f64.gz")).read_bytes()
        assert sha256(blob).hexdigest()==bind["compressed_sha256"]
        raw=gzip.decompress(blob)
        assert len(raw)==32*7*7*8 and sha256(raw).hexdigest()==bind["raw_sha256"]
        terms=list(struct.iter_unpack("<49d",raw))
        tables[block]=[[sum(F(term[t*7+a]) for term in terms)/32 for a in range(7)] for t in range(7)]
    assert len(tables)==17 and 147 not in cross["blocks"]
    unit=lcm(*(x.denominator for table in tables.values() for row in table for x in row))
    integer_tables={b:[[x.numerator*(unit//x.denominator) for x in row] for row in arr] for b,arr in tables.items()}
    cells=tuple(sum(1<<names.index(n) for n in group) for group in historical["all_nonself"]["by_messages"]["4"]["optimal_cells"])
    assert {tuple(sorted(members(c))) for c in cells}=={(0,1,2),(4,),(3,5),(6,)}
    return names,unit,integer_tables,cells,cross["blocks"]


def block_analysis(table):
    menu=tuple(m for m in range(1,127) if m.bit_count()>=2)
    gaps={(t,m,a):table[t][a]-min(table[t][b] for b in members(m))
          for m in menu for t in members(127^m) for a in members(m)}
    costs,actions={},{}
    for cell in range(1,128):
        peak=0
        for m in menu:
            ts=members(cell & ~m)
            if not ts:
                continue
            value,action=min((max(gaps[t,m,a] for t in ts),a) for a in members(m))
            actions[cell,m]=action
            peak=max(peak,value)
        costs[cell]=peak
    return costs,actions,gaps


def transfer(cells,actions,gaps):
    regrets=[]
    for cell in cells:
        for (c,m),a in actions.items():
            if cell==c:
                regrets.extend((gaps[t,m,a],t,m,a) for t in members(cell & ~m))
    assert len(regrets)==399
    # Deterministic first input among ties for the largest loss.
    return min(regrets,key=lambda x:(-x[0],x[1:]))


def optimum(cost,unit,teacher_mask):
    for k in range(1,teacher_mask.bit_count()+1):
        best,part=min((max(cost[c] for c in p),p) for p in partitions(teacher_mask,k))
        if best*10000<=unit:
            return {"messages":k,"cells":list(part),"worst":rational(F(best,unit))}
    raise AssertionError("Singleton teachers always attain zero")


def main():
    names,unit,tables,cells,order=ledgers()
    weight=read(FAMILY/"weights.json")["models"]
    heads={}
    for i,n in enumerate(names):
        obj=weight[n]
        ts=obj["selected_tensors"]
        fingerprint=ts[obj["output_tensor"]]["sha256"],ts["output_norm.weight"]["sha256"]
        heads[fingerprint]=heads.get(fingerprint,0)|(1<<i)
    assert len(heads)==3
    prepared={block:block_analysis(table) for block,table in tables.items()}
    old_cost,old_action,old_gaps=prepared[147]
    # The public identity plus its old ranking gives the same action on every future input.
    for c in cells:
        for (t,m,a),value in old_gaps.items():
            if c & (1<<t) and value==0:
                assert old_action[c,m]==a
    blocks=[]
    for block in order:
        cost,act,gaps=prepared[block]
        loss,t,m,a=transfer(cells,old_action,gaps)
        zero,*_=transfer((127,),old_action,gaps)
        adaptive=max(cost[cell] for cell in cells)
        assert adaptive<=loss
        blocks.append(dict(block=block,old_decoder_excess=rational(F(loss,unit)),
                           old_decoder_pass=loss*10000<=unit,
                           worst_case=dict(teacher=names[t],menu=[names[i] for i in members(m)],choice=names[a]),
                           same_encoder_oracle=rational(F(adaptive,unit)),oracle_pass=adaptive*10000<=unit,
                           free_named_teacher_with_old_ranking=rational(F(loss,unit)),
                           free_old_decoder=rational(F(zero,unit)),public_identity_and_complete_score_table=0,
                           local_optimum=optimum(cost,unit,127),
                           local_head_known_messages=max(optimum(cost,unit,g)["messages"] for g in heads.values())))
    uniform={}
    for label,bs in (("sixteen",order),("seventeen",[147]+order)):
        common={c:max(prepared[b][0][c] for b in bs) for c in range(1,128)}
        group=[dict(head_teachers=[names[i] for i in members(g)],**optimum(common,unit,g)) for g in heads.values()]
        uniform[label]=dict(overall=optimum(common,unit,127),head_groups=group,
                            head_known_messages=max(x["messages"] for x in group))
    passed=sum(b["old_decoder_pass"] for b in blocks)
    cost_median=median([F(b["old_decoder_excess"]["exact"]) for b in blocks])
    out=dict(registration="d249b2e",names=names,native_mean="exact arithmetic mean of returned binary64 row scores",
             blocks=blocks,passed=passed,finite_population_95=hypergeom(passed),
             median_max_excess=rational(cost_median),first_failure=next((b for b in blocks if not b["old_decoder_pass"]),None),
             oracle_passed=sum(b["oracle_pass"] for b in blocks),common_encoder=uniform)
    blob=(json.dumps(out,indent=2,allow_nan=False)+"\n").encode()
    outpath=HERE/"transfer.json"
    if outpath.exists():
        assert outpath.read_bytes()==blob
    else:
        outpath.write_bytes(blob)
    print("passed:",passed,"fixed-encoder oracle:",out["oracle_passed"],"common messages:",uniform["seventeen"]["overall"]["messages"])


if __name__=="__main__":
    main()
