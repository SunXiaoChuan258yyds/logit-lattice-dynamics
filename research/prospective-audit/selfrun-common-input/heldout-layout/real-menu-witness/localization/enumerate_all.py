"""Check every signed-extremum endpoint against all 3**12 row-label assignments."""
from itertools import accumulate, product
import json
from pathlib import Path

from replay import directed, F, MODES, optimize

HERE=Path(__file__).resolve().parent


def exhaustive(values):
    # Each stored binary64 endpoint is dyadic, so a common integer scale is exact.
    scale=max(v.denominator for world in values for v in world)
    z=[[int(v*scale) for v in world] for world in values]
    assert all(F(value,scale)==x for w,world in enumerate(values) for x,value in zip(world,z[w],strict=True))
    blocks=[]
    for i in range(0,12,2):
        blocks.append([(z[a][i]+z[b][i+1],int(a!=0)+int(b!=0),int(bool(a or b)),a==b)
                       for a,b in product(range(3),repeat=2)])
    initial=sum(min(z[w][i] for w in range(3)) for i in range(12))-1
    rs,ds,whole=[initial]*13,[initial]*7,[initial]*7
    count=0
    def visit(i,total,nr,nd,intact):
        nonlocal count
        if i==6:
            count+=1
            if total>rs[nr]:rs[nr]=total
            if total>ds[nd]:ds[nd]=total
            if intact and total>whole[nd]:whole[nd]=total
            return
        for delta,rc,dc,same in blocks[i]:
            visit(i+1,total+delta,nr+rc,nd+dc,intact and same)
    visit(0,0,0,0,True)
    assert count==3**12
    for scores,mode in zip((rs,ds,whole),MODES,strict=True):
        actual=[F(v,scale*12) for v in accumulate(scores,max)]
        assert actual==[x[0] for x in optimize(values,mode)]


def main():
    data=json.loads((HERE/"rows.json").read_bytes())
    rivals=sorted({(order[0],b) for order in data["menus"].values() for b in order[1:]})
    for a,b in rivals:
        rows=directed(data["contrasts"],a,b)
        for side in range(2):exhaustive([[x[side] for x in world] for world in rows])
    print(f"{len(rivals)} distinct directed opponents; 2 endpoints; {3**12} assignments per endpoint; "
          f"{len(rivals)*2*3**12} exact signed assignment evaluations")


if __name__=="__main__":
    main()
