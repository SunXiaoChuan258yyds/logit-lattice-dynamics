"""Reconstruct matched-price coverage from interval endpoints and the original dense row data."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]
sys.path.insert(0,str(STUDY))
import recompute as base
spec=spec_from_file_location("calibration_primitives",HERE.parent/"calibration/replay.py")
cal=module_from_spec(spec)
spec.loader.exec_module(cal)


def eligible(names,bounds):
    def upper(i,j):
        if i<j:
            return bounds[i+"/"+j][1]
        return -bounds[j+"/"+i][0]
    return sorted(i for i in names if all(upper(i,j)<=base.GAMMA for j in names if i!=j))


def summarize(family, which, source):
    archive=json.loads((source/(which+"-"+family+".json")).read_bytes())
    if which=="census":
        pred=base.locked("census/records/"+family+"-forecast.json",base.CENSUS)
        raw=base.read_stats(base.STATS)[0][family]
        menus={g:r["names"] for g,r in pred["menus"].items()}
    else:
        pred=json.loads((STUDY/"natural/records"/which/(family+"-forecast.json")).read_bytes())
        rows=json.loads((STUDY/"natural/records/position-risks.json").read_bytes())["units"][which+"/"+family]
        menus={"all":sorted(pred["names"])}
    report={}
    for scope,tiers in archive["bounds"].items():
        if which=="census":
            losses={i:math.fsum(x[0] for x in arr)/len(arr) for i,arr in raw.items()}
        else:
            selected=rows if scope=="all" else rows[(int(scope[3:])-1)*2:int(scope[3:])*2]
            losses={s:math.fsum(x[i] for x in selected)/len(selected) for i,s in enumerate(("early","late","middle"))}
        for bit,modes in tiers.items():
            count=Counter()
            for label,names in menus.items():
                native_bounds=(pred["tiers"][bit]["paired"] if which=="census"
                               else pred["scopes"][scope]["tiers"][bit]["paired"])
                native=eligible(names,native_bounds)
                selections={m:eligible(names,b) for m,b in modes.items()}
                best=min(losses[i] for i in names)
                for m,actions in {"native":native,**selections}.items():
                    count[m]+=bool(actions)
                    for i in actions:
                        base.require(losses[i]-best<=base.GAMMA-1e-8,"Threshold or truth violation")
                count["both"]+=bool(native and selections["avx2"])
                count["native_only"]+=bool(native and not selections["avx2"])
                count["sparse_only"]+=bool(selections["avx2"] and not native)
                count["neither"]+=not(native or selections["avx2"])
            report[(scope,bit)]=dict(count)
    return report


def calibrated(family,bit,mode,source):
    archive=json.loads((source/("census-"+family+".json")).read_bytes())
    pred=base.locked("census/records/"+family+"-forecast.json",base.CENSUS)
    raw=base.read_stats(base.STATS)[0][family]
    names=sorted(raw)
    stats=base.losses(raw,base.ROWS)
    dense=[(cal.scaled(stats[k][2]),cal.scaled(stats[k][3])) for k in names]
    point=[stats[k][0] for k in names]
    groups=[[i for i,k in enumerate(names) if pred["candidates"][k]["stratum"]==s] for s in base.STRATA]
    menus=list(product(*groups))
    matrix=cal.packet_matrix(names,archive["bounds"]["all"][bit][mode],groups)
    closed=cal.floyd(matrix)
    order=[i for rank in zip(*groups,strict=True) for i in rank]
    counts=[]
    for t in (0,1,2,3,6):
        probed={i:dense[i] for i in order[:t]}
        graph=cal.independent_closure(matrix,closed,probed)
        result=cal.evaluate(graph,menus,None,dense,point)
        base.require(result["actions_adequate"]==result["admissible_actions"],"Bad calibrated action")
        counts.append(result["certified_menus"])
    return counts


def main():
    source=HERE/"upper-bounds"
    for f in base.FAMILIES:
        out=summarize(f,"census",source)
        print(f,"census",out)
        for bit in ("4","8"):
            print(f,bit,"sparse calibration 0,1,2,3,6:",calibrated(f,bit,"avx2",source))
        for panel in ("panel1","panel2"):
            out=summarize(f,panel,source)
            for bit in ("4","8"):
                print(panel,f,bit,"whole",out[("all",bit)],"documents",
                      dict(sum((Counter(v) for (scope,b),v in out.items() if scope!="all" and b==bit),Counter())))


if __name__=="__main__":
    main()
