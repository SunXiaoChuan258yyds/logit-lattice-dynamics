"""Score the first sealed categorical control after observing the main experiment."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
TRIAL=HERE.parent
sys.path.insert(0,str(TRIAL))
from predict import indexes,candidates,meter,as_fraction,kernel,MENUS,NAMES,V,GAMMA
from plan import read,freeze
from categorical_wire import unpack
from categorical_reader import observed,coefficients,intervals


def main():
    plan,public,signed=indexes()
    control=read(HERE/"draws.json")
    assert control["design"]=="5b3545c"
    blocks=[]
    charge=meter()
    started=time.perf_counter();cpu=time.process_time()
    with kernel() as (_,norm,env):
        for c in plan["blocks"]:
            rec=control["blocks"][str(c)]
            rate=rec["selected"];positions=plan["frames"][str(c)]["positions"]
            menus=[]
            if not rate:
                blocks.append(dict(block=c,rate=0,menus=[dict(menu=list(menu),public=public[i],action=public[i],point=public[i],
                                                          strict=False,tolerance=False,contrasts=[]) for i,menu in enumerate(MENUS)]))
                continue
            path=HERE/"messages"/rec["tiers"][str(rate)]["name"]
            blob=path.read_bytes()
            assert sha256(blob).hexdigest()==rec["tiers"][str(rate)]["sha256"] and len(blob)<=rec["actual_cap"]
            _,end,source,rows,q,_=unpack(blob,V,32)
            assert q==rate and set(rows)=={(c,j) for j in positions}
            charge["teacher_bytes"]+=len(blob);charge["teacher_opens"]+=1
            arrays=candidates(NAMES,c,signed,charge)
            for idx,menu in enumerate(MENUS):
                estimates={}
                prefix={menu[0]:F(0)}
                for a,b in combinations(menu,2):
                    pieces=[]
                    for i,j in enumerate(positions):
                        row=rows[c,j]
                        coef=coefficients(arrays[a][i],arrays[b][i],V,end,F(row[1],1<<47),norm)
                        pieces.append(observed(row,coef))
                    ci=intervals(pieces,families=(288,))
                    cert=ci["intervals"]["288"]["empirical_bernstein"]
                    point=as_fraction(ci["point"])
                    estimates[a,b]=(point,as_fraction(cert["lower"]),as_fraction(cert["upper"]))
                    if a==menu[0]:prefix[b]=-point
                assert all(prefix[a]-prefix[b]==p for (a,b),(p,lo,hi) in estimates.items())
                choice=min(menu,key=lambda a:(prefix[a],a))
                def upper(a):
                    if a==choice:return F(0)
                    return estimates[choice,a][2] if (choice,a) in estimates else -estimates[a,choice][1]
                worst=max(upper(a) for a in menu if a!=choice)
                base=public[idx]
                action=choice if worst<GAMMA and upper(base)<-GAMMA else base
                menus.append(dict(menu=list(menu),public=base,action=action,point=choice,
                                  strict=worst<0,tolerance=worst<GAMMA,
                                  contrasts=[dict(a=a,b=b,point=str(p),lo=str(lo),hi=str(hi))
                                             for (a,b),(p,lo,hi) in estimates.items()]))
            blocks.append(dict(block=c,rate=rate,menus=menus))
            print("read categorical block",c,flush=True)
    main_result=read(TRIAL/"results.json")["blocks"]
    total=dict(changed=0,correct=0,point_correct=0,strict=0,tolerance=0,covered=0,material_wrong=0)
    loss=F(0)
    for rec,truth in zip(blocks,main_result):
        assert rec["block"]==truth["chunk"]
        for decision,test in zip(rec["menus"],truth["menus"]):
            vals={a:F(v) for a,v in test["truth"].items()}
            total["changed"]+=decision["action"]!=decision["public"]
            total["correct"]+=vals[decision["action"]]==min(vals.values())
            total["point_correct"]+=vals[decision["point"]]==min(vals.values())
            total["strict"]+=decision["strict"];total["tolerance"]+=decision["tolerance"]
            loss+=vals[decision["action"]]-min(vals.values())
            total["material_wrong"]+=(vals[decision["action"]]-min(vals.values())>GAMMA)
            for z in decision.get("contrasts",[]):
                gap=vals[z["a"]]-vals[z["b"]]
                total["covered"]+=F(z["lo"])<=gap<=F(z["hi"])
    total["mean_excess"]=str(loss/64)
    freeze(HERE/"scores.json",dict(draw_commit="7107452",protocol_commit="5b3545c",family=288,
                                blocks=blocks,aggregate=total,charge=charge,wall_s=time.perf_counter()-started,
                                cpu_s=time.process_time()-cpu))
    print(total,flush=True)


if __name__=="__main__":
    main()
