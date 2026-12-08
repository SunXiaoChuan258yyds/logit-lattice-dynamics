"""Recalculate the secondary comparison from all physical hashes and the paired truth."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import struct

HERE=Path(__file__).resolve().parent
TRIAL=HERE.parent


def read(p):
    return json.loads(p.read_bytes())


def run():
    comparison=read(HERE/"scores.json")
    draws=read(HERE/"draws.json")
    measured=read(TRIAL/"results.json")
    assert comparison["family"]==3*16*6
    counts={k:0 for k in ("changed","correct","point_correct","strict","tolerance","covered","material_wrong")}
    loss=F(0)
    payload=0
    for obs, native in zip(comparison["blocks"],measured["blocks"]):
        b=obs["block"]
        assert b==native["chunk"]
        rec=draws["blocks"][str(b)]
        cap=(TRIAL/"messages"/f"{b}.qcert").stat().st_size
        acceptable=[]
        for q,item in rec["tiers"].items():
            data=(HERE/"messages"/item["name"]).read_bytes()
            assert len(data)==item["bytes"] and sha256(data).hexdigest()==item["sha256"]
            magic,rule,rate,frames=struct.unpack_from("<8sBII",data)
            assert (magic,rule,rate,frames)==(b"QCATMC01",2,int(q),1) and sha256(data[:-32]).digest()==data[-32:]
            if len(data)<=cap:acceptable.append(int(q))
        assert max(acceptable,default=0)==obs["rate"]==rec["selected"] and cap==rec["actual_cap"]
        if obs["rate"]:payload+=rec["tiers"][str(obs["rate"])]["bytes"]
        for pred,target in zip(obs["menus"],native["menus"]):
            score={a:F(v) for a,v in target["truth"].items()}
            best=min(score.values())
            if obs["rate"]:
                con={(v["a"],v["b"]):(F(v["point"]),F(v["lo"]),F(v["hi"])) for v in pred["contrasts"]}
                ranks={a:0 if a==pred["menu"][0] else -con[pred["menu"][0],a][0] for a in pred["menu"]}
                choice=min(ranks,key=lambda a:(ranks[a],a))
                def ub(a):
                    return 0 if a==choice else con[choice,a][2] if (choice,a) in con else -con[a,choice][1]
                worst=max(ub(a) for a in pred["menu"] if a!=choice)
                pub=target["policies"]["public"]
                assert choice==pred["point"] and pub==pred["public"]
                assert (worst<0)==pred["strict"] and (worst<F(1,10000))==pred["tolerance"]
                assert pred["action"]==(choice if worst<F(1,10000) and ub(pub)<-F(1,10000) else pub)
                counts["covered"]+=sum(lo<=score[a]-score[d]<=hi for (a,d),(_,lo,hi) in con.items())
            counts["changed"]+=pred["action"]!=target["policies"]["public"]
            counts["correct"]+=score[pred["action"]]==best
            counts["point_correct"]+=score[pred["point"]]==best
            counts["strict"]+=pred["strict"];counts["tolerance"]+=pred["tolerance"]
            counts["material_wrong"]+=score[pred["action"]]-best>F(1,10000)
            loss+=score[pred["action"]]-best
    counts["mean_excess"]=str(loss/64)
    assert counts==comparison["aggregate"] and payload==comparison["charge"]["teacher_bytes"]
    return counts


if __name__=="__main__":
    print(run())
