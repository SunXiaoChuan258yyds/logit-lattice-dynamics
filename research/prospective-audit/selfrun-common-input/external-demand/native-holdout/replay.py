"""Offline arithmetic and report from fixed group, directory and row receipts."""
import json
from pathlib import Path
import sys


HERE=Path(__file__).resolve().parent
def load(name):
    return json.loads((HERE/name).read_bytes())


def number(receipt):
    gs=receipt["groups"]; assert len(gs)==4 and receipt["directory"]==76
    return {k:76+sum(g["bytes"][k] for g in gs) for k in ("effective","full","raw")}


def run():
    pilot,hold=[load(n+".json") for n in ("pilot","holdout")]
    forecasts=load("forecast.json");heads=load("headers.json")
    assert pilot["oracle"]==hold["oracle"]
    output=[]
    for i,(pred,a,b,h) in enumerate(zip(forecasts,pilot["panels"],hold["panels"],heads,strict=True)):
        assert pred["repo"]==a["repo"]==b["repo"]==h["obj"]["repo"]
        assert pred["predicted"]==a["stats"]
        seen=set()
        for receipt,gids in ((a,h["sample"][:4]),(b,h["sample"][4:])):
            assert [g["chunk"] for g in receipt["groups"]]==[g["chunk"] for g in gids]
            assert len(set(g["chunk"] for g in receipt["groups"])-seen)==4
            seen.update(g["chunk"] for g in receipt["groups"])
            s=receipt["stats"]; n=number(receipt)
            assert all(s[k]==n[k] for k in n)
            active=0
            for group,pair in zip(receipt["groups"],gids):
                assert [r["position"] for r in group["rows"]]==pair["positions"]
                assert group["bytes"]["raw"]==64+2*h["width"]
                for r in group["rows"]:
                    active+=r["active"]
                    assert 0<=r["target"]<h["vocabulary"] and r["source"]["bytes"]==h["width"]
                    assert len(r["score_sha256"])==2 and len(set(r["score_sha256"]))==2
            assert s["active_fraction"]==active/(8*h["vocabulary"])
            F,E,A=(s[k] for k in ("full","effective","raw"))
            for R in (1,4,16):
                assert s["net"][str(R)]==R*(F-E)-A-E
                assert s["symmetric_net"][str(R)]==(R+1)*(F-E)
            assert s["positive_from"]==((A+E)//(F-E)+1 if F>E else None)
        errors={k:abs(a["stats"][k]-b["stats"][k])/b["stats"][k] for k in ("effective","full","active_fraction")}
        ranges={}
        for k,(lo,hi) in pred["pilot_group_range"].items():
            vals=[g["active_fraction"] if k=="active_fraction" else g["bytes"][k] for g in b["groups"]]
            ranges[k]=sum(lo<=x<=hi for x in vals)
        signed={}
        for R in ("1","4","16"):
            pn=pred["predicted"]["net"][R]; on=b["stats"]["net"][R]
            sign=lambda n: (n>0)-(n<0)
            signed[R]=dict(predicted=pn,actual=on,sign_correct=sign(pn)==sign(on),relative_error=abs(pn-on)/abs(on) if on else None)
        compressed_input=[]
        for s in (a["stats"],b["stats"]):
            F,E=s["full"],s["effective"]
            compressed_input.append(dict(net={str(R):R*(F-E)-F-E for R in (1,4,16)},
                                    positive_from=(F+E)//(F-E)+1 if F>E else None))
        output.append(dict(repo=a["repo"],primary=i<4,reported_errors=errors,within_tolerance={k:x<=.1 for k,x in errors.items()},
                    covered_groups=ranges,net=signed,compressed_input=compressed_input,predicted=a["stats"],observed=b["stats"]))
    return output


if __name__=="__main__":
    rows=run()
    if "--json" in sys.argv:
        print(json.dumps(rows,indent=2,sort_keys=True))
    else:
        print("archive  active(pred/actual)  full(pred/actual)  effective(pred/actual)  R4-net(pred/actual) break-even(pred/actual)")
        for r in rows:
            a,b=r["predicted"],r["observed"]
            print(r["repo"],f'{a["active_fraction"]:.6f}/{b["active_fraction"]:.6f}',
                  *[f'{a[k]}/{b[k]}' for k in ("full","effective")],
                  f'{a["net"]["4"]}/{b["net"]["4"]}',f'{a["positive_from"]}/{b["positive_from"]}')
