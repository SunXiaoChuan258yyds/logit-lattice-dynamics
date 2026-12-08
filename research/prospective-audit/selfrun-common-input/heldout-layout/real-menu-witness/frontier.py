"""Bracket the full physical pure-record minimax threshold using finite witnesses and record-only bounds."""
import argparse
from fractions import Fraction as F
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"census/mixed-record/lotteries"))
from game import certified_game


def directed(bounds,a,b):
    if a==b:return F(0)
    key="/".join(sorted((a,b)))
    return F(bounds[key][1] if a<b else -bounds[key][0])


def report():
    verified=json.loads((HERE/"verified.json").read_bytes())
    forecast=json.loads((HERE.parent/"lfm350-forecast.json").read_bytes())["scopes"]["rfc"]
    worlds=verified["intersected_loss_enclosures"]
    out={}
    for menu,item in verified["menus"].items():
        names=item["names"]
        row=[[max(F(0),F(arm[n][0])-min(F(arm[a][1]) for a in names)) for arm in worlds.values()] for n in names]
        low,_,worst=certified_game(row)
        deterministic=min(max(v) for v in row)
        modes={}
        for codec in ("bitmap.avx2","bitmap.offset"):
            u=[[directed(forecast["bounds"][codec],a,b) for b in names] for a in names]
            upper,mix,_=certified_game(u)
            det_upper=min(max(i) for i in u)
            assert low<=upper and deterministic<=det_upper
            modes[codec]=dict(deterministic=[math.nextafter(float(deterministic),-math.inf),math.nextafter(float(det_upper),math.inf)],
                              lottery=[math.nextafter(float(low),-math.inf),math.nextafter(float(upper),math.inf)],
                              upper_distribution=list(map(str,mix)))
        out[menu]=dict(names=names,worlds=list(worlds),lower_adversarial_prior=list(map(str,worst)),pure=modes,
                       authentic_mixed_upper=item["mixed_source_upper"],authentic_mixed_signed=item["mixed_source_signed_upper"])
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path);args=p.parse_args()
    result=report()
    if args.out:
        data=(json.dumps(result,sort_keys=True,indent=2)+"\n").encode()
        if args.out.exists():assert args.out.read_bytes()==data
        else:
            with args.out.open("xb") as f:f.write(data)
    for key,val in result.items():print(key,val["pure"]["bitmap.avx2"])
