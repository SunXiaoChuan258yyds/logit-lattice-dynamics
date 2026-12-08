"""Reconstruct the original 336 projection-menu decisions using only the Python standard library."""
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
FAMILIES = ("lfm350", "smol360")
PANELS = ("python","rfc")
GAMMA = Fraction(1, 10000)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def directed(bounds, a, b):
    if a == b:
        return (0., 0.)
    if a < b:
        return tuple(bounds[a+"/"+b])
    lo, hi = bounds[b+"/"+a]
    return -hi, -lo


def eligibility(bounds, files):
    regret = {a:max(directed(bounds,a,b)[1] for b in files) for a in files}
    return sorted((a for a in files if Fraction(regret[a])<=GAMMA), key=lambda a:(regret[a],a))


def original_menu_rows(root=None):
    """Return rows with family, panel, menu, names, dense winner, eligible actions and point decisions."""
    root = STUDY if root is None else Path(root)
    out = []
    for family in FAMILIES:
        forecast_path = root/(family+"-forecast.json")
        pred, dense = read(forecast_path), read(root/(family+"-reveal.json"))
        assert pred["family"]==dense["family"]==family and dense["forecast_sha256"]==digest(forecast_path)
        assert dense["forecast_lock"]=="75ad85a9ea839481aab861fb4192bfe844fee85a"
        assert pred["packet_lock"]=="cba82aee55e04764e38dd43536083f4b68e319f7"
        assert pred["registration"]==dense["registration"]=="6c0b9a0fe93b2f5a3d9941bb8b776c0cfd60b471"
        for panel in PANELS:
            scope, truth = pred["scopes"][panel],dense["scopes"][panel]
            keys = sorted(pred["candidates"])
            assert len(keys)==9 and len(scope["decisions"])==84 and scope["bytes"]==truth["panel_bytes"]
            for names in combinations(keys,3):
                key = "/".join(names)
                winner = min(names,key=lambda a:(truth["kl"][a],a))
                assert key in truth["winners"] and truth["winners"][key]==winner
                assert all(a==winner or directed(truth["dense_pairs"],winner,a)[1]<0 for a in names)
                eligible={k:eligibility(v,names) for k,v in scope["bounds"].items()}
                assert eligible==scope["decisions"][key]["eligible"]
                assert all(bool(v)==(key in truth["certified_sets"][k]) for k,v in eligible.items())
                assert all(Fraction(directed(truth["dense_pairs"],a,winner)[1])<=GAMMA for v in eligible.values() for a in v)
                picks={k:min(names,key=lambda a:(v[a],a)) for k,v in scope["points"].items()}
                assert picks==scope["decisions"][key]["picks"]
                flags={}
                for k,a in picks.items():
                    lo,hi=directed(truth["dense_pairs"],a,winner)
                    assert Fraction(hi)<=GAMMA or Fraction(lo)>GAMMA
                    flags[k]=Fraction(lo)>GAMMA
                    assert flags[k] == any(x["menu"]==key and x["pick"]==a for x in truth["point"][k]["material"])
                out.append(dict(family=family,panel=panel,menu=key,names=names,winner=winner,
                                eligible=eligible,picks=picks,point_material=flags))
    assert len(out)==336
    return out


if __name__=="__main__":
    rows=original_menu_rows()
    print("family panel native8 pure_offset mixed_offset pure_avx2 mixed_avx2")
    for fam in FAMILIES:
        for panel in PANELS:
            batch=[r for r in rows if (r["family"],r["panel"])==(fam,panel)]
            modes=("native8","bitmap.offset","bitmapmix.offset","bitmap.avx2","bitmapmix.avx2")
            print(fam,panel,*(sum(bool(r["eligible"][m]) for r in batch) for m in modes))
