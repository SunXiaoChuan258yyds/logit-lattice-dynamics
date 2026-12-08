"""Offline census of external request groups, precise ties, metadata choices and release identities."""
from collections import Counter, defaultdict
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
PUB=HERE/"public"
MARGIN=Decimal("1.96")


def data(name):
    return json.loads((HERE/name).read_bytes())


def source(name, wanted=None):
    raw=gzip.decompress((PUB/(name+".gz")).read_bytes())
    if wanted:
        assert hashlib.sha256(raw).hexdigest()==wanted
    return raw


def divisors(votes):
    return dict(appearances=len(votes),point_correct=sum(row[0] for row in votes),
                overlapping_winner=sum(row[1] for row in votes),smallest_overlapping_correct=sum(row[2] for row in votes))


def replay():
    lead=data("maker-menus.json")
    incoming=data("native-log-check.json")
    manifest=incoming["manifest"]
    hashes={f["name"]:f["sha256"] for f in manifest["files"]}
    db=json.loads(source("quantdiff-full.json",hashes["quantdiff-full.json"]))
    flat=json.loads(source("quantdiff-quants.json",hashes["quantdiff-quants.json"]),parse_float=Decimal)["rows"]
    live=json.loads(source("quantdiff-live-20261208.json",incoming["live_db"]["sha256"]))
    assert all(db[k]==live[k] for k in ["models","quants","runs"])
    ids={r["run_id"]:r for r in flat if r["format"]=="GGUF"}
    runs={r["id"]:r for r in db["runs"]}
    assert len(ids)==len(db["runs"])==len(runs)==len({r["quant_id"] for r in runs.values()})
    assert len({q["sha256"] for q in db["quants"]})==len(db["quants"])
    allgroups=defaultdict(list)
    for key,row in ids.items():
        rr=runs[key]
        assert not rr["example"]
        fmt=row["quant"]
        if row["publisher"]=="mradermacher":
            fmt=fmt.removeprefix("i1-")
        allgroups[(row["model_id"],fmt)].append(row)
    group_ids,unavailable={},{}
    for group,rows in allgroups.items():
        if len({r["publisher"] for r in rows})<2:
            continue
        ok=[r for r in rows if runs[r["run_id"]]["status"]=="ok" and r["kld_mean"] is not None]
        if len({r["publisher"] for r in ok})<2:
            unavailable["/".join(group)]=[r["run_id"] for r in rows]
        else:
            group_ids["/".join(group)]=sorted(r["run_id"] for r in ok)
    by_site=sorted(sorted(r["run_id"] for r in members) for members in lead["groups"].values())
    assert sorted(group_ids.values())==by_site
    rules=defaultdict(list)
    details={}
    for name,group in sorted(group_ids.items()):
        rows=[ids[k] for k in group]
        winner=min(rows,key=lambda r:(r["kld_mean"],r["run_id"]))
        out=[]
        for r in rows:
            lo,hi=r["kld_mean"]-MARGIN*r["kld_mean_se"],r["kld_mean"]+MARGIN*r["kld_mean_se"]
            overlap=lo<=winner["kld_mean"]+MARGIN*winner["kld_mean_se"] and hi>=winner["kld_mean"]-MARGIN*winner["kld_mean_se"]
            rid=r["run_id"]
            check=incoming["records"][rid]
            orig=source(rid+".kld.log",check["raw_log_sha256"]).decode("utf8",errors="replace")
            raw=re.search(r"Mean\s+KLD:\s+([0-9.]+)\s*(?:±|\+/?-)\s*([0-9.]+)",orig)
            assert raw and Decimal(raw[1])==r["kld_mean"] and Decimal(raw[2])==r["kld_mean_se"]
            assert check["file_sha256"]==r["sha256"]
            assert runs[rid]["settings"]["kld_chunks"]==100 and runs[rid]["settings"]["kld_ctx"]==512
            out.append(dict(run=rid, publisher=r["publisher"],bytes=r["size_bytes"],mean=str(r["kld_mean"]),
                se=str(r["kld_mean_se"]),ci=[str(lo),str(hi)],overlaps_best=overlap,point_winner=rid==winner["run_id"]))
        smaller=min((o for o in out if o["overlaps_best"]),key=lambda o:(o["bytes"],o["run"]))
        largest=min(out,key=lambda o:(-o["bytes"],o["run"]))
        lightest=min(out,key=lambda o:(o["bytes"],o["run"]))
        choices={"largest":largest,"smallest":lightest,**{o["publisher"]:o for o in out}}
        for strategy,o in choices.items():
            rules[strategy].append((o["point_winner"],o["overlaps_best"],o["run"]==smaller["run"]))
        details[name]=dict(day=max(runs[o["run"]]["finished_at"][:10] for o in out),
            point_winner=winner["publisher"],ci_overlap=[o["publisher"] for o in out if o["overlaps_best"]],
            smallest_overlapping=smaller["publisher"],rule_choices={k:v["publisher"] for k,v in choices.items()},rows=out)
    days=sorted({v["day"] for v in details.values()})
    train=Counter(v["point_winner"] for v in details.values() if v["day"]==days[0])
    chosen=sorted(train,key=lambda u:(-train[u],u))[0]
    later=[v for v in details.values() if v["day"]>days[0]]
    valid=[v for v in later if any(r["publisher"]==chosen for r in v["rows"])]
    return dict(export_version=manifest["version"],live_db_generated=live["generated_at"],same_model_quant_run_arrays=True,
        models=len(db["models"]),gguf=len(db["quants"]),gguf_unique_files=len({q["sha256"] for q in db["quants"]}),
        other_mlx=len(db["mlx"]),format_entries=len(flat),gguf_runs=len(runs),gguf_with_kld=sum(r["kld_mean"] is not None for r in ids.values()),
        gguf_missing_kld=sum(r["kld_mean"] is None for r in ids.values()),derived_groups_match_all_displayed=True,
        comparison_files=sum(len(v) for v in group_ids.values()),other_multi_publisher_groups_missing_kld=unavailable,
        checksummed_native_logs=len(incoming["records"]),groups=details,strategies={k:divisors(v) for k,v in rules.items()},
        historical_split=dict(earliest_day=days[0],trained_counts=dict(train),selected_publisher=chosen,
            later_days=days[1:],number_later=len(later),eligible_later=len(valid),
            point_correct_later=sum(v["point_winner"]==chosen for v in valid),
            overlapping_later=sum(chosen in v["ci_overlap"] for v in valid),retrospective=True))


if __name__=="__main__":
    obj=replay()
    canonical=(json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False)+"\n").encode()
    path=HERE/"census.json"
    if path.exists():
        assert canonical==path.read_bytes()
    else:
        path.write_bytes(canonical)
    print(json.dumps({k:v for k,v in obj.items() if k!="groups"},indent=2))

