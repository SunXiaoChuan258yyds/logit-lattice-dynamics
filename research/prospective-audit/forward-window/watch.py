"""One-shot public release inventory, timestamp activation, and outcome-blind event screening."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time

import requests

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "chronological-release"
HF = "https://huggingface.co/api/models"
GITHUB = "https://api.github.com/repos/SunXiaoChuan258yyds/logit-lattice-dynamics"
STUDY = "research/prospective-audit/forward-window"
REGISTER = ("PROTOCOL.md", "watch.py", "test_watch.py", "baseline.json", "budgets.py", "budgets.json", "identity.py", "known-identities.json")
BASES = {"qwen": "Qwen3.5-0.8B", "gpt2": "gpt2"}
UTC = timezone.utc


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write_once(path, obj):
    path = Path(path)
    with path.open("xb") as f:
        f.write((json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode())


def stamp(t):
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def asdate(text):
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("Timezone required")
    return t.astimezone(UTC)


def get(url, proxy, params=None):
    for i in range(6):
        try:
            with requests.Session() as s:
                s.trust_env = False
                if proxy:
                    s.proxies = {"https": proxy}
                r = s.get(url, params=params, timeout=(15, 50), headers={"Accept": "application/json"})
                if r.status_code in (401,403,404) and "rate limit" not in r.text[:250].lower():
                    raise ValueError(f"Public access unavailable at {url}: {r.status_code}")
                r.raise_for_status()
                return r
        except requests.RequestException as exc:
            if i == 5:
                raise RuntimeError(f"Incomplete public response at {url}") from exc
            time.sleep(2 ** i)


def slug_ok(fam, repo):
    suffix = r"(?:[-_.](?:gguf|i1|imatrix|dynamic|static|q4_k_m|kepler))*"
    return bool(re.fullmatch(r"(?:qwen[-_]|openai-community[-_])?" + re.escape(BASES[fam]) + suffix,
                             repo.split("/")[-1], re.I))


def path_ok(path):
    name = path.split("/")[-1].lower()
    return (name.endswith(".gguf") and not name.startswith("mmproj")
            and re.search(r"(?<![a-z0-9])q4_k_m(?![a-z0-9])", name) is not None
            and re.search(r"-\d{5}-of-\d{5}\.gguf$", name) is None)


def pages(url, proxy, params=None):
    seen=set()
    while url:
        if url in seen or not url.startswith(HF):
            raise ValueError("Invalid pagination")
        seen.add(url)
        r=get(url,proxy,params)
        yield r.json()
        url=r.links.get("next",{}).get("url");params=None


def snapshot(proxy):
    result={"families":{},"started_utc":stamp(datetime.now(UTC))}
    for family, pattern in BASES.items():
        params=[("search",pattern),("filter","gguf"),("sort","createdAt"),("direction","-1"),("limit",1000),
                ("expand","createdAt"),("expand","sha")]
        allrows=[r for page in pages(HF,proxy,params) for r in page]
        ids=[r["id"] for r in allrows]
        if len(set(ids))!=len(ids):
            raise ValueError("Search pagination shifted; repeat full snapshot")
        selected=[r for r in allrows if slug_ok(family,r["id"])]
        def details(row):
            rev=row["sha"];repo=row["id"]
            cache=Path(tempfile.gettempdir())/"forward-window-immutable-hf"
            cache.mkdir(exist_ok=True)
            fcache=cache/(sha((repo+"@"+rev).encode())+".json")
            if fcache.exists():
                d=read(fcache)
            else:
                d=get(f"{HF}/{repo}/revision/{rev}",proxy,{"blobs":"true"}).json()
                if d.get("sha")!=rev:raise ValueError("Wrong revision")
                fcache.write_bytes(canonical(d))
            assert d["sha"]==rev
            files=[]
            for f in d.get("siblings",[]):
                if path_ok(f["rfilename"]):
                    oid=f.get("lfs",{}).get("sha256");size=f.get("size")
                    files.append(dict(path=f["rfilename"],sha256=oid,bytes=size,blob_id=f.get("blobId")))
            return repo,dict(head=rev,created_utc=row["createdAt"],files=sorted(files,key=lambda x:x["path"]))
        with ThreadPoolExecutor(6) as executor:
            repos=dict(executor.map(details,selected))
        result["families"][family]=dict(search_hits=len(ids),search_ids_sha256=sha(canonical(sorted(ids))),repos=repos)
    result["finished_utc"]=stamp(datetime.now(UTC))
    return result


def baseline(proxy):
    obj=snapshot(proxy)
    pred=read(OLD/"predictions.json")
    archive=read(OLD/"sources.json")
    previous={}
    for fam,files in archive["candidates"].items():
        for alias,file in files.items():
            previous[file["sha256"]]=dict(family=fam,source=file["repo"],path=file["path"],revision=file["first_commit"])
    market=read(HERE.parents[2]/"experiments/market_sources.json")
    for repo,rev,path,size,oid in market["models"].values():
        previous[oid]=dict(family="qwen",source=repo,path=path,revision=rev)
    obj.update(version=1,kind="prepublication inventory, no future observations",
        earlier_known_file_objects=previous,
        earlier_full_tensor_signatures={k:x["named_tensors_sha256"] for k,x in pred["capture"].items()},
        teacher_rows_sha256=sha((OLD/"rows.json").read_bytes()),
        teacher_archive_sources_sha256=sha((OLD/"sources.json").read_bytes()),
        teacher_packets={k:v for k,v in pred["independent_writer_receipt"]["packet_hashes"].items() if "/all/" in k})
    return obj


def gitblob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()


def public_registration(revision,proxy):
    if not re.fullmatch("[0-9a-f]{40}",revision):raise ValueError("Full registration commit required")
    resp=get(f"{GITHUB}/contents/{STUDY}",proxy,{"ref":revision,"nonce":str(time.time_ns())})
    remote={x["name"]:x["sha"] for x in resp.json() if x["type"]=="file"}
    local={n:gitblob((HERE/n).read_bytes()) for n in REGISTER}
    if any(remote.get(n)!=h for n,h in local.items()):raise ValueError("Public registration differs from local files")
    observed=parsedate_to_datetime(resp.headers["Date"]).astimezone(UTC)
    if abs((observed-datetime.now(UTC)).total_seconds())>600:raise ValueError("Stale server date or host clock")
    return observed,local


def activate(revision,proxy):
    observed,blobs=public_registration(revision,proxy)
    if observed<=asdate(read(HERE/"baseline.json")["finished_utc"]):raise ValueError("Registration predates the baseline")
    cutoff=(observed+timedelta(days=2)).replace(hour=0,minute=0,second=0,microsecond=0)
    return dict(kind="activation",registration_commit=revision,registered_blobs=blobs,public_observation_utc=stamp(observed),
                cutoff_utc=stamp(cutoff))


def public_activation(revision,proxy):
    if not re.fullmatch("[0-9a-f]{40}",revision):raise ValueError("Full public activation commit required")
    u=f"{GITHUB}/contents/{STUDY}/activation.json"
    r=get(u,proxy,{"ref":revision,"nonce":str(time.time_ns())})
    import base64
    item=r.json();raw=base64.b64decode(item["content"]);a=json.loads(raw)
    if item["sha"]!=gitblob(raw):raise ValueError("Invalid public receipt")
    _,blobs=public_registration(a["registration_commit"],proxy)
    public_registration(revision,proxy)
    epoch=asdate(a["public_observation_utc"])
    if epoch<=asdate(read(HERE/"baseline.json")["finished_utc"]) or a["kind"]!="activation" or a["registered_blobs"]!=blobs or a["cutoff_utc"]!=stamp(
        (epoch+timedelta(days=2)).replace(hour=0,minute=0,second=0,microsecond=0)):
        raise ValueError("Activation does not bind this protocol")
    # The independent server timestamp for this receipt is checked by witness().
    return a,sha(raw)


def witness(a,activation_ref,proxy,previous=None):
    if previous:
        if previous["activation_commit"]!=activation_ref or previous["cutoff_utc"]!=a["cutoff_utc"]:
            raise ValueError("Unrelated public witness")
        proof=previous["witness"]
        if (proof.get("kind") not in ("GitHub public PushEvent","GitHub public repository activity")
                or not re.fullmatch(r"[0-9]+",str(proof.get("id","")))
                or proof["head"]!=activation_ref or asdate(proof["utc"])>=asdate(a["cutoff_utc"])):
            raise ValueError("Invalid earlier PushEvent")
        return proof
    try:
        activity=get(f"{GITHUB}/activity",proxy,{"per_page":100,"ref":"refs/heads/codex/logit-cache-forward-evidence"}).json()
    except (ValueError,RuntimeError):
        activity=[]
    for e in activity:
        if (e["after"]==activation_ref and e["activity_type"] in ("push","branch_creation")
                and asdate(e["timestamp"])<asdate(a["cutoff_utc"])):
            return dict(kind="GitHub public repository activity",id=str(e["id"]),utc=e["timestamp"],head=activation_ref)
    for page in range(1,4):
        events=get(f"{GITHUB}/events",proxy,{"per_page":100,"page":page}).json()
        for e in events:
            if (e.get("public") and e["type"]=="PushEvent" and e["payload"].get("head")==activation_ref
                    and asdate(e["created_at"])<asdate(a["cutoff_utc"])):
                return dict(kind="GitHub public PushEvent",id=e["id"],utc=e["created_at"],head=activation_ref)
        if len(events)<100:break
    raise ValueError("No pre-cutoff public GitHub activity or PushEvent available yet. Retry the observation.")


def current_objects(obj):
    found={fam:set() for fam in BASES}
    for fam,data in obj["families"].items():
        for r in data["repos"].values():
            for f in r["files"]:
                if f["sha256"]:found[fam].add(f["sha256"])
    for oid,x in obj.get("earlier_known_file_objects",{}).items():found[x["family"]].add(oid)
    return found


def history(repo,revision,begin,proxy):
    commits=[]
    for page in pages(f"{HF}/{repo}/commits/{revision}",proxy):
        commits.extend(page)
    # Full reachable history: do not infer a file date from the latest upload or card edit.
    seen=set()
    for c in reversed(commits):
        d=get(f"{HF}/{repo}/revision/{c['id']}",proxy,{"blobs":"true"}).json()
        assert d["sha"]==c["id"]
        for f in sorted(d.get("siblings",[]),key=lambda x:x["rfilename"]):
            path=f["rfilename"];oid=f.get("lfs",{}).get("sha256")
            if not path_ok(path) or not oid or (path,oid) in seen:continue
            seen.add((path,oid))
            yield dict(repo=repo,path=path,sha256=oid,bytes=f["size"],first_commit=c["id"],first_utc=c["date"],
                       created_utc=begin,key=repo+"@"+c["id"]+"/"+path)


def observe(a,activation_ref,receipt_hash,proof,proxy):
    b=read(HERE/"baseline.json");previous=current_objects(b);snap=snapshot(proxy)
    events=[];gap={fam:set() for fam in BASES}
    for fam,data in snap["families"].items():
        for repo,v in data["repos"].items():
            old=b["families"][fam]["repos"].get(repo)
            if old and old["head"]==v["head"]:continue
            for e in history(repo,v["head"],v["created_utc"],proxy):
                if asdate(e["first_utc"])<=asdate(a["cutoff_utc"]):gap[fam].add(e["sha256"])
                else:
                    e["family"]=fam;events.append(e)
    return dict(kind="observation",activation_commit=activation_ref,activation_sha256=receipt_hash,cutoff_utc=a["cutoff_utc"],
                registration_commit=a["registration_commit"],witness=proof,snapshot=snap,events=events,
                old_objects={k:sorted(previous[k]|gap[k]) for k in BASES})


def assign(observations,ids,evidence,quota=6):
    if not observations:raise ValueError("At least one observation required")
    base=observations[0];events={};old={k:set() for k in BASES}
    for report in observations:
        for k in ("registration_commit","activation_commit","activation_sha256","cutoff_utc","witness"):
            if report[k]!=base[k]:raise ValueError("Mixed activation evidence")
        for f,records in report["old_objects"].items():old[f].update(records)
        for event in report["events"]:
            if event["key"] in events and events[event["key"]]!=event:raise ValueError("Event changed")
            events[event["key"]]=event
    used_owners=set();used_sigs=set();slots={k:[] for k in BASES};ledger=[];blocked=False
    for e in sorted(events.values(),key=lambda x:(asdate(x["first_utc"]),x["repo"],x["path"],x["sha256"])):
        fam=e["family"];oid=e["sha256"];ev=evidence.get(e["key"],{});identity=ids.get(oid)
        def receipt(obj):
            r=ids.get(obj)
            if r is None:return None
            if r.get("file_sha256")!=obj or r.get("family")!=fam or r.get("status") not in ("compatible","incompatible"):
                raise ValueError("Invalid identity receipt")
            if r["status"]=="compatible" and not re.fullmatch("[0-9a-f]{64}",r.get("signature","")):
                raise ValueError("Invalid numerical fingerprint")
            return r
        identity=receipt(oid);old_id=[receipt(x) for x in old[fam]]
        if min(asdate(e["first_utc"]),asdate(e["created_utc"]))<=asdate(base["cutoff_utc"]):status="before cutoff"
        elif oid in old[fam]:status="previous exact bytes"
        elif len(slots[fam])==quota:status="outside filled quota"
        elif blocked:status="waiting for an earlier unresolved event"
        elif ev.get("decision")=="exclude" and ev.get("reason") and ev.get("sources"):status="documented ineligible origin"
        elif identity and (identity["status"]=="incompatible" or identity.get("file_type")!=15):status="incompatible checkpoint or preset"
        elif (not identity or not ev.get("producer") or ev.get("decision")!="independent"
              or not ev.get("license") or not re.fullmatch(r"[0-9a-f]{40}",ev.get("base_revision",""))
              or len({url for url in ev.get("sources",[]) if isinstance(url,str) and url.startswith("https://")})<2):
            status="pending identity or independent producer";blocked=True
        elif ev["producer"] in used_owners:status="repeated underlying producer"
        elif identity["family"]!=fam:raise ValueError("Fingerprint family mismatch")
        elif identity["signature"] in used_sigs or any(x and x.get("signature")==identity["signature"] for x in old_id):
            status="same decoded active weights"
        elif any(not x for x in old_id):status="pending baseline weight comparison";blocked=True
        else:
            status="enrolled";slots[fam].append(e["key"]);used_owners.add(ev["producer"]);used_sigs.add(identity["signature"])
        old[fam].add(oid)
        ledger.append(dict(key=e["key"],status=status))
    return dict(status="ready" if all(len(x)==quota for x in slots.values()) else "awaiting external releases",
                slots=slots,primary_triples={f:[ls[i:i+3] for i in range(0,len(ls)-2,3)] for f,ls in slots.items()},ledger=ledger)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--proxy")
    sub=p.add_subparsers(dest="action",required=True)
    s=sub.add_parser("baseline");s.add_argument("--out",required=True,type=Path)
    s=sub.add_parser("activate");s.add_argument("--registration-commit",required=True);s.add_argument("--out",required=True,type=Path)
    s=sub.add_parser("watch");s.add_argument("--activation-commit",required=True);s.add_argument("--previous",type=Path);s.add_argument("--out",required=True,type=Path)
    s=sub.add_parser("qualify");s.add_argument("--poll",type=Path,nargs="+",required=True)
    s.add_argument("--identities",type=Path,required=True,help="Directory of individual identity.py JSON receipts")
    s.add_argument("--evidence",type=Path,required=True);s.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    if args.action=="baseline":result=baseline(args.proxy)
    elif args.action=="activate":result=activate(args.registration_commit,args.proxy)
    elif args.action=="watch":
        a,h=public_activation(args.activation_commit,args.proxy)
        proof=witness(a,args.activation_commit,args.proxy,read(args.previous) if args.previous else None)
        result=observe(a,args.activation_commit,h,proof,args.proxy)
    else:
        ids=read(HERE/"known-identities.json")["by_file_sha256"]
        for path in sorted(args.identities.glob("*.json")):
            data=read(path);oid=data["file_sha256"]
            if oid in ids and ids[oid]!=data:raise ValueError("Two different identity receipts")
            ids[oid]=data
        result=assign([read(f) for f in args.poll],ids,read(args.evidence))
    write_once(args.out,result)

if __name__=="__main__":main()
