"""Bind dated card versions and linked files, distinguishing as-of evidence from a run-time hash."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from capture import BASE, read, write


def history(proxy,first=False):
    inv,tables=read("inventory.json"),read("tables.json")
    original=read("chronology.json") if first else {}
    def client():
        s=requests.Session()
        if proxy:s.proxies["https"]=proxy
        s.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.4,status_forcelist=(429,500,502,503,504))))
        return s
    def one(item):
        repo,m=item
        s=client(); blob=s.get(f"{BASE}/api/models/{repo}/tree/{m['head']}?expand=true&limit=100",timeout=(15,45))
        blob.raise_for_status()
        found=None
        while True:
            found=next((x for x in blob.json() if x["path"]=="README.md"),None)
            if found or "next" not in blob.links:break
            blob=s.get(blob.links["next"]["url"],timeout=(15,45));blob.raise_for_status()
        assert found and found["lastCommit"]
        cc=found["lastCommit"]
        own=m["files"]
        own_revision=m["head"]
        if first:
            cc=dict(id=original[repo]["first_complete"]["revision"],date=original[repo]["first_complete"]["date"])
            own_revision=cc["id"]
            z=s.get(f"{BASE}/api/models/{repo}/revision/{own_revision}?blobs=true",timeout=(15,45))
            z.raise_for_status()
            own={x["rfilename"]:dict(size=x["size"],sha256=x["lfs"]["sha256"]) for x in z.json()["siblings"]
                 if x["rfilename"].lower().endswith(".gguf")}
        date=cc["date"]
        anchor=dict(commit=cc["id"],date=date,
                    note="First public card revision with complete present primary rows." if first else
                    "Date of last change to this exact public card; original measurement dates may be earlier.")
        by={row["line"]:row for t in tables[repo]["tables"] for row in t["rows"]}
        all_lines=sorted({v[p+"_line"] for v in tables[repo]["primary"] for p in ("optimized","comparator")})
        files={}
        for i in all_lines:
            row=by[i]; link=row["artifact"]
            if link is None:
                files[str(i)]=dict(status="no linked file in metric row",bytes=None)
                continue
            if link["kind"]=="own-pinned":
                obj=own.get(link["path"])
                if obj is None:
                    files[str(i)]=dict(status="own file missing at this revision",bytes=None,repo=repo,
                                       revision=own_revision,filename=link["path"])
                    continue
                files[str(i)]=dict(status="pinned card repository file",bytes=obj["size"],sha256=obj["sha256"],
                                    repo=repo,revision=own_revision,filename=link["path"])
                continue
            assert link["kind"]=="external-mutable"
            other=link["repo"]; at=link["ref"]
            commits=s.get(f"{BASE}/api/models/{other}/commits/{at}",timeout=(15,45))
            commits.raise_for_status()
            historical=None
            while True:
                historical=next((c for c in commits.json() if c["date"][:19]<=date[:19]),None)
                if historical or "next" not in commits.links:break
                commits=s.get(commits.links["next"]["url"],timeout=(15,45));commits.raise_for_status()
            if not historical:
                files[str(i)]=dict(status="no public linked-repo commit before card date",bytes=None,repo=other,filename=link["path"])
                continue
            rev=historical["id"]
            z=s.get(f"{BASE}/api/models/{other}/revision/{rev}?blobs=true",timeout=(15,45))
            z.raise_for_status()
            obj=next((x for x in z.json()["siblings"] if x["rfilename"]==link["path"]),None)
            if obj is None:
                files[str(i)]=dict(status="path absent in upstream revision as of card date",bytes=None,
                                 repo=other,filename=link["path"],revision=rev)
                continue
            files[str(i)]=dict(status="mutable card link resolved as of card date; run did not publish a digest",
                repo=other,filename=link["path"],revision=rev,revision_date=historical["date"],bytes=obj["size"],sha256=obj["lfs"]["sha256"])
        return repo,dict(card_version=anchor,files=files)
    with ThreadPoolExecutor(7) as pool:
        result=dict(pool.map(one,[(k,v) for k,v in inv.items() if not first or k in original]))
    write("first-identities.json" if first else "historical-identities.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--proxy")
    parser.add_argument("--first",action="store_true")
    args=parser.parse_args()
    history(args.proxy,args.first)
