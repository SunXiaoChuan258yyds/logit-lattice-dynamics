"""Cross-check each measured primary row against its small, pinned llama-perplexity output."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
from pathlib import PurePosixPath
import re

import requests

from capture import BASE, read, write


def capture_logs(proxy):
    inv,ledger,extras=read("inventory.json"),read("tables.json"),read("other-files.json")
    numbers=r"([0-9.]+)"
    def check(item):
        repo,row=item
        label=row["label"].replace(" (naive)","-naive").lower()
        # This card omits "-naive" in this native filename; retain the link and test all three scalars.
        if repo=="eaddario/Qwen3.5-4B-GGUF" and label.endswith("-naive"):
            label=label.removesuffix("-naive")
        found=[p for p in extras[repo] if PurePosixPath(p).name.lower()==label+".ppx"]
        assert len(found)==1,(repo,label,found)
        path=found[0]
        url=f"{BASE}/{repo}/resolve/{inv[repo]['head']}/{path}"
        resp=requests.get(url,proxies={"https":proxy} if proxy else {},timeout=(15,30))
        resp.raise_for_status()
        b=resp.content
        digest=hashlib.sha256(b).hexdigest()
        m=extras[repo][path]
        assert len(b)==m["size"]
        if m["sha256"]:
            assert digest==m["sha256"]
        else:
            assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\x00"+b).hexdigest()==m["oid"]
        text=b.decode("utf-8-sig")
        def stats(pattern,se=True):
            match=re.search(pattern+r"\s*:\s*"+numbers+(r"\s*±\s*"+numbers if se else ""),text)
            if not match: return None
            return list(match.groups()) if se else match[1]
        ppl=stats(r"Mean PPL\(Q\)")
        base=stats(r"Mean PPL\(base\)")
        kld=stats(r"Mean\s+KLD")
        rho=stats(r"Cor\(ln\(PPL\(Q\)\), ln\(PPL\(base\)\)\)",False)
        assert ppl and base and kld and rho,(repo,path)
        agreement={key:Decimal(row[key])==Decimal(val) for key,val in
                   [("ppl",ppl[0]),("rho",rho),("kld",kld[0])]}
        return repo,str(row["line"]),dict(path=path,url=url,sha256=digest,card=row["line"],
            ppl=ppl[0],ppl_se=ppl[1],base_ppl=base[0],base_ppl_se=base[1],kld=kld[0],kld_se=kld[1],rho_pct=rho,
            exactly_matches_card=agreement)
    tasks=[]
    for repo,x in ledger.items():
        lines={p[name] for p in x["primary"] for name in ("optimized_line","comparator_line")}
        tasks.extend((repo,r) for t in x["tables"] for r in t["rows"] if r["line"] in lines)
    out={}
    with ThreadPoolExecutor(6) as pool:
        for repo,line,f in pool.map(check,tasks):
            out.setdefault(repo,{})[line]=f
    write("native-scores.json",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--proxy")
    capture_logs(parser.parse_args().proxy)
