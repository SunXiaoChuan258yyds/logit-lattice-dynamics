"""Parse public card tables, retaining artifact identity and author-declared control labels."""
import re
from urllib.parse import unquote

from capture import BASE, HERE, LOCAL, hashbytes, read, write

NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")
METHOD_CARDS={"Inkling-2-Mini-DKL","Inkling-2-Mini-JQK","Nanbeige4.3-33B-JQK","JQ2_K-JQ6_K-Test-Models","IQ2_NL-IQ3_NL-Test-Models"}


def number(cell):
    hit=NUM.search(cell.replace(",",""))
    return hit[0] if hit else None


def link(cell,refs):
    cell=cell.strip().replace("**","").replace("`","")
    hit=re.search(r"\[([^\]]+)\]\(([^)]+)\)",cell)
    if hit:
        return hit[1],hit[2]
    hit=re.search(r"\[([^\]]+)\]\[([^\]]+)\]",cell)
    if hit:
        return hit[1],refs.get(hit[2].lower())
    return cell,None


def artifact(repo,rev,label,url):
    if not url:
        return None
    if url.startswith("./") or url.startswith("../"):
        name=unquote(url.removeprefix("./"))
        if name.lower().endswith(".gguf") and not name.startswith("../"):
            return dict(repo=repo,path=name,ref=rev,kind="own-pinned")
    match=re.match(r"https?://huggingface\.co/([^/]+/[^/]+)/(?:blob|resolve)/([^/]+)/([^?#]+)",url)
    if match:
        return dict(repo=match[1],path=unquote(match[3]),ref=match[2],
                    kind="external-mutable" if match[2]=="main" else "linked-revision")
    return dict(url=url,kind="link-without-file")


def extract(repo,meta,card):
    lines=card.splitlines()
    refs={k.lower():u for k,u in re.findall(r"(?m)^\s*\[([^\]]+)\]:\s*<?([^\s>]+)",card)}
    headings=[];tables=[]; i=0
    while i<len(lines):
        line=lines[i]
        if line.strip().startswith(("#","1. **","2. **","3. **")):
            headings.append(line.strip())
        if not line.lstrip().startswith("|"):
            i+=1
            continue
        first=i
        while i<len(lines) and lines[i].lstrip().startswith("|"):
            i+=1
        block=lines[first:i]
        cols=[c.strip() for c in block[0].strip().strip("|").split("|")]
        has_pair=any("PPL" in c for c in cols) and any("KLD" in c for c in cols)
        if not has_pair:
            continue
        table=dict(line=first+1,headings=headings[-2:],columns=cols,rows=[])
        for j,text in enumerate(block[2:]):
            cells=[c.strip() for c in text.strip().strip("|").split("|")]
            if len(cells)!=len(cols):
                raise ValueError((repo,first+j+3,cols,cells))
            label,url=link(cells[0],refs)
            row=dict(line=first+j+3,label=label,href=url,artifact=artifact(repo,meta["head"],label,url))
            if cols[0]=="Model" and "μPPL" in cols and "μKLD" in cols:
                for name,col in [("ppl","μPPL"),("rho","𝜌PPL"),("kld","μKLD"),("size_reported","Size (GB)"),("bpw","BPW")]:
                    row[name]=number(cells[cols.index(col)]) if col in cols else None
            else:
                row["aligned_cells"]={c:v for c,v in zip(cols,cells)}
            table["rows"].append(row)
        tables.append(table)
    return tables


def primary(short,table,card):
    rows=table["rows"]
    by={r["label"]:r for r in rows}
    pairs=[]
    if short in METHOD_CARDS or not rows or "ppl" not in rows[0]:
        return pairs
    for r in rows:
        n=r["label"]
        suffix=re.search(r"(?:-(bartowski|unsloth|naive)| \((naive)\))$",n,re.I)
        if not suffix:
            continue
        kind=(suffix[1] or suffix[2]).lower()
        stem=n[:suffix.start()]
        if kind!="naive":
            assert r["artifact"] and r["artifact"].get("repo","").split("/")[0].lower()==kind,(short,n,r)
        if stem in by:
            local=by[stem]
            stratum="same-nominal-layerwise"
        elif stem+"-bpw" in by:
            local=by[stem+"-bpw"]
            stratum="same-nominal-target-bpw"
        elif stem.endswith("Q4_K_M") and "were matched to" in card:
            local=by[stem[:-2]+{"bartowski":"-B","unsloth":"-U","naive":""}[kind]]
            stratum="explicit-bpw-match"
        else:
            raise ValueError(("unmatched comparator",short,n))
        assert r["ppl"] and r["kld"] and local["ppl"] and local["kld"]
        assert local["artifact"] and local["artifact"]["kind"]=="own-pinned"
        pairs.append(dict(optimized=local["label"],comparator=n,optimized_line=local["line"],
                          comparator_line=r["line"],comparator_type=kind,stratum=stratum))
    return pairs


def ledger():
    out={}
    inv=read("inventory.json")
    for repo,meta in inv.items():
        short=repo.split("/")[1]
        if not meta["card"]:
            out[repo]=dict(tables=[],primary=[],classification="missing card")
            continue
        blob=(LOCAL/(short+".md")).read_bytes()
        assert hashbytes(blob)==meta["card"]["sha256"]
        s=blob.decode("utf-8-sig")
        tables=extract(repo,meta,s)
        pairs=[pair for t in tables for pair in primary(short,t,s)]
        reason=("primary named comparison" if pairs else "separate quantizer-method evidence" if short in METHOD_CARDS
                else "quality ladder without a named quality-table comparator" if tables else "no paired metrics table")
        if pairs:
            assert len(pairs)==len({(p["optimized_line"],p["comparator_line"]) for p in pairs})
        retention=[]
        for n,line in enumerate(s.splitlines(),1):
            if re.search(r"\bkeep (?:the )?versions? with",line,re.I):
                criterion=("correlation and mean KL" if "𝜌PPL" in line and "μKLD" in line else
                           "correlation" if "𝜌PPL" in line else "best scores, no scalar stated")
                retention.append(dict(line=n,criterion=criterion))
        out[repo]=dict(classification=reason,tables=tables,primary=pairs,retention=retention)
    write("tables.json",out)


if __name__=="__main__":
    ledger()
