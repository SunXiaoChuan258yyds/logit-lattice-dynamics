"""Archive required raw replay files and failure logs. Skip reproducible download splits and API caches."""
import argparse
from archive import HERE,WORK,save,sha

def collect():
    entries={}
    for p in sorted(WORK.rglob("*")):
        if not p.is_file():continue
        rel=p.relative_to(WORK)
        if rel.parts[0]=="discovery" or rel.name.startswith("part-") or rel.name.endswith(".part"):continue
        entries[rel.as_posix()]={"bytes":p.stat().st_size,"sha256":sha(p)}
    save(HERE/"raw-index.json",dict(files=entries,bytes=sum(v["bytes"] for v in entries.values()),
        unavailable_weights={},source_note="Qwen historical ranges/receipts are the existing build/q35-market inputs; the five old full GGUFs are verified via their original private archive."))

if __name__=="__main__":collect()
