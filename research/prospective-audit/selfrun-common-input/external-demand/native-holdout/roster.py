"""Combine screened native references and separate the registered operator checks."""
from urllib.parse import quote
from sources import HERE, HUB, SALT, read, save, sha


def build():
    local=read(HERE/"eaddario-roster.json")["all_archive_files"]
    scan=read(HERE/"external-scan.json")
    external=[]
    for repo in ("jesdga/basalt-kld-bases","jabbatheduck/basalt-kld","devvexus/ms-kld-reference","ttindall/qwen4-35b-a3b-kld-study"):
        entry=scan[repo]
        for path,obj in entry["objects"].items():
            if not path.endswith(".kld"):
                continue
            key=f"{SALT}/roster/{repo}/{path}"
            external.append(dict(repo=repo,file=path,**obj,revision=entry["revision"],card_url=entry["card"],
                card_sha256=entry["card_sha256"],hash_order=sha(key.encode()),
                url=f"{HUB}/datasets/{repo}/resolve/{entry['revision']}/{quote(path)}"))
    ranked=sorted(local+external,key=lambda o:o["hash_order"])
    selected=[]
    for o in ranked:
        # In the only contested prefix the two additional Basalt records are for
        # Qwen3.8-27B and Qwen3.8-Flash-Next, which repeat the required Qwen family.
        if o["repo"]=="jesdga/basalt-kld-bases" and o["file"] in ("qwen38-27b-bf16-base.kld","flashnext-bf16-base.kld"):
            continue
        selected.append(o)
        if len(selected)==4:break
    assert [o["sha256"] for o in selected]==[x["sha256"] for x in local[:4]]
    extra=[min((o for o in external if o["repo"]==r),key=lambda o:o["hash_order"]) for r in
        ("ttindall/qwen4-35b-a3b-kld-study","devvexus/ms-kld-reference")]
    save(HERE/"roster.json",dict(selected=selected+extra,main_count=4,
        operator_count=2,external_plausible=external,hash_prefix=[dict(repo=x["repo"],file=x["file"],rank=x["hash_order"]) for x in ranked[:7]]))


if __name__=="__main__":build()
