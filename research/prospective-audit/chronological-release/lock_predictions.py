"""Bind the packet-only predictions, input digests, source conversion, and observed failure history."""
from pathlib import Path
from itertools import combinations
from archive import FILES,HERE,WORK,read,save,sha
from predict_late import scope_dirs


def lock():
    production=read(WORK/"producer.json");independent=read(WORK/"writer-replay.json")
    assert independent["successful_candidate_file_or_directory_reads"]==0
    assert len(independent["packet_hashes"])==20
    for p,d in independent["packet_hashes"].items():assert sha(WORK/p)==d
    first=read(WORK/"capture-status.json");history={}
    source=read(HERE/"sources.json");old=read(WORK/"earlier-identity.json")
    actual={};models={};scopes={}
    for fam,names in FILES.items():
        for n in names:
            key=fam+"-"+n;f=WORK/"capture"/key;s=source["candidates"][fam][n]
            if not (f/"complete.json").exists():
                assert first[key]["status"]=="failed"
                models[key]=dict(status="failed",first_attempt=first[key]);continue
            pre=read(f/"preflight.json");cap=read(f/"complete.json")
            assert pre["file_sha256"]==s["sha256"]
            models[key]=dict(status="ok",first_attempt=first.get(key),public_sha256=s["sha256"],
                file_bytes=s["bytes"],native_seconds=cap["seconds"],sum_forward_seconds=sum(x["seconds"] for x in cap["documents"]),
                positions=sum(x["n_positions"] for x in cap["documents"]),input_tokens=sum(x["n_tokens"] for x in cap["documents"]),
                preflight_seconds=pre["preflight_seconds"],vocab=pre["valid"],vocabulary_order_sha256=pre["catalogue_token_sha256"],
                named_tensors_sha256=pre["named_tensors_sha256"],tensor_count=pre["full_named_tensor_count"],
                checkpoint_anchors=pre["checkpoint_anchors"],capture_sha256=sha(f/"complete.json"),
                output_bytes=sum(x["bytes"] for x in cap["documents"]))
            tensor={k:v["sha256"] for k,v in read(f/"tensor-hashes.json").items()};actual[key]=tensor
            if fam=="qwen":
                history[n]={k:overlap(tensor,v["named_tensors"]) for k,v in old.items()}
        for sid,(i,j,ns) in scope_dirs(fam).items():
            v=read(WORK/"packet-decisions"/fam/(sid+".json"));v["indices"]=[i,j]
            assert set(v["models"])|set(v["failed"])==set(ns)
            scopes[fam+"/"+sid]=v
    pairs={f"{a}/{b}":overlap(actual[a],actual[b]) for a,b in combinations(actual,2) if a.split("-")[0]==b.split("-")[0]}
    save(HERE/"predictions.json",dict(protocol_git="3f11073f61f1dd866b54902da4593f1d3fc828f3",
        protocol_sha256=sha(HERE/"PROTOCOL.md"),rows_sha256=sha(HERE/"rows.json"),source_sha256=sha(HERE/"sources.json"),
        code_sha256={p.name:sha(p) for p in [HERE/"predict_late.py",HERE/"teacher.py",HERE/"capture_late.py",
            HERE/"replay_writer.py",HERE/"earlier_weights.py",HERE/"secondary_worker.py",HERE/"lock_predictions.py"]},
        first_writer_sha256=sha(WORK/"producer.json"),independent_writer_receipt=independent,
        capture=models,earlier_Qwen_payloads=history,within_study_payloads=pairs,
        costs_interpretation="The reader shared candidate partitions and pair curves across menus. A temporary second worker finished six WikiText curves concurrently with the full panel and stopped on low available RAM. The main worker completed the other scope and reused finished WikiText curves. Times are actual implementation measurements. Progressive teacher bytes include the selected stage and qeval; direct is the full-word comparator.",
        scopes=scopes))


def overlap(a,b):
    common=set(a)&set(b);same=sum(a[k]==b[k] for k in common)
    return dict(first_count=len(a),second_count=len(b),common=len(common),identical=same,
                identical_named_payloads=len(a)==len(b)==same)


if __name__=="__main__":lock()
