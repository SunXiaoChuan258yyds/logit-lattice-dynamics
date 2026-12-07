"""Separate shared model/packet production, independent task bills, and replay digests."""
from pathlib import Path
import platform
from study import BASE,DLL,HERE,INPUTS,QEV,WORK,catalog,read,save,sha


def main():
    inv=read(INPUTS);items=catalog();transport=read(WORK/"transport.json")
    capture=read(WORK/"capture.json");prod=read(WORK/"production.json");pre=read(HERE/"preflight.json")
    retries=[line for line in (WORK/"download.log").read_text(encoding="utf-8-sig",errors="replace").splitlines()
             if line.strip() and " verified " not in line]
    files={}
    def add(f):
        k=f.relative_to(WORK).as_posix();files[k]=dict(bytes=f.stat().st_size,sha256=sha(f))
    for n in items:add(WORK/"weights"/(n+".gguf"))
    for fam in inv["base_models"]:
        for f in sorted((WORK/fam).rglob("*")):
            if f.is_file() and f.name!="tokens.json":add(f)
    for name in ["capture-binding.json","capture.json","production.json","transport.json","attempts.jsonl","download.log"]:
        add(WORK/name)
    save(HERE/"raw-index.json",dict(files=files,bytes=sum(x["bytes"] for x in files.values()),
        source_datasets=dict(lambada=inv["dataset"]["url"],wiki=inv["wiki"]),
        private_native_ids="Reconstruct from the pinned corpora by running preflight."))
    def bytes_for(check):return sum(v["bytes"] for k,v in files.items() if check(k))
    signature_groups={}
    for fam,info in pre["families"].items():
        g={}
        for n in info["candidates"]:
            sig=pre["files"][n].get("signature")
            if sig:g.setdefault(sig,[]).append(n)
        signature_groups[fam]=list(g.values())
    attempts=[tuple(__import__("json").loads(s)) for s in (WORK/"attempts.jsonl").read_text().splitlines()]
    assert len(set(attempts))==len(attempts)==capture["total_attempts"]<=1536
    counts={fam:{} for fam in inv["base_models"]}
    for fam in counts:
        p=WORK/fam/"tokens.json"
        if p.exists():
            rows=read(p);counts[fam]=dict(context=sum(len(r["context"]) for r in rows),
                full_forward_tokens=sum(len(r["full"] if r["aligned"] else r["context"]) for r in rows),
                aligned_targets=sum(len(r["full"])-len(r["context"]) for r in rows if r["aligned"]))
    save(HERE/"costs.json",dict(inputs=sha(INPUTS),predictions=sha(HERE/"predictions.json"),results=sha(HERE/"results.json"),
        platform=platform.platform(),cpu_threads_per_forward=4,model_bytes=bytes_for(lambda k:k.startswith("weights/")),
        dense_arrays_bytes=bytes_for(lambda k:"/escrow/" in k),capture_arrays_bytes=bytes_for(lambda k:"/capture/" in k),
        packet_storage_bytes=bytes_for(lambda k:"/packets/" in k),attempts=len(attempts),
        acquisition_elapsed_seconds=max((WORK/"weights"/(k+".gguf")).stat().st_mtime for k in items)-transport["started_unix"],
        acquisition_chunk_bytes=transport["chunk"],source_download_bytes=sum(f["bytes"] for f in items.values()),
        acquisition_accounting="Verified unique source-object payload; HTTP headers, transport retransmissions and incomplete failed requests were not metered.",
        acquisition_retry_messages=retries,
        model_capture_seconds={n:r["seconds"] for n,r in capture["models"].items()},
        model_document_attempts={n:sum(k==n for k,i in attempts) for n in items},tokens=counts,
        named_tensor_content_groups=signature_groups,production=prod,
        binaries={name:sha(DLL/name) for name in ["llama.dll","ggml.dll","ggml-base.dll","ggml-cpu-alderlake.dll"]},
        qeval_source_sha256=sha(QEV),summary=read(HERE/"results.json")["summary"]))


if __name__=="__main__":main()

