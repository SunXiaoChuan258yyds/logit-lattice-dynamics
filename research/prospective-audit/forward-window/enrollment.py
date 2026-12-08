"""Seal the registered event roster, reconcile later polls, and capture published GGUFs."""
import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import publication
import watch

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "chronological-release"
FAMILIES = ("qwen", "gpt2")
V = {"qwen": 248070, "gpt2": 50257}
DLL_BASE_SHA = "4bcf3a1870432aba5b2f40c9f159b038eb605eefd7aede48e3a37dfe0a88f595"
DLL_LLAMA_SHA = "003d86c9d40d9fb344d46de8265fd2ad64dbe2dd9e3661e1a0970e4c72675171"
# Names and SHA-256s of all 19 runtime/backend DLLs from the published Windows CPU x64 ZIP.
# Release asset SHA-256: 04c1a3b5716e9b84843325049d6acca03e5a5ade3a8d2345f6e1546f155c1d68.
DLL_SET_SHA = "4eb697e039b55cb34e6a2e37fdafb6f3d48a8c637c4a9b86929ab6cd0fd09b73"


def hash_obj(obj):
    return watch.sha(watch.canonical(obj))


def require_archived_polls(polls, revision=None):
    """Require every archived receipt while allowing additional complete polls."""
    supplied = {hash_obj(poll) for poll in polls}

    def require(poll, path):
        if hash_obj(poll) not in supplied:
            raise ValueError(f"Missing or altered archived poll: {path}")

    if revision is None:
        for pattern in ("observation-*.json", "observations/*/observation.json"):
            for path in sorted(HERE.glob(pattern)):
                require(watch.read(path), path.relative_to(HERE))
        # A checkout also binds committed scans hidden by local edits or deletions.
        # An exported study directory has only its on-disk archive.
        if not any((directory / ".git").exists() for directory in (HERE, *HERE.parents)):
            return
        revision = "HEAD"
    else:
        publication.check_commit(revision)

    git = ["git", "-C", str(HERE)]
    tree = subprocess.check_output([*git, "ls-tree", "-rz", revision, "--", "."])
    for entry in tree.split(b"\0")[:-1]:
        metadata, path = entry.split(b"\t", 1)
        if re.fullmatch(rb"observation-[^/]*\.json|observations/[^/]+/observation\.json", path):
            blob = metadata.split()[2].decode("ascii")
            raw = subprocess.check_output([*git, "cat-file", "blob", blob])
            require(json.loads(raw), os.fsdecode(path))


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def utc():
    return watch.stamp(datetime.now(timezone.utc))


def acquisition(path, expected_sha):
    result=dict(receipt_filename=None,receipt_sha256=None,download_bytes=None,download_seconds=None,
                source_authentication_seconds=None)
    if path is None:
        return result
    path=Path(path)
    doc=watch.read(path)
    if doc.get("file_sha256")!=expected_sha:
        raise ValueError("External acquisition receipt belongs to another GGUF")
    for k in ("download_bytes","download_seconds","source_authentication_seconds"):
        val=doc.get(k)
        if val is not None and (isinstance(val,bool) or not isinstance(val,(int,float))
                or not math.isfinite(val) or val<0 or (k=="download_bytes" and not isinstance(val,int))):
            raise ValueError("Acquisition quantities must be measured nonnegative values or null")
        result[k]=val
    result.update(receipt_filename=path.name,receipt_sha256=hash_file(path))
    return result


def meter(directory, stage, elapsed, **counts):
    with (directory/"costs.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(dict(stage=stage,seconds=elapsed,**counts),allow_nan=False)+"\n")
        f.flush()


def costs(directory, started, elapsed):
    meter_path=directory/"costs.jsonl"
    return dict(external_acquisition=started.get("external_acquisition"),local_attempt_seconds=elapsed,
                local_stages=[json.loads(x) for x in meter_path.read_text(encoding="utf-8").splitlines()]
                if meter_path.exists() else [],physical_disk_bytes=None,backend_weight_read_bytes=None)


def check_poll(p, initial):
    for field in ("activation_commit", "registration_commit", "cutoff_utc", "activation_sha256", "witness"):
        if p[field] != initial[field]:
            raise ValueError("Observation from a different registered window: " + field)
    s = p["snapshot"]
    if (p["kind"] != "observation" or set(s["families"]) != set(FAMILIES)
            or set(p["old_objects"]) != set(FAMILIES)
            or watch.asdate(s["started_utc"]) > watch.asdate(s["finished_utc"])):
        raise ValueError("Incomplete observation")
    for family, group in s["families"].items():
        if (not isinstance(group["repos"], dict) or group["search_hits"] < len(group["repos"])
                or not re.fullmatch("[0-9a-f]{64}", group["search_ids_sha256"])):
            raise ValueError("Incomplete family snapshot")
    for e in p["events"]:
        if (e["family"] not in FAMILIES or not watch.slug_ok(e["family"], e["repo"])
                or not watch.path_ok(e["path"]) or not re.fullmatch("[0-9a-f]{40}", e["first_commit"])
                or e["key"] != e["repo"]+"@"+e["first_commit"]+"/"+e["path"]
                or not re.fullmatch("[0-9a-f]{64}", e["sha256"]) or e["bytes"] <= 0
                or e["repo"] not in s["families"][e["family"]]["repos"]
                or watch.asdate(e["first_utc"]) > watch.asdate(s["finished_utc"])):
            raise ValueError("Event contradicts the complete poll")


def materials(polls, identities, evidence, sources=None):
    return {"polls": polls, "identities": identities, "evidence": evidence, "sources_b64": sources or {}}


def check_sources(evidence, archive):
    """Bind the actual provenance bytes; independent attribution still requires a reviewer."""
    for row in evidence.values():
        if row.get("decision") not in ("independent","exclude"):
            continue
        links=row.get("sources",[])
        hashes=row.get("source_sha256",{})
        if not links or set(hashes)!=set(links):
            raise ValueError("Source URLs and archived provenance SHA-256s disagree")
        seen=set()
        for link in links:
            digest=hashes[link]
            if not re.fullmatch("[0-9a-f]{64}",digest) or digest not in archive:
                raise ValueError("Missing immutable archived provenance")
            contents=base64.b64decode(archive[digest],validate=True)
            if not contents or watch.sha(contents)!=digest:
                raise ValueError("Provenance archive digest mismatch")
            seen.add(digest)
        if row["decision"]=="independent" and len(seen)<2:
            raise ValueError("Two distinct provenance records are required")


def screen(m, initial):
    polls = m["polls"]
    check_sources(m["evidence"],m["sources_b64"])
    if not polls or polls[0] != initial:
        raise ValueError("Include the frozen initial complete observation")
    ends = []
    for poll in polls:
        check_poll(poll, initial)
        start = watch.asdate(poll["snapshot"]["started_utc"])
        if ends and start < ends[-1]:
            raise ValueError("Supply all completed scans in non-overlapping chronological order")
        ends.append(watch.asdate(poll["snapshot"]["finished_utc"]))
    if len({hash_obj(p) for p in polls}) != len(polls):
        raise ValueError("Duplicate poll")
    return watch.assign(polls, m["identities"], m["evidence"])


def build_roster(m, initial):
    result = screen(m, initial)
    polls = m["polls"]
    if len(polls) < 3 or result["status"] != "ready":
        raise ValueError("The two six-file quotas have not been confirmed")
    earlier = watch.assign(polls[:-1], m["identities"], m["evidence"])
    confirm = watch.assign([initial,polls[-1]],m["identities"],m["evidence"])
    old_end = watch.asdate(polls[-2]["snapshot"]["finished_utc"])
    last_start = watch.asdate(polls[-1]["snapshot"]["started_utc"])
    if earlier["slots"] != result["slots"] or confirm["slots"] != result["slots"] or last_start.date() <= old_end.date():
        raise ValueError("Require the same full roster before and after a later UTC day's complete scan")
    chosen = {k for keys in result["slots"].values() for k in keys}
    if len(chosen) != 12:
        raise ValueError("Expected twelve independent entrants")
    events = {}
    for p in polls:
        for e in p["events"]:
            if e["key"] not in chosen:
                continue
            ev = m["evidence"][e["key"]]
            ident = m["identities"][e["sha256"]]
            if (ident.get("bytes") != e["bytes"] or ident.get("decoder_dll_sha256") != DLL_BASE_SHA
                    or ident.get("file_type") != 15 or ident.get("status") != "compatible"):
                raise ValueError("Missing pinned numerical identity receipt")
            events[e["key"]] = dict(e, producer=ev["producer"], base_revision=ev["base_revision"],
                                    license=ev["license"], sources=ev["sources"], signature=ident["signature"],
                                    identity_sha256=hash_obj(ident), evidence_sha256=hash_obj(ev))
    owners = {" ".join(e["producer"].casefold().split()) for e in events.values()}
    if len(owners) != 12 or "" in owners:
        raise ValueError("Producer aliases require reconciliation")
    return dict(schema="registered-forward-roster-v1", status="sealed", events=events, slots=result["slots"],
                primary_triples=result["primary_triples"], ledger=result["ledger"], activation_commit=initial["activation_commit"],
                cutoff_utc=initial["cutoff_utc"], registration_commit=initial["registration_commit"],
                evidence=m, poll_sha256=[hash_obj(p) for p in polls], identities_sha256=hash_obj(m["identities"]),
                producer_evidence_sha256=hash_obj(m["evidence"]))


def read_inputs(paths, ids_dir, evidence, source_dir):
    ids = dict(watch.read(HERE/"known-identities.json")["by_file_sha256"])
    for p in sorted(ids_dir.glob("*.json")):
        v = watch.read(p)
        key = v["file_sha256"]
        if not re.fullmatch("[0-9a-f]{64}", key) or (key in ids and ids[key] != v):
            raise ValueError("Conflicting identity receipt")
        ids[key] = v
    records=watch.read(evidence)
    archive={}
    for row in records.values():
        for digest in row.get("source_sha256",{}).values():
            if not re.fullmatch("[0-9a-f]{64}",digest):
                raise ValueError("Invalid provenance hash")
            if digest not in archive:
                archive[digest]=base64.b64encode((source_dir/digest).read_bytes()).decode("ascii")
    return materials([watch.read(p) for p in paths], ids, records, archive)


def verified_public(commit, path, proxy):
    roster, receipt = publication.published_json(commit, path, proxy)
    initial = watch.read(HERE/"observation-000.json")
    publication.require_ancestor(initial["activation_commit"],commit)
    require_archived_polls(roster["evidence"]["polls"], commit)
    known=watch.read(HERE/"known-identities.json")["by_file_sha256"]
    if any(roster["evidence"]["identities"].get(key)!=v for key,v in known.items()):
        raise ValueError("Public roster omits or alters a registered historical numerical identity")
    if build_roster(roster["evidence"],initial) != roster:
        raise ValueError("Public roster fails eligibility replay")
    if watch.asdate(receipt["server_utc"]) < watch.asdate(roster["evidence"]["polls"][-1]["snapshot"]["finished_utc"]):
        raise ValueError("Roster cannot predate its confirmatory scan")
    return roster, receipt


def reconcile(old, new, initial):
    prior = old["evidence"]
    n = len(prior["polls"])
    if new["polls"][:n] != prior["polls"] or len(new["polls"]) == n:
        raise ValueError("Reconciliation must retain every sealed poll and add at least one later complete scan")
    if any(new["identities"].get(k) != v for k,v in prior["identities"].items()):
        raise ValueError("An archived identity receipt was lost or altered")
    outcome = screen(new, initial)
    changes = {s:{"locked":old["slots"][s],"recovered":outcome["slots"][s]} for s in FAMILIES
               if outcome["slots"][s] != old["slots"][s]}
    for key,e in old["events"].items():
        if (e["evidence_sha256"]!=hash_obj(new["evidence"].get(key,{})) and
                (new["evidence"].get(key,{}).get("producer")!=e["producer"]
                 or new["evidence"].get(key,{}).get("base_revision")!=e["base_revision"])):
            changes[e["family"]]={"locked":old["slots"][e["family"]],"recovered":outcome["slots"][e["family"]]}
    return dict(status="invalidated" if changes else "confirmed", affected_families=sorted(changes), changes=changes,
                roster_slots=old["slots"], primary_denominator=4, ledger=outcome["ledger"], evidence=new,
                poll_sha256=[hash_obj(p) for p in new["polls"]], evidence_sha256=hash_obj(new))


def validate_reconciliation(check, roster, roster_sha256):
    initial=watch.read(HERE/"observation-000.json")
    rebuilt=reconcile(roster,check["evidence"],initial)
    if (check.get("roster_sha256")!=roster_sha256 or any(check.get(k)!=v for k,v in rebuilt.items())
            or rebuilt["status"]!="confirmed"):
        raise ValueError("Later observations invalidate the sealed roster or the reconciliation is unverified")
    return check


def selected(roster, key):
    if key not in roster["events"]:
        raise ValueError("Event is outside the twelve public slots")
    return roster["events"][key]


def expected_cases(family):
    if hash_file(OLD/"rows.json") != watch.read(HERE/"baseline.json")["teacher_rows_sha256"]:
        raise ValueError("Registered causal input manifest has changed")
    rows = watch.read(OLD/"rows.json")
    if family=="gpt2":
        g = rows["gpt2"]
        return [dict(case="onnx",positions0=g["positions0"],n_tokens=len(g["tokens"]),
                     token_ids_sha256=hash_obj(g["tokens"]))]
    return [{k:v[k] for k in ("case","positions0","n_tokens","token_ids_sha256")} for v in rows["qwen"]]


def header(roster, commit, digest, key):
    e = selected(roster,key)
    return dict(schema="forward-native-capture-v1",family=e["family"],event_key=key, file_sha256=e["sha256"],
                file_bytes=e["bytes"],signature=e["signature"],roster_commit=commit,roster_sha256=digest,threads=4,
                registered_rows_sha256=hash_file(OLD/"rows.json"))


def open_capture(root, roster, roster_commit, roster_sha256, key):
    import numpy as np
    expected = header(roster,roster_commit,roster_sha256,key)
    directory = Path(root)/expected["file_sha256"]
    rec = watch.read(directory/"capture.json")
    if any(rec.get(k)!=v for k,v in expected.items()):
        raise ValueError("Captured identity or public roster differs")
    start=watch.read(directory/"started.json")
    if (any(start.get(k)!=v for k,v in expected.items()) or rec.get("started_sha256")!=hash_file(directory/"started.json")
            or start.get("publication",{}).get("commit")!=roster_commit
            or start.get("publication",{}).get("sha256")!=roster_sha256):
        raise ValueError("Wrong capture-attempt identity")
    if rec["status"]=="failed":
        if not rec.get("error"):
            raise ValueError("Incomplete failure receipt")
        return directory,rec
    if rec["status"]!="complete" or rec.get("runtime_sha256")!=DLL_LLAMA_SHA:
        raise ValueError("Incomplete native capture")
    if (rec.get("preflight_sha256") != hash_file(directory/"preflight.json")
            or hash_obj(rec.get("runtime_files_sha256",{}))!=DLL_SET_SHA):
        raise ValueError("Capture preflight or CPU runtime binding differs")
    preflight=watch.read(directory/"preflight.json")
    if (preflight.get("signature")!=expected["signature"] or preflight.get("status")!="compatible"
            or preflight.get("file_sha256")!=expected["file_sha256"]):
        raise ValueError("Numerical identity preflight differs")
    cases=expected_cases(expected["family"])
    if len(rec["documents"])!=len(cases):
        raise ValueError("Incomplete same-input corpus")
    for doc,spec in zip(rec["documents"],cases):
        if any(doc.get(k)!=v for k,v in spec.items()):
            raise ValueError("Registered input tokens, positions, order or case differ")
        f=directory/(spec["case"]+".npy")
        arr=np.load(f,allow_pickle=False,mmap_mode="r")
        if (doc["n_positions"]!=len(spec["positions0"]) or arr.shape!=(doc["n_positions"],V[expected["family"]])
                or arr.dtype.str!="<f4" or f.stat().st_size!=doc["bytes"] or hash_file(f)!=doc["sha256"]):
            raise ValueError("Candidate vocabulary or output bytes differ")
    return directory,rec


@contextmanager
def lease(directory):
    p = directory/"attempt.lock"
    with p.open("a+b") as fh:
        if fh.tell()==0:
            fh.write(b"0")
            fh.flush()
        fh.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(fh.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def native(event, model_path, dll, output, hist=None):
    import numpy as np
    import identity
    sys.path.insert(0,str(OLD))
    import capture_late
    fam=event["family"]
    before=model_path.stat()
    tick=time.perf_counter()
    runtime_files={f.name:hash_file(f) for f in sorted(dll.glob("*.dll"))
                   if f.name.casefold().startswith(("llama.","ggml","libomp"))}
    if hash_obj(runtime_files)!=DLL_SET_SHA:
        raise ValueError("Runtime DLLs differ from the pinned b13032 Windows CPU x64 release")
    meter(output,"authenticate_runtime_files",time.perf_counter()-tick,
          runtime_hash_input_bytes=sum((dll/name).stat().st_size for name in runtime_files))
    tick=time.perf_counter()
    fingerprint=identity.fingerprint(fam,model_path,event["sha256"],dll/"ggml-base.dll")
    meter(output,"authenticate_source_and_decode_active_tensors",time.perf_counter()-tick,
          full_gguf_hash_input_bytes=event["bytes"],full_gguf_bytes=event["bytes"])
    publication.write_new(output/"preflight.json",fingerprint)
    if (fingerprint.get("signature")!=event["signature"] or fingerprint["status"]!="compatible"
            or fingerprint["bytes"]!=event["bytes"] or fingerprint["file_type"]!=15):
        raise ValueError("GGUF does not match the enrolled numerical identity or quantization")
    tick=time.perf_counter()
    if hist is None or fam=="gpt2":
        rows=capture_late.inputs(fam)
    else:
        # Match chronological-release/archive.py's layout under a relocated capture workspace.
        original_root=capture_late.OLD
        try:
            capture_late.OLD=Path(hist).resolve().parent.parent/"q35-market"
            rows=capture_late.inputs(fam)
        finally:
            capture_late.OLD=original_root
    cases=expected_cases(fam)
    if len(rows)!=len(cases):
        raise ValueError("Unexpected corpus extent")
    meter(output,"bind_registered_causal_inputs",time.perf_counter()-tick)
    tick=time.perf_counter()
    rt=capture_late.Runtime(dll)
    t=time.perf_counter()
    model=capture_late.Model(rt,model_path,threads=4,context_size=max(len(ids) for _,ids,_ in rows),embeddings=False)
    meter(output,"initialize_cpu_backend_and_load_model",time.perf_counter()-tick)
    docs=[]
    try:
        if model.v < V[fam]:
            raise ValueError("Insufficient candidate vocabulary")
        for (case,ids,positions),spec in zip(rows,cases):
            if (case!=spec["case"] or positions!=spec["positions0"] or len(ids)!=spec["n_tokens"]
                    or hash_obj(ids)!=spec["token_ids_sha256"]):
                raise ValueError("Candidate is not seeing the registered source tokens")
            tick=time.perf_counter()
            z,_=model.decode(ids,[i+1 for i in positions])
            forward_seconds=time.perf_counter()-tick
            meter(output,"candidate_forward",forward_seconds,case=case,input_tokens=len(ids),output_rows=len(positions))
            record_start=time.perf_counter()
            if z.shape!=(len(positions),model.v) or z.dtype.str!="<f4" or not np.isfinite(z).all():
                raise ValueError("Invalid native logit row")
            f=output/(case+".npy")
            with f.open("xb") as handle:
                np.save(handle,z[:,:V[fam]],allow_pickle=False)
            doc=dict(spec,n_positions=len(positions),sha256=hash_file(f),bytes=f.stat().st_size,
                     seconds=time.perf_counter()-tick,forward_seconds=forward_seconds)
            publication.write_new(output/(case+".receipt.json"),doc)
            meter(output,"validate_save_and_hash_logits",time.perf_counter()-record_start,
                  case=case,output_file_bytes=f.stat().st_size)
            docs.append(doc)
    finally:
        model.close()
    after=model_path.stat()
    if (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)!=(before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns):
        raise ValueError("GGUF file identity changed during capture")
    return dict(documents=docs, runtime_sha256=runtime_files["llama.dll"],runtime_files_sha256=runtime_files,
                preflight_sha256=hash_file(output/"preflight.json"),native_seconds=time.perf_counter()-t)


def capture(root, roster, receipt, key, model, dll, historical_work=None, close_interrupted=False, acquisition_receipt=None):
    event=selected(roster,key)
    expected=header(roster,receipt["commit"],receipt["sha256"],key)
    directory=Path(root)/event["sha256"]
    acquired=acquisition(acquisition_receipt,event["sha256"])
    if close_interrupted:
        if not (directory/"started.json").is_file():
            raise ValueError("No started attempt; cannot label an unattempted event a failure")
    else:
        directory.mkdir(parents=True,exist_ok=True)
    with lease(directory):
        if (directory/"capture.json").exists():
            raise FileExistsError("Sealed success or failure; no retries or slot replacement")
        if not close_interrupted:
            if any(p.name!="attempt.lock" for p in directory.iterdir()):
                raise FileExistsError("Existing attempted capture; inspect before recording interruption")
            publication.write_new(directory/"started.json",dict(expected,publication=receipt,started_utc=utc(),
                                                                 external_acquisition=acquired))
        started=watch.read(directory/"started.json")
        if any(started.get(k)!=v for k,v in expected.items()):
            raise ValueError("Started capture belongs to a different roster or event")
        binding=dict(expected,started_sha256=hash_file(directory/"started.json"))
        if close_interrupted:
            publication.write_new(directory/"capture.json",dict(binding,status="failed",error="interrupted before completion",
                                                                 costs=costs(directory,started,None),finished_utc=utc()))
            return
        t=time.perf_counter()
        try:
            result=native(event,model,dll,directory,historical_work)
        except BaseException as exc:
            publication.write_new(directory/"capture.json",dict(binding,status="failed",error=type(exc).__name__+": "+str(exc),
                                                                costs=costs(directory,started,time.perf_counter()-t),
                                                                finished_utc=utc()))
            raise
        publication.write_new(directory/"capture.json",dict(binding,status="complete",finished_utc=utc(),
                                                             costs=costs(directory,started,time.perf_counter()-t),**result))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proxy")
    sub=p.add_subparsers(dest="action",required=True)
    for name in ("seal","reconcile","capture","close-interrupted"):
        s=sub.add_parser(name)
        if name!="seal":
            s.add_argument("--roster-commit",required=True)
            s.add_argument("--roster-path",default="records/roster.json")
        if name in ("seal","reconcile"):
            s.add_argument("--poll",type=Path,nargs="+",required=True)
            s.add_argument("--identities",type=Path,required=True)
            s.add_argument("--evidence",type=Path,required=True)
            s.add_argument("--source-dir",type=Path,required=True,help="archived provenance files named by SHA-256")
            s.add_argument("--out",type=Path,required=True)
        else:
            s.add_argument("--key",required=True)
            s.add_argument("--capture-root",type=Path,required=True)
            if name=="capture":
                s.add_argument("--gguf",type=Path,required=True)
                s.add_argument("--dll-dir",type=Path,required=True)
                s.add_argument("--historical-work",type=Path)
                s.add_argument("--acquisition-receipt",type=Path)
    args=p.parse_args()
    if args.action=="seal":
        m=read_inputs(args.poll,args.identities,args.evidence,args.source_dir)
        require_archived_polls(m["polls"])
        publication.write_new(args.out,build_roster(m,watch.read(HERE/"observation-000.json")))
        return
    roster,receipt=verified_public(args.roster_commit,args.roster_path,args.proxy)
    if args.action=="reconcile":
        m=read_inputs(args.poll,args.identities,args.evidence,args.source_dir)
        require_archived_polls(m["polls"])
        outcome=reconcile(roster,m,watch.read(HERE/"observation-000.json"))
        publication.write_new(args.out,dict(outcome,roster_commit=receipt["commit"],roster_sha256=receipt["sha256"]))
    else:
        if args.action=="capture" and (not args.gguf.is_file() or not args.dll_dir.is_dir()):
            raise FileNotFoundError("Acquire the local GGUF and CPU runtime before starting this slot")
        capture(args.capture_root,roster,receipt,args.key,getattr(args,"gguf",None),
                getattr(args,"dll_dir",None),getattr(args,"historical_work",None),args.action=="close-interrupted",
                getattr(args,"acquisition_receipt",None))


if __name__=="__main__":
    main()
