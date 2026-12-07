"""Read-only offline accounting for historical GGUF identities. No model files or network needed."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "chronological-release"
FAMILIES = ("gpt2", "qwen")
DLL_SHA = "4bcf3a1870432aba5b2f40c9f159b038eb605eefd7aede48e3a37dfe0a88f595"
# These Git blobs were published at d3e26c0bf6321965628a3dc0c6f52028d2f91a0a.
BLOBS = {"baseline.json": "14a4092b0ee1ced6a8d1a66eb791255749ada28e",
         "budgets.json": "b81975e907f6900edd33bb49762bf3fb45fa3cc1",
         "known-identities.json": "75fa306257bd29afadfb114dddc0e8ae12b498e9",
         "identity.py": "154247961289f56a4878f0ad89b10a199ce35ebb"}


def nonduplicate(pairs):
    obj = {}
    for k,v in pairs:
        if k in obj:
            raise ValueError("Duplicate JSON field: " + k)
        obj[k] = v
    return obj


def parse(raw):
    return json.loads(raw, object_pairs_hook=nonduplicate)


def gitblob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()


def sha256(value):
    return isinstance(value,str) and re.fullmatch(r"[a-f0-9]{64}",value) is not None


def load_inventory():
    pinned = {}
    for name, expected in BLOBS.items():
        raw = (HERE/name).read_bytes().replace(b"\r\n", b"\n")
        if gitblob(raw) != expected:
            raise ValueError("Frozen registration blob differs: " + name)
        if name.endswith(".json"):
            pinned[name] = parse(raw)
    base = pinned["baseline.json"]
    known = pinned["known-identities.json"]["by_file_sha256"]
    budgets = pinned["budgets.json"]["families"]
    raw = (OLD/"sources.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=base["teacher_archive_sources_sha256"]:
        raise ValueError("Original checkpoint sources differ from the registration")
    original = parse(raw)["candidates"]
    market = parse((HERE.parents[2]/"experiments/market_sources.json").read_bytes())["models"]
    earlier = {}
    signatures = base["earlier_full_tensor_signatures"]
    original_shas = set()
    for fam, rows in original.items():
        for name, row in rows.items():
            key = row["sha256"]
            earlier[key]=(fam,row["bytes"],row["repo"],row["first_commit"],row["path"])
            alias=fam+"-"+name
            if alias in signatures:
                original_shas.add(key)
                if known.get(key,{}).get("full_named_bytes_sha256")!=signatures[alias]:
                    raise ValueError("Frozen whole named-tensor identity differs: "+name)
    if len(known)!=10 or original_shas!=set(known):
        raise ValueError("Frozen historical controls do not exactly cover the original ten")
    for repo,rev,path,size,key in market.values():
        if key in earlier and earlier[key][:2]!=("qwen",size):
            raise ValueError("Conflicting size or family in original records")
        earlier.setdefault(key,("qwen",size,repo,rev,path))

    entries = {}
    def add(family, size, key, alias, in_snapshot):
        if family not in FAMILIES or type(size) is not int or size<=0 or not sha256(key):
            raise ValueError("Bad frozen inventory object")
        item = entries.setdefault(key, dict(family=family,bytes=size,sources=set(),in_snapshot=False))
        if item["family"]!=family or item["bytes"]!=size:
            raise ValueError("Repeated object has a conflicting family or byte count")
        item["sources"].add(alias)
        item["in_snapshot"] |= in_snapshot

    listing_counts = {}
    for family, group in base["families"].items():
        count = 0
        for repo,row in group["repos"].items():
            for f in row["files"]:
                count += 1
                if f["sha256"]:
                    add(family,f["bytes"],f["sha256"],(repo,row["head"],f["path"]),True)
        listing_counts[family] = count
    for key, row in base["earlier_known_file_objects"].items():
        fam,size,_,_,_ = earlier[key]
        if fam!=row["family"]:
            raise ValueError("Earlier checkpoint attribution differs")
        add(fam,size,key,(row["source"],row["revision"],row["path"]),False)
    for fam,n,v in (("gpt2",8,50257),("qwen",168,248070)):
        b = budgets[fam]
        if ((b["n"],b["v"])!=(n,v) or b["qeval128_bytes"]!=1540*n or
                b["qeval128_sha256"]!=base["teacher_packets"]["packets/"+fam+"/all/qeval.bin"]):
            raise ValueError("Registered checkpoint frame or byte budget differs")
    return entries,known,listing_counts


def validate_receipt(key, item, r, additional):
    if (r["file_sha256"]!=key or r["family"]!=item["family"] or type(r["bytes"]) is not int
            or r["bytes"]!=item["bytes"] or r["decoder_dll_sha256"]!=DLL_SHA
            or not sha256(r["full_named_bytes_sha256"])):
        raise ValueError("Wrong file, checkpoint, byte count, decoder, or tensor bytes: "+key)
    if additional:
        origin=r["historical_source"]
        if (origin["repo"],origin["revision"],origin["path"]) not in item["sources"]:
            raise ValueError("Unregistered historical object source: "+key)
    typ = r["file_type"]
    if typ is not None and (type(typ) is not int or typ < 0):
        raise ValueError("Malformed GGUF general.file_type: "+key)
    if r["status"]=="incompatible":
        if not isinstance(r.get("reason"),str) or not r["reason"].strip() or r.get("signature") is not None:
            raise ValueError("Malformed incompatible checkpoint receipt: "+key)
        return "incompatible_checkpoint"
    if r["status"]!="compatible" or not sha256(r.get("signature")) or type(r.get("active_tensor_count")) is not int or r["active_tensor_count"]<=0:
        raise ValueError("Malformed compatible checkpoint receipt: "+key)
    return "eligible" if typ==15 else "incompatible_preset"


def summarize(entries,known,listing_counts,directory,allow_incomplete=False):
    if not directory.is_dir():
        raise ValueError("Historical identity receipt directory is absent: "+str(directory))
    receipts=dict(known)
    receipt_hashes={}
    # The producer creates final .json names atomically. Snapshot only those names once.
    for p in sorted(directory.glob("*.json")):
        key=p.stem
        if p.is_symlink() or not p.is_file() or not sha256(key) or key not in entries or key in receipts:
            raise ValueError("Unexpected, duplicated, or frozen-control receipt in acquisition directory: "+p.name)
        raw=p.read_bytes()
        receipts[key]=parse(raw)
        receipt_hashes[key]=hashlib.sha256(raw).hexdigest()
    if set(known)-entries.keys():
        raise ValueError("Original receipt not in historical inventory")
    families={}
    all_missing=0
    for family in FAMILIES:
        objects=sorted(k for k,v in entries.items() if v["family"]==family)
        missing=[k for k in objects if k not in receipts]
        all_missing+=len(missing)
        groups=defaultdict(list)
        excluded={}
        for k in objects:
            if k in receipts:
                state=validate_receipt(k,entries[k],receipts[k],k not in known)
                if state=="eligible":
                    groups[receipts[k]["signature"]].append(k)
                else:
                    excluded[k]={"class":state,"file_type":receipts[k]["file_type"],"reason":receipts[k].get("reason")}
        baseline_sigs={s for s,ks in groups.items() if any(k in known for k in ks)}
        valid=sum(map(len,groups.values()))
        families[family]=dict(snapshot_listings=listing_counts[family],
            snapshot_distinct_files=sum(entries[k]["in_snapshot"] for k in objects),
            earlier_only_files=sum(not entries[k]["in_snapshot"] for k in objects),
            expected_distinct_files=len(objects),frozen_files=sum(k in known for k in objects),
            new_receipts=sum(k in receipt_hashes for k in objects),missing=len(missing),missing_file_sha256=missing,
            eligible_q4_k_m_files=valid, distinct_effective_signatures=len(groups),
            distinct_frozen_signatures=len(baseline_sigs),
            distinct_signatures_beyond_frozen=len(groups)-len(baseline_sigs),
            duplicate_files_after_first_per_signature=valid-len(groups),
            duplicate_groups={s:ks for s,ks in sorted(groups.items()) if len(ks)>1},
            incompatible=len(excluded),incompatible_objects=excluded)
    result=dict(scope="pre-activation historical identities only",status="incomplete" if all_missing else "complete",
                expected_distinct_files=len(entries),frozen_files=len(known),new_receipts=len(receipt_hashes),
                missing=all_missing,prospective_events=0,families=families,new_receipts_sha256=receipt_hashes)
    if all_missing and not allow_incomplete:
        raise ValueError(f"{all_missing} of {len(entries)} historical identity receipts still missing; use --allow-incomplete to inspect")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipts",type=Path,default=HERE/"historical-identities")
    p.add_argument("--allow-incomplete",action="store_true")
    p.add_argument("--counts-only",action="store_true",help="print counts after the same full receipt checks")
    args=p.parse_args()
    try:
        result=summarize(*load_inventory(),args.receipts,args.allow_incomplete)
    except (OSError,KeyError,ValueError,TypeError) as exc:
        p.exit(1,"Identity audit failed: "+str(exc)+"\n")
    if args.counts_only:
        result.pop("new_receipts_sha256")
        for row in result["families"].values():
            for key in ("missing_file_sha256","duplicate_groups","incompatible_objects"):
                row.pop(key)
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
