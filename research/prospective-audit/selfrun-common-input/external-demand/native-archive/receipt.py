"""Compare every published score line, retaining each invocation's original log bytes."""
import argparse
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import re
import struct
import zipfile

from fixture import HERE, ROOT, RAW
from archive import PREFIX, NATIVE, take

NUMBER = re.compile(r"(?<!\w)[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
STAMP = re.compile(r"^\d+(?:\.\d+){3}\s+[A-Z]\s?")
SOURCE_HASH = "393eebf0974352aa5906aaef5051d1350090492b9102c60c1ce75b1aec65bd24"


def sha(x):
    return hashlib.sha256(x).hexdigest()


def file_sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""):
            h.update(block)
    return h.hexdigest()


def verify_row_streams(work,frames):
    recorded=json.loads((HERE.parent/"cross-evaluator/encoded.json").read_bytes())
    expected={r["position"]:r for r in recorded["selected_rows"] if r["chunk"]==147}
    group,=[r for r in recorded["groups"] if r["frame"]=="full" and r["chunk"]==147]
    for mode,field in (("lossless","native"),("effective","effective")):
        with (work/(mode+".nka")).open("rb") as src:
            src.seek(len(PREFIX)+1+NATIVE.size+768*4)
            for j in range(384,767):
                size=take(src,4)
                row=size+take(src,struct.unpack("<I",size)[0])
                assert sha(row)==expected[j][("lossless" if mode=="lossless" else mode)+"_sha256"]
        assert frames[mode]["archive_bytes"] == group[field+"_bytes"]-group["header_bytes"]+3092+113


def expected_labels(source):
    text = source[source.index('LOG("====== Perplexity statistics'):source.index("// satisfies -Wmissing-declarations")]
    labels = re.findall(r'^\s*LOG\("([^"\n]*?):\s*%',text,flags=re.M)
    return [" ".join(x.replace("%%","%").split()) for x in labels]


def metric_rows(data, labels):
    lines = [STAMP.sub("",s) for s in data.decode("utf8").splitlines()]
    index = next(i for i,s in enumerate(lines) if "====== Perplexity statistics ======" in s)
    progress = [s for s in lines[:index] if re.match(r"^\s*1\s+[+-]?\d+\.\d+",s)]
    if len(progress)!=1:
        raise ValueError("Expected one numeric chunk row")
    rows = [("Chunk 1",progress[0])]
    for line in lines[index+1:]:
        if ":" not in line:
            continue
        raw_label, value = line.split(":",1)
        label = " ".join(raw_label.split())
        rows.append((label,value))
        if label=="Same top p":
            break
    if [label for label,_ in rows[1:]] != labels:
        raise ValueError(f"Mismatch with metric list from pinned CLI source: {rows}")
    return rows


def compare(left,right):
    metrics = []
    for (k,v),(k2,v2) in zip(left,right):
        if k!=k2:
            raise ValueError("Metric order changed")
        a,b = NUMBER.findall(v),NUMBER.findall(v2)
        if not a or len(a)!=len(b) or (k=="Chunk 1" and len(a)!=11):
            raise ValueError(f"Unexpected numeric columns for {k}")
        units=[]
        for a1,b1 in zip(a,b):
            aa,bb=Decimal(a1),Decimal(b1)
            unit=Decimal(1).scaleb(min(aa.as_tuple().exponent,bb.as_tuple().exponent))
            units.append(str((bb-aa)/unit))
        metrics.append(dict(metric=k,original=v,restored=v2,values_identical=a==b,
                            printed_last_place_delta=units))
    return metrics


def main(work):
    source=(ROOT.parent/"native-cache/upstream-perplexity.cpp").read_bytes()
    assert sha(source)==SOURCE_HASH
    labels=expected_labels(source.decode("utf8"))
    logs,allrows,commands={},{},{}
    for name in ("chunk147","restored"):
        b=(work/(name+".cli.log")).read_bytes()
        invocation=json.loads((work/(name+".invocation.json")).read_bytes())
        if invocation["returncode"] != 0:
            raise RuntimeError(f"Incomplete released CLI run: {name}")
        allrows[name]=metric_rows(b,labels)
        logs[name] = dict(bytes=len(b),sha256=sha(b))
        (HERE/(name+".cli.log.gz")).write_bytes(gzip.compress(b,mtime=0))
        commands[name]=invocation
    metrics=compare(allrows["chunk147"],allrows["restored"])
    frames=json.loads((work/"roundtrip.json").read_bytes())
    verify_row_streams(work,frames)
    model=json.loads((RAW/"weight-receipts/target.json").read_bytes())
    assert model["full_sha_verified"] and model["object"]["sha256"] in " ".join(commands["chunk147"]["args"])
    bindir=ROOT.parent/"native-cache/bin"
    binary_names=("llama-perplexity.exe","llama-perplexity-impl.dll","llama.dll","llama-common.dll","ggml.dll",
                  "ggml-base.dll","ggml-cpu-alderlake.dll","libomp.dll")
    archive=json.loads((ROOT.parent/"native-cache/b13032-release.json").read_bytes())
    asset,=[a for a in archive["assets"] if a["name"]=="llama-b13032-bin-win-cpu-x64.zip"]
    release_zip=ROOT.parent/"native-cache/llama-win.zip"
    assert "sha256:"+file_sha(release_zip)==asset["digest"]
    binaries={n:sha((bindir/n).read_bytes()) for n in binary_names}
    with zipfile.ZipFile(release_zip) as z:
        for name,digest in binaries.items():
            member,=[p for p in z.namelist() if Path(p).name==name]
            assert sha(z.read(member))==digest
    weight_hash=model["object"]["sha256"]
    assert file_sha(RAW/"weights"/(weight_hash+".gguf"))==weight_hash
    library=dict(release=archive["html_url"],asset=asset["browser_download_url"],asset_digest=asset["digest"],
                 installed_files_match_release_zip=True,local_binary_sha256=binaries)
    report=dict(chunk_zero_based=147,positions=[384,766],model=model["object"],
                native_archive_source_sha256=json.loads((HERE.parent/"cross-evaluator/ranges.json").read_bytes())["native_hub_sha256"],
                scorer_source_sha256=SOURCE_HASH,library=library,commands=commands,logs=logs,framing=frames,metrics=metrics,
                source_model_sha256_checked=True,independently_preexisting_row_packet_hashes_checked_per_mode=383,
                printed_rows=len(metrics),printed_numeric_fields=sum(len(x["printed_last_place_delta"]) for x in metrics),
                identical_numeric_rows=sum(x["values_identical"] for x in metrics),
                max_printed_last_place_delta=str(max(abs(Decimal(y)) for x in metrics for y in x["printed_last_place_delta"])))
    manifest=json.loads((HERE.parent/"cross-evaluator/ranges.json").read_bytes())
    with (work/"chunk147.native").open("rb") as f:
        hdr=take(f,NATIVE.size)
        assert NATIVE.unpack(hdr)==(b"_logits_",768,248320,1)
        tokens=take(f,768*4)
    report["source_chunk"]=dict(parent_header_sha256=manifest["header_sha256"],native_header_and_table_bytes=3092,
                                token_ids=768,token_table_sha256=sha(tokens),
                                verified_ranges=sum(s["chunk"]==147 for s in manifest["segments"]))
    report["score_lines_identical_after_log_metadata"]=allrows["chunk147"]==allrows["restored"]
    (HERE/"cli-check.json").write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+"\n").encode())
    print(report["printed_rows"],report["identical_numeric_rows"],report["max_printed_last_place_delta"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT.parent/"native-archive-validation")
    main(p.parse_args().work)
