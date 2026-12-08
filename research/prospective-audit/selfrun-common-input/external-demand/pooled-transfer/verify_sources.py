"""Reconstitute all local range payloads without the downloader; bind the three per-row ledgers to the public tokens."""
from pathlib import Path
from hashlib import sha256
import gzip
import json
import struct
import zlib

HERE=Path(__file__).resolve().parent
def sha(x):return sha256(x).hexdigest()
def load(path):return json.loads(path.read_bytes())

def run(header):
    s=load(HERE/"source.json");p=load(HERE/"sample.json")
    original_header=header.read_bytes()
    assert sha(original_header)==p["header_sha256"] and len(original_header)==1185812
    targets={};primary=sha256();coded_hash=sha256();physical=0;native_bytes=0
    for r in s["segments"]:
        storage=(HERE/"raw/segments"/r["file"]).read_bytes()
        assert len(storage)==r["compressed_bytes"] and sha(storage)==r["compressed_sha256"]
        unwrapped=zlib.decompress(memoryview(storage)[1:])
        if storage[0]==ord("N"):literal=unwrapped
        elif storage[0]==ord("P"):
            first,second=unwrapped[:len(unwrapped)//2],unwrapped[len(unwrapped)//2:]
            reconstructed=bytearray(len(unwrapped));reconstructed[0::2]=first;reconstructed[1::2]=second
            literal=bytes(reconstructed)
        else:raise ValueError("Unrecognized storage transform")
        assert len(literal)==4*496648 and sha(literal)==r["native_sha256"]
        primary.update(literal);coded_hash.update(storage);physical+=len(storage);native_bytes+=len(literal)
        c=r["chunk"]
        for j in range(r["first"],r["first"]+4):targets[c,j]=struct.unpack_from("<i",original_header,20+4*(c*768+j+1))[0]
    checked={}
    for name in p["candidates"]:
        m=load(HERE/(name+".json"));z=(HERE/m["ledger"]).read_bytes()
        assert sha(z)==m["ledger_sha256"]
        raw=gzip.decompress(z);assert sha(raw)==m["uncompressed_sha256"]
        groups=json.loads(raw)
        model_checks={(b["chunk"],r["position"]):r["target"] for b in groups for r in b["positions"]}
        assert model_checks==targets
        checked[name]=dict(score_compressed_sha256=sha(z),all_token_targets=len(model_checks),
                           independently_verified_native_fields=sum(b["independent_scalar_checks"] for b in groups),
                           previous_full_vector_hashes=m["old_pilot"]["full_vector_hash_comparisons"])
    print(json.dumps(dict(source_oid=p["teacher"]["sha256"],source_receipt_sha256=sha((HERE/"source.json").read_bytes()),
            verified_native_segments=len(s["segments"]),verified_rows=len(targets),verified_native_bytes=native_bytes,
            verified_retained_bytes=physical,concatenated_native_sha256=primary.hexdigest(),concatenated_retained_sha256=coded_hash.hexdigest(),
            order="source.json segments in registered draw and position order",three_candidates=checked),indent=2))
if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]))
