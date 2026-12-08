"""Extract the complete pinned public chunk as a self-contained native CLI input."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from archive import atomic_output

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RAW = ROOT.parent / "public-bpw-replay"


def extract(output):
    manifest = json.loads((HERE.parent / "cross-evaluator" / "ranges.json").read_bytes())
    chunk = manifest["entire_chunk"]
    header = (RAW / "header.bin").read_bytes()
    assert hashlib.sha256(header).hexdigest() == manifest["header_sha256"]
    magic, ctx, vocab, chunks = struct.unpack_from("<8sIii", header)
    assert (magic, ctx, vocab, chunks, chunk) == (b"_logits_", 768, 248320, 386, 147)
    assert len(header) == 20 + chunks * ctx * 4
    tokens = header[20 + chunk*ctx*4:20 + (chunk+1)*ctx*4]
    segments = sorted((s for s in manifest["segments"] if s["chunk"] == chunk),key=lambda s:s["first"])
    header_one = struct.pack("<8sIii", magic, ctx, vocab, 1) + tokens
    output.parent.mkdir(parents=True,exist_ok=True)
    h = hashlib.sha256()
    pos = ctx//2
    with atomic_output(RAW/"header.bin",output) as stream:
        stream.write(header_one)
        h.update(header_one)
        for s in segments:
            assert s["first"] == pos and s["stop"] > pos
            data = (RAW / "ranges" / s["file"]).read_bytes()
            assert len(data) == (s["stop"]-pos)*manifest["row_bytes"] == s["bytes"]
            assert hashlib.sha256(data).hexdigest() == s["sha256"]
            h.update(data)
            stream.write(data)
            pos = s["stop"]
        assert pos == ctx-1
    print(json.dumps(dict(file=output.name,chunk=chunk,rows=pos-ctx//2,bytes=output.stat().st_size,
                          sha256=h.hexdigest(),tokens_sha256=hashlib.sha256(tokens).hexdigest(),
                          parent_hub_sha256=manifest["native_hub_sha256"],segments=len(segments))),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    extract(parser.parse_args().output)
