"""Write a teacher-only QCERT001 message from a native llama-perplexity logits file."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

from wire import MAGIC, Q, HEADER, np
from writer import frame, levels, packet
from runtime import kernel, oracle

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "native-archive"))
from archive import NATIVE, layout, take


def encode(source, destination, expected_sha=None):
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new destination or reuse the existing message: {destination}")
    source_hash = hashlib.sha256()
    output_hash = hashlib.sha256()
    frame_offsets = []
    endpoint = None
    temporary = None
    try:
        with source.open("rb") as src, tempfile.NamedTemporaryFile(
                "w+b", dir=destination.parent, prefix=".qcert-", delete=False) as dst:
            temporary = Path(dst.name)
            header = take(src, NATIVE.size)
            dims = layout(header)
            if not dims.rows or dims.native_size != os.fstat(src.fileno()).st_size:
                raise ValueError("Empty or inconsistent native file")
            source_hash.update(header)
            for _ in range(dims.chunks):
                tokens = take(src, 4*dims.context)
                ids = np.frombuffer(tokens, "<i4")
                if np.any(ids < 0) or np.any(ids >= dims.vocab):
                    raise ValueError("Invalid token table")
                source_hash.update(tokens)
            row_start = src.tell()
            dst.write(HEADER.pack(MAGIC, 0, Q, dims.chunks))
            with kernel() as (weights, _, backend):
                for chunk in range(dims.chunks):
                    first = dims.context // 2
                    src.seek(NATIVE.size + 4*(dims.context*chunk + first + 1))
                    targets = np.frombuffer(take(src, 4*dims.positions), "<i4")
                    positions = range(first, first + dims.positions)
                    frame_offsets.append(dst.tell() + struct.calcsize("<4sIII"))
                    dst.write(frame(chunk, positions, targets, "0"*64, dims.vocab))
                    src.seek(row_start + chunk*dims.positions*dims.row_size)
                    for _ in positions:
                        raw = take(src, dims.row_size)
                        source_hash.update(raw)
                        _, logs, active = oracle.subset(raw, dims.vocab)
                        ids, _, mass, base, residue = levels(weights(raw, dims.vocab))
                        if not np.array_equal(ids, active):
                            raise ValueError("Active decoded IDs disagree with the pinned exponential loop")
                        if len(active):
                            row_max = float(logs[active].max())
                            endpoint = row_max if endpoint is None else max(endpoint, row_max)
                        # Q*weight has a 40-bit fractional part on the declared lattice.
                        draws = np.frombuffer(os.urandom(8*len(ids)), "<u8") >> 24
                        dst.write(packet(mass, ids, base + (draws < residue), v=dims.vocab))
            if src.read(1):
                raise ValueError("Unexpected trailing native bytes")
            digest = source_hash.digest()
            if expected_sha and digest.hex() != expected_sha.lower():
                raise ValueError("Source SHA-256 did not match")
            end = dst.tell()
            for offset in frame_offsets:
                dst.seek(offset)
                dst.write(digest)
            dst.seek(end)
            dst.write(struct.pack("<f", 0.0 if endpoint is None else endpoint))
            dst.seek(0)
            for block in iter(lambda: dst.read(1 << 20), b""):
                output_hash.update(block)
            footer = output_hash.digest()
            dst.write(footer)
            output_hash.update(footer)
            dst.flush()
            os.fsync(dst.fileno())
            length = dst.tell()
        # Publish atomically without replacing a prior draw even with concurrent writers.
        os.link(temporary, destination)
        return {"source_bytes": dims.native_size, "source_sha256": digest.hex(),
                "bytes": length, "sha256": output_hash.hexdigest(), "rows": dims.rows,
                "vocabulary": dims.vocab, "Q": Q, "random_source": "os.urandom",
                "scorer_source_sha256": backend["upstream_sha256"], "ucrt_sha256": backend["ucrt_sha256"]}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--source-sha256")
    args = cli.parse_args()
    print(json.dumps(encode(args.source, args.destination, args.source_sha256), indent=2))
