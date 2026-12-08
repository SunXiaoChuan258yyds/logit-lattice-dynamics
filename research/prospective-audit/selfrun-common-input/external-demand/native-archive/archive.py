"""Stream a native llama-perplexity logits file into a checked archive or restore one."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import zlib

import numpy as np

if not getattr(globals().get("__loader__"), "archive", None):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cross-evaluator"))
from codec import pack as pack_row, retained

PREFIX = b"NKARCH1\0"
END = b"NKEND01\0"
NATIVE = struct.Struct("<8sIii")
MODES = {"effective": b"E", "lossless": b"L"}
TRAILER = len(END) + 3*32


def take(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Unexpected end of file")
    return data


@dataclass(frozen=True)
class Layout:
    context: int
    vocab: int
    chunks: int

    @property
    def table_size(self):
        return self.context * self.chunks * 4

    @property
    def positions(self):
        return self.context - self.context//2 - 1

    @property
    def row_size(self):
        return 8 + 2*(self.vocab + self.vocab%2)

    @property
    def rows(self):
        return self.positions * self.chunks

    @property
    def native_size(self):
        return NATIVE.size + self.table_size + self.rows*self.row_size


def layout(header):
    magic, ctx, vocab, chunks = NATIVE.unpack(header)
    if magic != b"_logits_" or ctx < 1 or vocab < 1 or chunks < 0:
        raise ValueError("Invalid little-endian native dimensions or signature")
    dims = Layout(ctx, vocab, chunks)
    if dims.row_size + 1 > 0xffffffff:
        raise ValueError("Row exceeds the archive's uint32 packet length")
    return dims


@contextmanager
def atomic_output(source, destination):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or (destination.exists() and source.samefile(destination)):
        raise ValueError("Input and output must be distinct files")
    tmp = tempfile.NamedTemporaryFile("w+b", prefix="."+destination.name+".",suffix=".part",
                                      dir=destination.parent, delete=False)
    try:
        with tmp:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name,destination)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def transfer_table(src, dst, dims, hashes):
    remaining = dims.table_size
    while remaining:
        block = take(src,min(remaining,1<<20))
        ids = np.frombuffer(block,"<i4")
        if np.any(ids<0) or np.any(ids>=dims.vocab):
            raise ValueError("Token table contains an out-of-vocabulary ID")
        for h in hashes:
            h.update(block)
        dst.write(block)
        remaining -= len(block)


def targets_from_saved_table(dst, dims):
    # Pack scores against the exact token table already written to the archive.
    # Group random reads so that even large contexts do not retain the full table.
    table_start = len(PREFIX) + 1 + NATIVE.size
    for chunk in range(dims.chunks):
        first = chunk*dims.context + dims.context//2 + 1
        for offset in range(0,dims.positions,16384):
            count = min(16384,dims.positions-offset)
            end = dst.tell()
            dst.seek(table_start+4*(first+offset))
            block = take(dst,4*count)
            dst.seek(end)
            for (token,) in struct.iter_unpack("<i",block):
                yield token


def decode_packet(body, vocab):
    # Packet encoder and tag meanings are shared with the measured cross-evaluator.
    # Bound inflation before shaping any arrays; reject trailing or incomplete streams.
    mode, header, data = body[0], body[1:9], body[9:]
    padded = vocab + vocab%2
    width, bitmap_size = 2*padded, (padded+7)//8
    if mode > 3:
        raise ValueError("Unknown row encoding")
    if mode:
        decoder = zlib.decompressobj()
        data = decoder.decompress(data, width + (bitmap_size if mode==3 else 0) + 1)
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("Invalid or oversized row compression stream")
    if mode == 3:
        if len(data)<bitmap_size:
            raise ValueError("Incomplete row bitmap")
        bits=np.unpackbits(np.frombuffer(data[:bitmap_size],dtype="u1"),bitorder="little")
        if bits[padded:].any():
            raise ValueError("Out-of-range bitmap coordinates")
        mask = bits[:padded].astype(bool)
        count = int(mask.sum())
        if len(data) != bitmap_size+2*count:
            raise ValueError("Bitmap and word count differ")
        words = np.zeros(padded,dtype="<u2")
        lanes=np.frombuffer(data[bitmap_size:],dtype="u1").reshape(2,count)
        words[mask] = lanes.T.copy().view("<u2").ravel()
        data = words.tobytes()
    elif mode == 2 and len(data)==width:
        data = np.frombuffer(data,dtype="u1").reshape(2,padded).T.tobytes()
    if len(data)!=width:
        raise ValueError("Invalid decoded row width")
    return header+data


def stats(mode, dims, original, restored, archive, archive_size):
    return dict(mode=mode,context=dims.context,vocabulary=dims.vocab,chunks=dims.chunks,rows=dims.rows,
                native_bytes=dims.native_size,archive_bytes=archive_size,native_sha256=original.hex(),
                restored_sha256=restored.hex(),archive_sha256=archive.hexdigest())


def pack(source, destination, mode="effective"):
    prefix = PREFIX + MODES[mode]
    original, restored, archive = (hashlib.sha256() for _ in range(3))
    with open(source,"rb") as src, atomic_output(source,destination) as dst:
        header = take(src,NATIVE.size)
        dims = layout(header)
        if dims.native_size != os.fstat(src.fileno()).st_size:
            raise ValueError("Native byte count disagrees with declared layout")
        original.update(header)
        restored.update(header)
        archive.update(prefix+header)
        dst.write(prefix+header)
        transfer_table(src,dst,dims,(original,restored,archive))
        for token in targets_from_saved_table(dst,dims):
            row = take(src,dims.row_size)
            original.update(row)
            if mode == "effective":
                row,_ = retained(row,token,dims.vocab)
            restored.update(row)
            packet = pack_row(row)
            dst.write(packet)
            archive.update(packet)
        if src.read(1):
            raise ValueError("Trailing native data")
        footer = END + original.digest() + restored.digest()
        archive.update(footer)
        checksum = archive.digest()
        dst.write(footer+checksum)
        archive.update(checksum)
        return stats(mode,dims,original.digest(),restored.digest(),archive,dst.tell())


def restore(source, destination):
    archive, restored = hashlib.sha256(), hashlib.sha256()
    with open(source,"rb") as src, atomic_output(source,destination) as dst:
        prefix = take(src,len(PREFIX)+1)
        if prefix[:-1]!=PREFIX or prefix[-1:] not in MODES.values():
            raise ValueError("Invalid archive signature or transform")
        mode = next(name for name, code in MODES.items() if code==prefix[-1:])
        header = take(src,NATIVE.size)
        dims = layout(header)
        size = os.fstat(src.fileno()).st_size
        if size < len(prefix)+NATIVE.size+dims.table_size+13*dims.rows+TRAILER:
            raise ValueError("Archive is too short for declared dimensions")
        archive.update(prefix+header)
        restored.update(header)
        dst.write(header)
        transfer_table(src,dst,dims,(archive,restored))
        for _ in range(dims.rows):
            length = take(src,4)
            n, = struct.unpack("<I",length)
            if not 9 <= n <= 1 + dims.row_size or n+TRAILER > size-src.tell():
                raise ValueError("Invalid archive packet length")
            body = take(src,n)
            row = decode_packet(body,dims.vocab)
            archive.update(length)
            archive.update(body)
            restored.update(row)
            dst.write(row)
        footer = take(src,len(END)+64)
        if footer[:len(END)]!=END:
            raise ValueError("Invalid archive trailer")
        original_hash, restored_hash = footer[-64:-32], footer[-32:]
        archive.update(footer)
        checksum = take(src,32)
        if archive.digest()!=checksum or src.read(1):
            raise ValueError("Archive checksum or length mismatch")
        if restored.digest()!=restored_hash or (mode=="lossless" and restored_hash!=original_hash):
            raise ValueError("Restored native checksum mismatch")
        archive.update(checksum)
        return stats(mode,dims,original_hash,restored_hash,archive,size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version",action="version",version="native-archive 1.1 (NKARCH1)")
    subs = parser.add_subparsers(dest="command",required=True)
    packer = subs.add_parser("pack",help="compress a native file, preserving scores by default")
    packer.add_argument("--mode",choices=tuple(MODES),default="effective")
    for p in (packer,subs.add_parser("restore",help="rebuild a CLI-ready native file")):
        p.add_argument("input",type=Path)
        p.add_argument("output",type=Path)
    args = parser.parse_args()
    try:
        result = pack(args.input,args.output,args.mode) if args.command=="pack" else restore(args.input,args.output)
    except (ValueError,OSError,zlib.error) as exc:
        parser.exit(1,str(exc)+"\n")
    print(json.dumps(result,sort_keys=True))
