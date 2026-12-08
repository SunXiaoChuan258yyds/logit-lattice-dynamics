"""The three matched-budget wire formats and their offset-only readers."""
import ctypes
import hashlib
import math
import os
from pathlib import Path
import struct
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

STUDY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY / "census/native-header-control"))
import reader
from reader import bitmap, header_mass, header_radius, np, outward, r, tables
from mixed_record import feasible, point_weights
from qeval_bounds import physical, prepare_pair
sys.path.insert(0, str(Path(__file__).resolve().parent))

KINDS = ("pure", "mixed", "native")


def rounding():
    crt = ctypes.CDLL("ucrtbase.dll")
    crt._controlfp.argtypes = [ctypes.c_uint, ctypes.c_uint]
    crt._controlfp.restype = ctypes.c_uint
    r.require(crt._controlfp(0, 0) == 0x8001f and crt.fegetround() == 0,
              "Wrong rounding mode for the native producer")


def admitted(provenance):
    return all(provenance.get(k) == value for k, value in reader.CONTRACT.items())


def write_packet(folder, kind, doc, teacher, v, rowsha, runtime, emit):
    """Write exactly one requested format from dense teacher logits."""
    n = len(teacher)
    path = folder / (doc + "." + kind)
    if kind == "native":
        return r.output_native(path, [emit(row) for row in teacher], v, rowsha, doc)
    torch, api = runtime
    k, _, stride = bitmap.shape(v, kind)
    out = bytearray(bitmap.header(kind, doc, n, v, rowsha))
    for row in teacher:
        head = api["topk_of"](torch.from_numpy(row.copy()).log_softmax(-1), k)
        ids = head.ids.numpy()
        if kind == "mixed":
            words = emit(row)
            out.extend(words[:4].tobytes())
            out.extend(r.pack4((words[4:4+v] >> 12).astype("u1")))
        else:
            out.extend(head.tail.numpy().astype("<f4").tobytes())
        mask = np.zeros(v, dtype="u1")
        mask[ids] = 1
        out.extend(np.packbits(mask, bitorder="little").tobytes())
        out.extend(head.logprobs.numpy()[np.argsort(ids)].astype("<f4").tobytes())
    r.require(len(out) == r.WIRE.size + n * stride, "Invalid bitmap length")
    with path.open("xb") as stream:
        stream.write(out)
    return dict(k=k, bytes=len(out), sha256=hashlib.sha256(out).hexdigest())


def receipt_size(kind, receipt):
    return (receipt["8"] if kind == "native" else receipt)["bytes"]


def read_packet(folder, kind, doc, n, v, rowsha, receipt):
    if kind == "native":
        bits, heads, codes = list(r.native_rows(folder, doc, n, v, rowsha, receipt))[-1]
        r.require(bits == 8, "Wrong native precision")
        return [(float(h[0]), float(h[1]), c, None) for h, c in zip(heads, codes, strict=True)]
    data = (folder / (doc + "." + kind)).read_bytes()
    k, maskbytes, stride = bitmap.shape(v, kind)
    r.require(receipt == dict(k=k, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
              and len(data) == r.WIRE.size + n * stride
              and data[:r.WIRE.size] == bitmap.header(kind, doc, n, v, rowsha), "Bitmap receipt differs")
    rows = []
    for j in range(n):
        offset = r.WIRE.size + j * stride
        if kind == "pure":
            tail = np.frombuffer(data, "<f4", 1, offset)[0]
            offset += 4
        else:
            s, h = struct.unpack_from("<ff", data, offset)
            codes = r.unpack4(data[offset+8:offset+8+v//2])
            offset += 8 + v//2
        mask = np.unpackbits(np.frombuffer(data, "u1", maskbytes, offset), bitorder="little")
        ids = np.flatnonzero(mask[:v])
        logs = np.frombuffer(data, "<f4", k, offset + maskbytes)
        r.require(len(ids) == k and not np.any(mask[v:]) and np.isfinite(logs).all(), "Invalid bitmap row")
        order = np.argsort(-logs, kind="stable")
        sparse = (ids[order], logs[order])
        rows.append((*sparse, tail) if kind == "pure" else (s, h, codes, sparse))
    return rows


class OffsetHeaderBox(reader.HeaderBox):
    """The published two-header box evaluated for the offset contract alone."""
    def __init__(self, scale, h, codes, head, producer, use_header=True):
        self.kind = "bitmap"
        self.base = r.PeakBox(scale, codes, 4)
        relative = feasible(scale, codes, *head, "offset")
        self.fallback = {"offset": relative}
        v = len(codes)
        radius = header_radius(6e-6, 1e-7, v)
        self.reason = ("producer fingerprint" if not producer else "unadmitted native scale" if self.base.lo is None
                       else "unadmitted second header" if use_header and not (math.isfinite(h) and abs(h) <= 64
                                                      and abs(-16-h)+radius < 64) else None)
        if self.reason:
            return
        _, bins, floor = tables(scale, 4)
        peak = float(bins[-1])
        low = np.maximum(self.base.lo, np.nextafter(relative.lower * floor, 0.))
        self.high = np.minimum(self.base.hi, np.nextafter(relative.upper * peak, np.inf))
        mass = header_mass(h, radius) if use_header else [0., outward(v*peak, True)]
        self.masses = {"offset": reader.intersect(mass,
                       [outward(floor*relative.minimum, False), outward(peak*relative.maximum, True)])}
        anchors = [i for i in self.base.eligible if self.high[i] >= floor]
        r.require(anchors and np.all(low <= self.high), "Infeasible mixed coordinates or peak")
        self.branches = []
        for i in anchors:
            branch = low.copy()
            branch[i] = max(branch[i], floor)
            self.branches.append(branch)

    def pair(self, contrast):
        if self.reason:
            return {"offset": self.fallback["offset"].pair(contrast)}
        return super().pair(contrast)
