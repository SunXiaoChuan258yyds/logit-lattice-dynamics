"""Reader-only framing of the range-augmented count record."""
import hashlib
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
COUNT=HERE.parent/"random-workload"
FLASH=HERE.parents[1]/"flash-next"
sys.path.insert(0,str(COUNT))
from writer import FRAME, HEADER, MASS_UNIT, Q, np, read, sha

MAGIC=b"QCERT001"


def wrap(original,endpoint):
    if original[:8]!=b"QCOUNT01" or hashlib.sha256(original[:-32]).digest()!=original[-32:]:
        raise ValueError("Invalid original count message")
    if not np.isfinite(endpoint):
        raise ValueError("Finite FP32 range endpoint required")
    body=MAGIC+original[8:-32]+struct.pack("<f",endpoint)
    return body+hashlib.sha256(body).digest()


def restore(data):
    if data[:8]!=MAGIC or hashlib.sha256(data[:-32]).digest()!=data[-32:]:
        raise ValueError("Invalid augmented count record")
    endpoint,=struct.unpack_from("<f",data,len(data)-36)
    if not np.isfinite(endpoint):
        raise ValueError("Invalid range endpoint")
    body=b"QCOUNT01"+data[8:-36]
    return body+hashlib.sha256(body).digest(),endpoint


def open_record(path):
    raw=path.read_bytes()
    count,endpoint=restore(raw)
    _,v,_,_,_=FRAME.unpack_from(count,HEADER.size)
    style,rows=read(count,expected_v=v)
    if style!=0 or not rows or len({r[1] for r in rows.values()})!=1:
        raise ValueError("Expected one authenticated stochastic workload")
    return rows,v,endpoint,dict(file=path.name,bytes=len(raw),sha256=sha(raw),original_count_sha256=sha(count))

