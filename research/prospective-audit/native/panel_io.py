"""Shared wire definitions for nonconsecutive, published position panels."""
import hashlib
import json
import math
import struct
from pathlib import Path

WIRE=struct.Struct('<4sII32s')
UNIT_BITS=(4,2,2,4,4)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def lower_mean(values,upper):
    direction=math.inf if upper else -math.inf
    return math.nextafter(math.nextafter(math.fsum(values),direction)/len(values),direction)


def same_json(path,obj):
    data=(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if path.exists() and path.read_bytes()!=data:raise FileExistsError('Different output already exists: '+str(path))
    path.write_bytes(data)


def peak_bytes():
    try:
        import psutil
        m=psutil.Process().memory_info()
        if hasattr(m,'peak_wset'):return m.peak_wset
    except ImportError:pass
    try:
        import resource,sys
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
    except ImportError:return None
