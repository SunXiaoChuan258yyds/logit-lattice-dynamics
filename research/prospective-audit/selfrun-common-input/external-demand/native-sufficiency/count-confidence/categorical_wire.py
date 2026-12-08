"""Attach the four-byte pre-candidate range and restore either categorical wire format."""
from hashlib import sha256
import io
import struct
import sys

from wire import HERE, FLASH, np, open_record

SAMPLE=HERE.parent/"sample-workload"
TRANSFER=FLASH/"count-transfer"
sys.path.insert(0,str(SAMPLE))
from read_samples import parse
sys.path.insert(0,str(SAMPLE/"multinomial"))
from verify_physical import decode

SOURCES={"qwen":(248320,64,SAMPLE),"flash":(248077,40,TRANSFER)}
RATES=(310400,155200,77600)
FORMATS={b"QCOUNT01":b"QCATMC01", b"QSAMPLE1":b"QCATSA01"}


def files(source):
    folder=SOURCES[source][2]
    out={str(rate):folder/"multinomial"/f"first-{rate}.mwc" for rate in RATES}
    if source=="flash":
        out.update({k:folder/(k+".qsa") for k in ("sample_count_budget","sample_nearest_budget")})
    return out


def augmented(source,label):
    return HERE/f"{source}-{label}.catcert"


class Payload:
    def __init__(self,blob):
        self.blob=blob

    def read_bytes(self):
        return self.blob


def frame_info(raw):
    stream=io.BytesIO(raw[:-32])
    _,_,_,nf=struct.unpack("<8sBII",stream.read(17))
    origins=set()
    widths=set()
    rows=0
    for _ in range(nf):
        _,v,_,n,origin=struct.unpack("<4sIII32s",stream.read(48))
        origins.add(origin.hex())
        widths.add(v)
        rows+=n
        stream.seek(8*n,1)
        for _ in range(n):
            size,=struct.unpack("<I",stream.read(4))
            stream.seek(size,1)
    assert len(origins)==len(widths)==1 and stream.tell()==len(raw)-32
    return origins.pop(),widths.pop(),rows


def unpack(data,v=None,n=None):
    if sha256(data[:-32]).digest()!=data[-32:]:
        raise ValueError("Invalid augmented categorical checksum")
    magic=next((a for a,b in FORMATS.items() if b==data[:8]),None)
    if magic is None:
        raise ValueError("Invalid augmented categorical format")
    body=magic+data[8:-36]
    raw=body+sha256(body).digest()
    endpoint,=struct.unpack_from("<f",data,len(data)-36)
    if not np.isfinite(endpoint):
        raise ValueError("Nonfinite endpoint")
    if magic==b"QCOUNT01":
        origin,rv,nrows=frame_info(raw)
        rule,rate,rows,_=decode(Payload(raw),rv,nrows)
        assert rule==2
    else:
        origin,rv,rate,records=parse(raw)
        rows={key:(target,mass,rate,counts) for key,(target,mass,counts) in records.items()}
    if (v is not None and rv!=v) or (n is not None and len(rows)!=n):
        raise ValueError("Unexpected archive frame dimensions")
    return raw,endpoint,origin,rows,rate,rv


def publish():
    # The existing input endpoint was derived in publish.py before any candidate was read.
    for source,(v,n,_) in SOURCES.items():
        reference,_,end,_=open_record(HERE/(source+".qcert"))
        for label,file in files(source).items():
            blob=file.read_bytes()
            assert sha256(blob[:-32]).digest()==blob[-32:]
            body=FORMATS[blob[:8]]+blob[8:-32]+struct.pack("<f",end)
            wire=body+sha256(body).digest()
            restored,back,origin,rows,rate,_=unpack(wire,v,n)
            assert restored==blob and back==end and len(wire)==len(blob)+4
            assert set(rows)==set(reference)
            for key,(target,mass,_,_) in rows.items():
                assert reference[key][:3]==(target,origin,mass)
            dest=augmented(source,label)
            if dest.exists():
                assert dest.read_bytes()==wire
            else:
                dest.write_bytes(wire)
            print(dest.name,len(wire),rate)


if __name__=="__main__":
    publish()
