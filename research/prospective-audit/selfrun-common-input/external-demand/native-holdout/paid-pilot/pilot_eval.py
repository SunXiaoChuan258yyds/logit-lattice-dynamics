"""Physically read the registered sample and seal each decision before canonical census."""
import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

from input import DATA,HERE,PREFIXFILE,ROOT,cpu_guard,event,put,sample_path,sha
from decision import choose

sys.path.insert(0,str(HERE.parents[1]/"native-archive"))
import archive

MAGIC=b"NKIROW1\0"


def bind():
    if os.name=="nt":
        import ctypes as c
        api=c.WinDLL("kernel32",use_last_error=True)
        h=c.c_void_p(-1)
        a,b=c.c_size_t(),c.c_size_t()
        if not api.GetProcessAffinityMask(h,c.byref(a),c.byref(b)):raise c.WinError(c.get_last_error())
        last=a.value.bit_length()-1
        if not api.SetProcessAffinityMask(h,c.c_size_t(1<<last)) or not api.SetPriorityClass(h,0x4000):
            raise c.WinError(c.get_last_error())
        return last
    os.nice(10)
    return None


def make_index(source,destination,fhash):
    start=time.perf_counter()
    cpu=time.process_time()
    with source.open("rb",buffering=0) as f:
        sig=f.read(9)
        assert sig==archive.PREFIX+b"L"
        header=f.read(20)
        dims=archive.layout(header)
        f.seek(dims.table_size,1)
        offsets=[]
        for i in range(dims.rows):
            at=f.tell()
            n,=struct.unpack("<I",f.read(4))
            if not 9<=n<=dims.row_size+1:raise ValueError("Packet length")
            offsets.append(at)
            f.seek(n,1)
        offsets.append(f.tell())
        assert offsets[-1]+104==source.stat().st_size
    content=MAGIC+bytes.fromhex(fhash)+struct.pack(f"<{len(offsets)}Q",*offsets)
    destination.write_bytes(content)
    return dict(bytes_read=29+4*dims.rows,bytes_written=len(content),seeks=dims.rows+1,
                cpu_s=time.process_time()-cpu,wall_s=time.perf_counter()-start,sha256=sha(destination))


def target(prefix,dims,idx):
    c,j=divmod(idx,dims.positions)
    return struct.unpack_from("<i",prefix,20+4*(c*dims.context+dims.context//2+j+1))[0]


def trial(label,storage,k,method,source=None,index=None,creation=None):
    order=json.loads((HERE/"order.json").read_bytes())[label]
    t=time.perf_counter()
    cp=time.process_time()
    raw=storage=="native"
    records=[]
    if raw:
        prefix=PREFIXFILE.read_bytes()
        dims=archive.layout(prefix[:20])
        f=None
        setup=len(prefix)
        q=dims.native_size
    else:
        f=source.open("rb",buffering=0)
        assert f.read(9)==archive.PREFIX+b"L"
        head=f.read(20)
        dims=archive.layout(head)
        prefix=head+f.read(dims.table_size)
        data=index.read_bytes()
        assert data[:8]==MAGIC and len(data)==40+8*(dims.rows+1)
        offsets=struct.unpack_from(f"<{dims.rows+1}Q",data,40)
        q=source.stat().st_size
        assert offsets[0]==9+len(prefix) and offsets[-1]+104==q
        setup=9+len(prefix)+len(data)
        if creation:setup+=creation["bytes_read"]+creation["bytes_written"]
    try:
        def rows():
            for i in order:
                cpu_guard()
                j=target(prefix,dims,i)
                if raw:
                    blob=sample_path(i).read_bytes()
                    read=len(blob)
                else:
                    f.seek(offsets[i])
                    packet=f.read(offsets[i+1]-offsets[i])
                    read=len(packet)
                    assert struct.unpack_from("<I",packet)[0]==read-4
                    blob=archive.decode_packet(packet[4:],dims.vocab)
                transformed,active=archive.retained(blob,j,dims.vocab)
                e=len(archive.pack_row(transformed))
                records.append([i,read,e])
                yield e,read
        framing=9+len(prefix)+104
        # The structural branch incurs no physical header or directory read.
        if k==1:raise ValueError("Use structural() without opening either file")
        decision=choose(rows(),q,dims.rows,framing,dims.row_size+5,k,setup,method)
    finally:
        if f:f.close()
    return dict(label=label,stock=storage,K=k,method=method,Q=q,setup_bytes=setup,records=records,
                index_build=creation,cpu_s=time.process_time()-cp,wall_s=time.perf_counter()-t,
                decision=decision)


def structural(q):
    return dict(K=1,Q=q,decision=dict(action="retain",rows=0,bill=0,trace=[]))


def raw_seal():
    receipt=DATA/"pilot-ingress.json"
    while not receipt.exists():time.sleep(3)
    output=HERE/"raw-seal.json"
    if output.exists():return
    results=[trial("devvexus","native",k,m) for k in (14,3) for m in ("certificate","mean32")]
    q=results[0]["Q"]
    put(output,dict(trials=results,shared=structural(q),prefetched_native_response_bytes=json.loads(receipt.read_bytes())["native_bytes"],
                    source_ingress_sha256=sha(receipt),created_utc_ns=time.time_ns(),cpu=bind()))
    event("raw_decision_sealed",file_sha256=sha(output))


def raw_uniform_comparator(k):
    """Same registered SRS, funded raw fixed-width row access for an existing F owner."""
    size=json.loads((DATA/"stock.json").read_bytes())["bytes"]
    prefix=PREFIXFILE.read_bytes()
    dims=archive.layout(prefix[:20])
    order=json.loads((HERE/"order.json").read_bytes())["devvexus"][:32]
    start=time.perf_counter()
    cput=time.process_time()
    records=[]
    for i in order:
        blob=sample_path(i).read_bytes()
        t=target(prefix,dims,i)
        r,_=archive.retained(blob,t,dims.vocab)
        records.append([i,len(blob),len(archive.pack_row(r))])
    dec=choose(((e,read) for _,read,e in records),size,dims.rows,9+len(prefix)+104,
               dims.row_size+5,k,len(prefix),"mean32")
    return dict(label="devvexus",stock="full-with-native-probes",K=k,method="mean32",Q=size,
                setup_bytes=len(prefix),records=records,index_build=None,
                cpu_s=time.process_time()-cput,wall_s=time.perf_counter()-start,decision=dec)


if __name__=="__main__":
    bind()
    raw_seal()
