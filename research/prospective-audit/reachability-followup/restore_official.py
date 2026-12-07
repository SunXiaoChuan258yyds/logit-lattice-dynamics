"""Restore the publisher's exact BF16 safetensors bytes from the archived GGUF and small residual."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import tempfile
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "experiments"))
from rank_native_gguf import digest_file, inspect

SOURCE = "f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57"
TARGET = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
SIZE = 269060552
PATCH = HERE / "hf-original-residual.bin"
LAYERS = {"input_layernorm":"attn_norm","post_attention_layernorm":"ffn_norm",
          "self_attn.q_proj":"attn_q","self_attn.k_proj":"attn_k","self_attn.v_proj":"attn_v",
          "self_attn.o_proj":"attn_output","mlp.gate_proj":"ffn_gate","mlp.up_proj":"ffn_up",
          "mlp.down_proj":"ffn_down"}
RECORD = np.dtype([("index","<u4"),("word","<u2")])

def name_and_heads(key):
    if key in ("model.embed_tokens.weight","model.norm.weight"):
        return ("token_embd.weight" if key.startswith("model.embed_tokens") else "output_norm.weight"), 0
    m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight",key)
    if m is None:
        raise ValueError(key)
    return f"blk.{m[1]}.{LAYERS[m[2]]}.weight", {"self_attn.q_proj":9,"self_attn.k_proj":3}.get(m[2],0)

def proposed_chunks(gguf,header):
    table = inspect(gguf,tensor_table=True)
    tensors = json.loads(header[8:])
    entries = sorted(((key,value) for key,value in tensors.items() if key!="__metadata__"),
                     key=lambda k:k[1]["data_offsets"][0])
    offset=0
    used=set()
    for key, target in entries:
        name,heads=name_and_heads(key)
        source=table[name]
        used.add(name)
        shape=tuple(target["shape"])
        width=int(np.prod(shape[1:])) if len(shape)>1 else 1
        assert tuple(source["shape"])==shape and target["dtype"]=="BF16"
        assert target["data_offsets"]==[offset,offset+int(np.prod(shape))*2]
        words=np.memmap(gguf,mode="r",dtype={"F16":"<f2","F32":"<f4"}[source["type"]],
                        offset=source["offset"],shape=shape)
        rows_per_chunk=max(1,262144//width)
        for start in range(0,shape[0],rows_per_chunk):
            stop=min(shape[0],start+rows_per_chunk)
            if heads:
                assert shape[0]==heads*64
                i=np.arange(start,stop)
                data=words[i//64*64+(i%32)*2+(i%64)//32]
            else:
                data=words[start:stop]
            bits=data.astype("<f4").reshape(-1).view("<u4")
            yield ((bits+0x7fff+((bits>>16)&1))>>16).astype("<u2")
        offset=target["data_offsets"][1]
    assert used==set(table) and offset+len(header)==SIZE

def header_from(reader):
    n=reader.read(8)
    size=struct.unpack("<Q",n)[0]
    assert 0<size<100000
    return n+reader.read(size)

def make(gguf, original, residual):
    assert digest_file(original)==TARGET
    records=[]
    pos=0
    with original.open("rb") as f:
        header=header_from(f)
        for words in proposed_chunks(gguf,header):
            raw=f.read(words.nbytes)
            other=np.frombuffer(raw,"<u2")
            indices=np.flatnonzero(words!=other)
            vals=np.empty(len(indices),dtype=RECORD)
            vals["index"]=indices+pos
            vals["word"]=other[indices]
            records.append(vals.tobytes())
            pos+=len(words)
        assert f.read(1)==b""
    packed=zlib.compress(header+b"".join(records),9)
    residual.write_bytes(packed)

def restore(gguf,residual,against=None,writer=None):
    blob=zlib.decompress(residual.read_bytes())
    hlen=8+struct.unpack_from("<Q",blob)[0]
    assert hlen<100000
    header=blob[:hlen]
    patches=np.frombuffer(blob[hlen:],dtype=RECORD)
    assert len(patches)==3597 and np.all(patches["index"][1:]>patches["index"][:-1])
    output=hashlib.sha256()
    with (against.open("rb") if against else nullcontext(None)) as check:
        def consume(raw):
            output.update(raw)
            if check is not None and check.read(len(raw))!=raw:raise ValueError("Publisher byte mismatch")
            if writer is not None:writer.write(raw)
        consume(header)
        pos=0
        for words in proposed_chunks(gguf,header):
            bounds=np.searchsorted(patches["index"],[pos,pos+len(words)])
            block=patches[slice(*bounds)]
            words[block["index"]-pos]=block["word"]
            consume(words.tobytes())
            pos+=len(words)
        assert int(patches["index"][-1])<pos
        assert check is None or check.read(1)==b""
    assert pos*2+hlen==SIZE and output.hexdigest()==TARGET
    return {"whole_gguf":SOURCE,"safetensors":TARGET,"bytes_restored":SIZE,"source_header_bytes":hlen,
            "changed_bf16_words":len(patches),"residual_bytes":residual.stat().st_size,
            "residual_sha256":digest_file(residual),"compared_to_publisher_bytes":against is not None}

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("gguf",type=Path)
    cli.add_argument("--residual",type=Path,default=PATCH)
    cli.add_argument("--make-from",type=Path)
    cli.add_argument("--compare",type=Path)
    cli.add_argument("--restore",type=Path)
    args=cli.parse_args()
    if digest_file(args.gguf)!=SOURCE:raise ValueError("Wrong GGUF source file")
    if args.make_from:make(args.gguf,args.make_from,args.residual)
    if args.restore:
        if args.restore.exists():raise FileExistsError(args.restore)
        with tempfile.NamedTemporaryFile("wb",delete=False,dir=args.restore.parent) as f:
            tmp=Path(f.name)
        try:
            with tmp.open("wb") as f:report=restore(args.gguf,args.residual,args.compare,f)
            assert digest_file(tmp)==TARGET and tmp.stat().st_size==SIZE
            # Publishing by hard link also refuses a destination created by a concurrent process.
            args.restore.hardlink_to(tmp)
        finally:tmp.unlink(missing_ok=True)
    else:
        report=restore(args.gguf,args.residual,args.compare)
    print(json.dumps(report,indent=2))
