"""Check the teacher checkpoint bytes, GGUF tensor conversion, and tokenizer identity."""
import argparse
import json
import re
import struct
from collections import Counter

import numpy as np
import requests

from audit_weights import HERE, h, inspect, path_for


def metadata(fam, proxy):
    base=fam["base"]
    rev=fam["base_source"]["revision"]
    dest=HERE/"metadata"/base.split("/")[-1]
    dest.mkdir(exist_ok=True,parents=True)
    s=requests.Session()
    if proxy:
        s.trust_env=False
        s.proxies={"https":proxy}
    for name in ["config.json","tokenizer.json","tokenizer_config.json"]:
        f=dest/name
        if not f.exists():
            r=s.get(f"https://huggingface.co/{base}/resolve/{rev}/{name}",timeout=(15,60))
            r.raise_for_status()
            r.json()
            f.write_bytes(r.content)
    return dest


def safetensors(path):
    with path.open("rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]
        header=json.loads(f.read(n))
    header.pop("__metadata__",None)
    return header,n+8


def audit(i,proxy):
    fam=json.loads((HERE/"frozen-assets.json").read_bytes())[i]
    dest=metadata(fam,proxy)
    cfg=json.loads((dest/"config.json").read_bytes())
    tok=json.loads((dest/"tokenizer.json").read_bytes())
    src=path_for(fam["base_source"])
    ref=path_for(fam["reference"])
    rows=[]
    ready=src.exists() and ref.exists()
    if not ready:
        print(f"Metadata available in {dest}; awaiting verified weights")
        return
    header,data_start=safetensors(src)
    source_dtype_counts=dict(Counter(v["dtype"] for v in header.values()))
    _,tbl,gg=inspect(ref)
    mapped={}
    skipped=[]
    neox={"gpt_neox.embed_in.weight":"token_embd.weight","embed_out.weight":"output.weight",
          "gpt_neox.final_layer_norm.weight":"output_norm.weight","gpt_neox.final_layer_norm.bias":"output_norm.bias",
          "input_layernorm":"attn_norm","post_attention_layernorm":"ffn_norm","attention.query_key_value":"attn_qkv",
          "attention.dense":"attn_output","mlp.dense_h_to_4h":"ffn_up","mlp.dense_4h_to_h":"ffn_down"}
    granite={"model.embed_tokens.weight":"token_embd.weight","model.norm.weight":"output_norm.weight",
             "input_layernorm":"attn_norm","post_attention_layernorm":"ffn_norm","self_attn.k_proj":"attn_k",
             "self_attn.q_proj":"attn_q","self_attn.v_proj":"attn_v","self_attn.o_proj":"attn_output",
             "shared_mlp.output_linear":"ffn_down"}
    def check(key,derived,kind,origin):
        if key not in tbl:
            mapped[key]=dict(source=origin,status="missing expected key")
            return
        dest_type=tbl[key]["dtype"]
        if dest_type==0:
            bits=derived.astype("<f4") if kind=="F16" else (derived.astype("<u4")<<16).view("<f4")
        elif dest_type==1 and kind=="F16":bits=derived
        elif dest_type==30 and kind=="BF16":bits=derived
        else:raise ValueError((key,kind,dest_type))
        shape=list(bits.shape)
        sha=h(bits.tobytes())
        mapped[key]=dict(source=origin,status="match" if (sha==tbl[key]["sha256"] and shape==tbl[key]["shape"]) else "mismatch",
                         calculated_sha256=sha,actual_sha256=tbl[key]["sha256"],shape=shape)
    for name,spec in header.items():
        kind=spec["dtype"]
        base_is_neox=fam["base"].startswith("EleutherAI/")
        if base_is_neox:
            if name.endswith((".attention.bias",".attention.masked_bias",".attention.rotary_emb.inv_freq")):
                skipped.append(name)
                continue
        b,e=spec["data_offsets"]
        dt={"F16":"<f2","BF16":"<u2"}[kind]
        raw=np.memmap(src,dtype=dt,mode="r",offset=data_start+b,shape=tuple(spec["shape"]))
        assert raw.nbytes==e-b
        mapping=neox if base_is_neox else granite
        if name in mapping:
            check(mapping[name],raw,kind,name)
            continue
        m=re.fullmatch(r"(?:gpt_neox|model)\.layers\.(\d+)\.(.+)\.(weight|bias)",name)
        if m is None:
            mapped[name]=dict(status="unhandled source tensor")
            continue
        layer,sub,suffix=m.groups()
        prefix=f"blk.{layer}."
        if base_is_neox and sub=="attention.query_key_value":
            n=cfg["num_attention_heads"]
            shape=raw.shape
            raw=raw.reshape((n,3,cfg["hidden_size"]//n)+shape[1:]).swapaxes(0,1).reshape(shape)
        if not base_is_neox and sub=="shared_mlp.input_linear":
            half=raw.shape[0]//2
            check(prefix+"ffn_gate.weight",raw[:half],kind,name)
            check(prefix+"ffn_up.weight",raw[half:],kind,name)
            continue
        if not base_is_neox and sub in ("self_attn.q_proj","self_attn.k_proj"):
            n=cfg["num_attention_heads" if sub=="self_attn.q_proj" else "num_key_value_heads"]
            shape=raw.shape
            raw=raw.reshape((n,2,shape[0]//(2*n))+shape[1:]).swapaxes(1,2).reshape(shape)
        if sub not in mapping:
            mapped[name]=dict(status="unhandled source tensor")
            continue
        check(prefix+mapping[sub]+"."+suffix,raw,kind,name)
    # All original tokenizer entries, including explicitly added ids.
    hf_vocab=dict(tok["model"]["vocab"])
    for t in tok["added_tokens"]:
        hf_vocab[t["content"]]=t["id"]
    merges=[" ".join(x) if isinstance(x,list) else x for x in tok["model"].get("merges",[])]
    for a in [fam["reference"]]+fam["candidates"]:
        if not path_for(a).exists():continue
        _,_,vals=inspect(path_for(a))
        gt=vals["tokenizer.ggml.tokens"]
        mismatch=[(text,idx,gt[idx] if 0<=idx<len(gt) else None) for text,idx in hf_vocab.items() if idx>=len(gt) or gt[idx]!=text]
        rows.append(dict(repo=a["repo"],sha256=a["sha256"],native_vocab=len(gt),official_token_count=len(hf_vocab),
                         token_mismatch_count=len(mismatch),token_mismatch_examples=mismatch[:3],
                         merge_order_agrees=merges==vals.get("tokenizer.ggml.merges",[]),
                         bos=vals.get("tokenizer.ggml.bos_token_id"),eos=vals.get("tokenizer.ggml.eos_token_id"),
                         pretokenizer=vals.get("tokenizer.ggml.pre")))
    report=dict(base=fam["base"],source=fam["base_source"],reference=fam["reference"],
                upstream_metadata_sha256={p.name:h(p.read_bytes()) for p in dest.glob("*.json")},
                source_dtype_counts=source_dtype_counts,converted_weights=mapped,ignore_nonlearned=skipped,
                unmapped_gguf=sorted(set(tbl)-set(mapped)),tokenizer=rows,
                source_config={k:cfg.get(k) for k in ("architectures","vocab_size","hidden_size","num_attention_heads","num_key_value_heads")})
    out=HERE/(fam["base"].split("/")[-1]+"-teacher.json")
    out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(fam["base"],source_dtype_counts,Counter(v["status"] for v in mapped.values()),"unmapped",report["unmapped_gguf"][:10])
    print("tokenizer",[(x["repo"],x["token_mismatch_count"],x["merge_order_agrees"]) for x in rows])
    print("mismatches",[(k,v["status"]) for k,v in mapped.items() if v["status"]!="match"][:10])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",type=int)
    p.add_argument("--proxy")
    args=p.parse_args()
    audit(args.family,args.proxy)
