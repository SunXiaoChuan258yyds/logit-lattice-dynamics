"""Replay fixed continuous witnesses using unmodified Transformers 4.42.3 on official weights.

Run with ../qeval-env/Scripts/python.exe -B this_file --out hf-official.json.
The three loader settings, two fixed operand groups, controls and costs are specified below.
"""
import argparse
import base64
import gc
import json
from pathlib import Path
import re
import sys
import zlib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT.parent
sys.path.insert(0,str(BASE/"delivery/hf-replay-libs"))
sys.path.insert(1,str(ROOT/"experiments"))

import numpy as np
import safetensors
from safetensors import safe_open
import torch
import transformers
from transformers import LlamaForCausalLM
from transformers.models.llama import modeling_llama
from pytorch_head import packet, qeval, sha
from rank_native_gguf import inspect, digest_file

REPO="HuggingFaceTB/SmolLM2-135M-Instruct"
REV="12fd25f77366fa6b3b4b768ec3050bf629380bac"
WEIGHTS="5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
CONFIG="8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a"
GGUF="f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57"
LLAMA_CODE="741e2fc0498e0922901c653229e27f78184f902ccecb4685875a7fe0f9de2657"
PRIMARY_MODES=(("default",{}),("explicit_auto",{"torch_dtype":"auto"}),("explicit_float64",{"torch_dtype":torch.float64}))
IDS=(3681,267,8883,260,443,4215,3021,16579,1092,36017,417,99,3497,30,619,10768,28,384,868,457,30,1249,
     339,417,93,2090,384,2093,3783,346,1701,30,1068,451,314,253,16579,527,384,553,27196,5454,5631,1535,327,
     4475,24589,1209,42,1350,384,436,4036,1048,281,536,588,30,4651,346,963,1447,909,9358,1915,288,260)


def tensors(gguf,original):
    names={"input_layernorm":"attn_norm","post_attention_layernorm":"ffn_norm",
           "self_attn.q_proj":"attn_q","self_attn.k_proj":"attn_k","self_attn.v_proj":"attn_v",
           "self_attn.o_proj":"attn_output","mlp.gate_proj":"ffn_gate","mlp.up_proj":"ffn_up","mlp.down_proj":"ffn_down"}
    table=inspect(gguf,tensor_table=True)
    records=[]
    diffs=[]
    seen=set()
    total=0
    differing_after_cast=[]
    storage_types={}
    with safe_open(original,framework="pt",device="cpu") as bundle:
        for src in sorted(bundle.keys()):
            data=bundle.get_tensor(src).float().numpy()
            dst={"model.embed_tokens.weight":"token_embd.weight","model.norm.weight":"output_norm.weight"}.get(src)
            heads=None
            if dst is None:
                m=re.fullmatch(r"model\.layers\.(\d+)\.(.*)\.weight",src)
                dst=f"blk.{m[1]}.{names[m[2]]}.weight"
                heads={"self_attn.q_proj":9,"self_attn.k_proj":3}.get(m[2])
            if heads:
                # Official half-split RoPE rows -> GGUF even/odd interleaving within each head.
                data=data.reshape(heads,2,32,-1).swapaxes(1,2).reshape(data.shape)
            spec=table[dst]
            t={"F16":"<f2","F32":"<f4"}[spec["type"]]
            storage_types[spec["type"]]=1+storage_types.get(spec["type"],0)
            native=np.memmap(gguf,mode="r",offset=spec["offset"],dtype=t,shape=tuple(spec["shape"]))
            assert native.shape==data.shape and dst not in seen
            seen.add(dst)
            changed=int(np.count_nonzero(native!=data))
            total+=data.size
            if changed:
                diffs.append(dict(source=src,gguf=dst,changed=changed,max_abs_difference=float(np.max(np.abs(native-data)))))
            cast_sha=sha(data.astype(t).tobytes())
            if cast_sha!=spec["sha256"]:
                differing_after_cast.append(src)
            records.append([src,dst,spec["sha256"],cast_sha,changed])
    assert seen==set(table)
    return dict(tensors=len(records),values=total,qk_permuted_tensors=60,
                gguf_storage_types=storage_types,all_values_equal=not diffs,tensors_with_numerical_changes=len(diffs),
                changed_values=sum(x["changed"] for x in diffs),maximum_abs_change=max((x["max_abs_difference"] for x in diffs),default=0),
                largest_change_count=max(diffs,key=lambda x:x["changed"]) if diffs else None,
                all_bitwise_equal_after_matching_gguf_storage_cast=not differing_after_cast,
                tensors_different_after_cast=differing_after_cast,
                per_tensor_table_sha256=sha(json.dumps(records,separators=(",",":")).encode()))


def run(original,fixed_dir):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    assert (transformers.__version__,np.__version__)==("4.42.3","1.26.4")
    assert digest_file(Path(modeling_llama.__file__))==LLAMA_CODE
    config=original/"config.json";weights=original/"model.safetensors"
    assert digest_file(config)==CONFIG and digest_file(weights)==WEIGHTS
    gguf=BASE/"publisher-transfer/weights/smol135-teacher.gguf"
    assert digest_file(gguf)==GGUF
    comparison=tensors(gguf,weights)
    ref=(HERE/"observed.qeval").read_bytes()
    assert sha(ref)=="d7cdd53e9f9092228b5775303ec36292fcb4056cd9040aba900fa9ec51f26030"
    source=BASE/"prospective-corpus/qeval-source.py"
    _,qapi=qeval(source)
    head=HERE.parent/"head-conditioned"
    links=json.loads((head/"candidate-rows.json").read_bytes())["models"]
    archive=np.load(head/"data/lambada-1790-teacher.npy",allow_pickle=False)
    assert sha((head/"data/lambada-1790-teacher.npy").read_bytes())=="778913a7254d743c2d79ad5aa2f8cd44eb0a7413f9106f06c756a9308a492c59"
    assert packet(qapi["topk_of"],torch.from_numpy(archive).log_softmax(-1))==ref
    q=[]
    candidate_hashes=[]
    for name in ("bartowski","mradermacher"):
        row=links[name]["rows"][1];p=head/"data"/row["row"]
        assert row["document"]=="lambada-1790" and digest_file(p)==row["row_sha256"]
        candidate_hashes.append(row["row_sha256"])
        q.append(torch.from_numpy(np.load(p)).double().log_softmax(-1))
    assert sha(np.array(IDS,"<i4").tobytes())=="131a7138f6c023e36a25b9fc31a6dced26b845cb892cebdde1fb699c43b31edc"
    groups={}
    targets={}
    input_hashes={}
    for group,prefix,rootfile,receipt in (("singleton",(),"singleton-inputs.f64","singleton.json"),
                                          ("fixed_prefix",IDS[:-1],"last-inputs.f64","last-input.json")):
        folder=HERE if group=="singleton" else fixed_dir
        p=folder/rootfile
        if not p.exists() or not (folder/receipt).exists():
            continue
        h=digest_file(p)
        prior=json.loads((folder/receipt).read_bytes())
        assert h==prior["inputs_sha256"]
        target=(folder/"local-baseline.qeval").read_bytes() if prior.get("changed_target") else ref
        assert len(target)==1540
        for r in prior["roots"]:
            assert (r.get("packet_sha256") or r.get("physical_sha256"))==sha(target)
        matrix=torch.from_numpy(np.fromfile(p,"<f8").reshape(2,576))
        groups[group]=(prefix,matrix)
        targets[group]=target
        input_hashes[group]=h
    assert "singleton" in groups
    reports={}
    packets=bytearray()
    ids=np.frombuffer(ref[:1024],"<i8")

    def measure(z,compare_source=True,target=None):
        assert z.device.type=="cpu" and z.dtype==torch.float32 and z.shape==(49152,)
        pk=packet(qapi["topk_of"],z.log_softmax(-1))
        logp=z.double().log_softmax(-1);p=logp.exp()
        pos=len(packets);packets.extend(pk)
        kls=[float(p@(logp-t)) for t in q]
        rec=dict(packet_offset=pos,packet_sha256=sha(pk),logits_sha256=sha(z.numpy().tobytes()),top1=int(z.argmax()))
        if compare_source:
            target=ref if target is None else target
            rec.update(complete_equal=pk==target,archive_complete_equal=pk==ref,
                matched_id_slots=int((np.frombuffer(pk[:1024],"<i8")==np.frombuffer(target[:1024],"<i8")).sum()),
                matched_probability_words=int((np.frombuffer(pk[1024:1536],"<u4")==np.frombuffer(target[1024:1536],"<u4")).sum()),
                tail_equal=pk[-4:]==target[-4:],matched_raw_archive_top=int((z.numpy()[ids]==archive[ids]).sum()),
                kl_bartowski=kls[0],kl_mradermacher=kls[1],kl_difference=float(p@(q[1]-q[0])))
        return rec

    with torch.inference_mode():
        for name,options in PRIMARY_MODES:
            model=LlamaForCausalLM.from_pretrained(original,local_files_only=True,**options)
            assert not model.training
            emb=model.get_input_embeddings()
            assert emb.weight.data_ptr()==model.lm_head.weight.data_ptr()
            def forward(tokens):
                return model(inputs_embeds=tokens).logits[0,-1]
            def tokenize(values):
                return torch.tensor([values],dtype=torch.long)
            controls={}
            for label,token in (("id42",(42,)),("natural_source",IDS)):
                t=tokenize(token)
                by_id=model(input_ids=t).logits[0,-1]
                z=forward(emb(t))
                assert torch.equal(z,by_id)
                controls[label]=measure(z,label=="natural_source")
                controls[label]["ids_vs_embeds_bitwise_equal"]=True
                if label=="natural_source":
                    error=z.double()-torch.from_numpy(archive).double()
                    controls[label]["archive_logits_rmse"]=float(error.square().mean().sqrt())
            results={}
            for group,(prefix,vectors) in groups.items():
                rr=[]
                for x in vectors:
                    last=x.to(dtype=emb.weight.dtype).reshape(1,1,-1)
                    tokens=torch.cat((emb(tokenize(prefix)),last),dim=1) if prefix else last
                    rr.append(measure(forward(tokens),target=targets[group]))
                results[group]=rr
            reports[name]=dict(weight_dtype=str(emb.weight.dtype),returned_logits_dtype=str(z.dtype),
                attention_class=type(model.model.layers[0].self_attn).__name__,controls=controls,groups=results,
                pair_packet_equal={group:rr[0]["packet_sha256"]==rr[1]["packet_sha256"] for group,rr in results.items()})
            del model,emb
            gc.collect()
    return dict(repo=REPO,revision=REV,immutable_source="https://huggingface.co/"+REPO+"/tree/"+REV,
        safetensors_sha256=WEIGHTS,config_sha256=CONFIG,gguf_sha256=GGUF,
        finite_scope="One forward per saved input and loader setting, without refitting; singleton has empty context; fixed_prefix has 66 original token embeddings before one supplied last vector.",
        fixed_prefix_state="included" if "fixed_prefix" in groups else "awaiting a paired fixed-prefix witness",
        paired_tensor_check=comparison,transformers=transformers.__version__,modeling_llama_sha256=LLAMA_CODE,
        modeling_llama_source="https://raw.githubusercontent.com/huggingface/transformers/v4.42.3/src/transformers/models/llama/modeling_llama.py",
        numpy=np.__version__,torch=str(torch.__version__),safetensors=safetensors.__version__,cpu_threads=1,
        source_qeval_sha256=digest_file(source),archive_record_sha256=sha(ref),candidate_npy_sha256=candidate_hashes,
        inputs_sha256=input_hashes,group_target_sha256={k:sha(v) for k,v in targets.items()},
        prefix_ids_sha256=sha(np.array(IDS[:-1],"<i4").tobytes()),all_67_ids_sha256=sha(np.array(IDS,"<i4").tobytes()),
        cases=reports,physical_packets=dict(bytes=len(packets),record_bytes=1540,sha256=sha(packets),
            encoding="base64(zlib concatenated raw records), see per-case byte offsets",
            data=base64.b64encode(zlib.compress(packets,9)).decode("ascii")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original",type=Path,default=BASE/"delivery/hf-original-smol")
    parser.add_argument("--fixed-dir",type=Path,default=HERE/"local",help="Directory of last-inputs.f64 with its matching last-input.json receipt")
    parser.add_argument("--out",type=Path,default=HERE/"hf-official.json")
    args=parser.parse_args()
    args.out.write_bytes((json.dumps(run(args.original,args.fixed_dir),indent=2)+"\n").encode())
