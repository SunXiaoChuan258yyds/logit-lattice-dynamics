"""Replay a two-block binary32 CPU GEMV and the frozen released 1,540-byte writer."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from pytorch_head import HERE, ROOT, inspect, packet, qeval, sha
from rank_native_gguf import digest_file


def run(replay=False,layout="calibrated"):
    torch, api = qeval(ROOT.parent / "prospective-corpus/qeval-source.py")
    torch.set_num_threads(1)
    path = ROOT.parent / "publisher-transfer/weights/smol135-teacher.gguf"
    whole_gguf_sha = digest_file(path)
    assert whole_gguf_sha == "f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57"
    info = inspect(path)
    assert info["sha256"] == "dbe321b43856cffd6920fc39ce1e9750556c3698aae47ca561652548d23dc2cd"
    raw = np.memmap(path, dtype="<f2", mode="c", offset=info["offset"], shape=tuple(info["shape"]))
    W = torch.from_numpy(raw).float()
    if layout=="native":
        order=torch.arange(W.shape[1]);cut=384
    else:
        anchor=torch.from_numpy(np.fromfile(HERE/"anchor.f32","<f4"))
        order=torch.argsort(anchor.abs(),descending=True,stable=True);cut=432
        W=W[:,order].contiguous()
    restore=torch.argsort(order)
    left, right = W[:, :cut].contiguous(), W[:, cut:].contiguous()
    W64 = W.double()
    ref = (HERE / "observed.qeval").read_bytes()
    archive = HERE.parent / "head-conditioned/data"
    rows = [archive / ("lambada-1790-" + key + ".npy") for key in ("teacher","bartowski","mradermacher")]
    z0, za, zb = [torch.from_numpy(np.load(p)) for p in rows]
    assert packet(api["topk_of"],z0.log_softmax(-1)) == ref
    ids = torch.from_numpy(np.frombuffer(ref[:1024],"<i8").copy())
    d = zb.double().log_softmax(-1) - za.double().log_softmax(-1)
    target = z0[ids].double()
    gm = inspect(path,tensor_table=True)["output_norm.weight"]
    gains = torch.from_numpy(np.memmap(path,dtype="<f4",mode="c",offset=gm["offset"],shape=(576,))).double()[order]
    outputs = []

    def project(h):
        assert h.dtype == left.dtype == right.dtype == torch.float32
        return torch.mv(left,h[:cut]) + torch.mv(right,h[cut:])

    def observe(h):
        z=project(h)
        packed=packet(api["topk_of"],z.log_softmax(-1))
        same=lambda start,end: int(sum(a==b for a,b in zip(np.frombuffer(packed[start:end],"<u4"),
                                                           np.frombuffer(ref[start:end],"<u4"))))
        p=z.double().softmax(-1)
        logp=z.double().log_softmax(-1)
        kls=[float(p@(logp-q.double().log_softmax(-1))) for q in (za,zb)]
        return dict(full_bytes_equal=packed==ref,packet_sha256=sha(packed),ids_equal=packed[:1024]==ref[:1024],
                    probability_words=same(1024,1536),tail_equal=packed[1536:]==ref[1536:],
                    raw_top=int((z[ids]==target).sum()),contrast=float(p@d),kl_bartowski=kls[0],kl_mradermacher=kls[1],
                    rms_radius_squared=float(((h.double()/gains)**2).sum()),logits_sha256=sha(z.numpy().tobytes()),
                    operand_sha256=sha(h[restore].numpy().tobytes())),packed

    for i in range(2):
        name=HERE / f"fp32_search.{layout}.{i}.f32"
        if replay:
            h=torch.from_numpy(np.fromfile(name,"<f4"))[order]
            rec,pk=observe(h)
            assert pk==(HERE/f"fp32_search.{layout}.{i}.qeval").read_bytes()
            outputs.append(rec)
            continue
        seed=torch.from_numpy(np.fromfile(HERE / f"root-{i}-wide.f32","<f4")).double()[order]
        zseed=W64@seed
        # Anchor 128 retained logits and a buffer of the closest excluded logits.
        extra=torch.topk(zseed,192).indices
        extra=extra[~torch.isin(extra,ids)]
        selected=torch.cat((ids,extra))
        fixed=torch.cat((target,zseed[extra]))
        B=torch.linalg.pinv(W64[selected,:cut]*gains[:cut])
        hleft=seed[:cut]+gains[:cut]*(B@(fixed-W64[selected,:cut]@seed[:cut]))
        # The closed-form minimum-radius solution makes the same anchors attainable with margin.
        least=gains[:cut]*(B@fixed)
        best=None
        steps=0
        traces=[]
        for blend in (1.,.8,.55,.3,0.):
            a=(blend*hleft+(1-blend)*least).clone()
            for _ in range(30):
                logits=W64[:,:cut]@a
                wrong=torch.where(torch.isin(torch.arange(len(logits)),selected),-1e10,logits)
                hot=torch.topk(wrong,40).indices
                hot=hot[wrong[hot]>target.min()-.01]
                subset=torch.cat((selected,hot))
                pinv=torch.linalg.pinv(W64[subset,:cut]*gains[:cut])
                gradient=(logits.softmax(-1)@W64[:,:cut])*gains[:cut]
                normdir=gradient-pinv@((W64[subset,:cut]*gains[:cut])@gradient)
                correction=gains[:cut]*(pinv@torch.cat((fixed-logits[selected],
                                            torch.minimum(logits[hot],target.min()-.012)-logits[hot])))
                e=z0.double().logsumexp(0)-logits.logsumexp(0)-gradient@(correction/gains[:cut])
                a+=correction+gains[:cut]*normdir*(e/(gradient@normdir)).clamp(-50,50)
                if not len(hot) and abs(float(e))<1.e-11:break
            # Reduce rounding for retained rows by using a tiny independent final block.
            first=torch.mv(left,a.float())
            grad=(first.double().softmax(-1)@right.double())
            s=torch.cat((right[ids].double(),grad[None,:]))
            inverse=torch.linalg.pinv(s)
            for j in [0]+[sign*k for k in range(1,25) for sign in (-1,1)]:
                normerr=z0.double().logsumexp(0)-first.double().logsumexp(0)+j*2.**-24
                b=inverse@torch.cat((target-first[ids].double(),normerr.reshape(1)))
                h=torch.cat((a.float(),b.float()))
                rec,pk=observe(h);steps+=1
                score=(rec["full_bytes_equal"] and rec["contrast"]*(1 if i==0 else -1)>0 and rec["rms_radius_squared"]<576,
                       rec["full_bytes_equal"],rec["ids_equal"],rec["probability_words"],rec["tail_equal"])
                if best is None or score>best[0]:best=(score,rec,pk,h.clone())
                if score[0]:break
            traces.append(dict(blend=blend,observation=rec))
            if best[0][0]:break
        score,rec,pk,h=best
        name.write_bytes(h[restore].numpy().tobytes())
        (HERE/f"fp32_search.{layout}.{i}.qeval").write_bytes(pk)
        outputs.append(dict(operand=rec,attempted_full_head_rows=steps,blend_trials=traces))
        print(i,steps,score,rec,flush=True)
    return dict(backend="PyTorch CPU FP32, two contiguous torch.mv calls then FP32 add",layout=layout,
                cut=cut,order_sha256=sha(order.numpy().astype("<i8").tobytes()),anchor_sha256=sha((HERE/"anchor.f32").read_bytes()),
                torch=str(torch.__version__),threads=torch.get_num_threads(),head_tensor_sha256=info["sha256"],
                whole_gguf_sha256=whole_gguf_sha,
                input_rows_sha256=[sha(p.read_bytes()) for p in rows],observed_packet_sha256=sha(ref),results=outputs)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--layout",choices=["native","calibrated"],default="calibrated")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    data=json.dumps(run(args.replay,args.layout),indent=2)+"\n"
    if args.out:args.out.write_bytes(data.encode())
    else:print(data)
