"""Match the raw retained logits of the archived row and test actual single-precision cache output."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pytorch_head import HERE, ROOT, inspect, packet, qeval, sha


def measure(narrow=False, write_operands=False):
    torch, api = qeval(ROOT.parent / "prospective-corpus/qeval-source.py")
    torch.set_num_threads(2)
    path = ROOT.parent / "publisher-transfer/weights/smol135-teacher.gguf"
    meta = inspect(path)
    assert meta["sha256"] == "dbe321b43856cffd6920fc39ce1e9750556c3698aae47ca561652548d23dc2cd"
    raw = np.memmap(path, dtype="<f2", mode="c", offset=meta["offset"], shape=tuple(meta["shape"]))
    W = torch.from_numpy(raw).double()
    W32 = W.float()
    pts = np.fromfile(HERE / "rms-brackets.i64", "<i8").reshape(2,2,576)
    assert sha(pts.tobytes()) == "119335df341235012808b90d26456f8d5e186973973391da7fc111c0b6b0e247"
    mids = torch.from_numpy(pts.astype(float).mean(1) / 2**44)
    packet0 = (HERE / "observed.qeval").read_bytes()
    ids = torch.from_numpy(np.frombuffer(packet0[:1024],"<i8").copy())
    folder = HERE.parent / "head-conditioned/data"
    archive = folder / "lambada-1790-teacher.npy"
    assert sha(archive.read_bytes()) == "778913a7254d743c2d79ad5aa2f8cd44eb0a7413f9106f06c756a9308a492c59"
    z0 = torch.from_numpy(np.load(archive))
    assert packet(api["topk_of"], z0.log_softmax(-1)) == packet0
    qs = [torch.from_numpy(np.load(folder / f"lambada-1790-{n}.npy")).double().log_softmax(-1)
          for n in ("bartowski","mradermacher")]
    d = qs[1] - qs[0]
    subset = W[ids]
    B = torch.linalg.pinv(subset)
    target = z0[ids].double()
    norm0 = z0.double().logsumexp(0)
    gamma_meta = inspect(path,tensor_table=True)["output_norm.weight"]
    gains = torch.from_numpy(np.memmap(path,dtype="<f4",mode="c",offset=gamma_meta["offset"],shape=(576,))).double()

    def score(z):
        pk = packet(api["topk_of"], z.log_softmax(-1))
        count = int(np.count_nonzero(np.frombuffer(pk[1024:1536],"<u4") == np.frombuffer(packet0[1024:1536],"<u4")))
        return dict(record_sha256=sha(pk),same_full_bytes=(pk==packet0),same_ids=pk[:1024]==packet0[:1024],
                    matched_top_words=count, same_tail=pk[-4:]==packet0[-4:],
                    same_raw_top=int((z[ids]==z0[ids]).sum()),
                    contrast=float(z.double().softmax(-1) @ d))

    final = []
    for i, mid in enumerate(mids):
        h = mid + B @ (target - subset @ mid)
        g = (W @ h).softmax(-1) @ W
        n = g - B @ (subset @ g)
        n /= torch.linalg.vector_norm(n)
        for _ in range(6):
            z = W @ h
            h += n * ((norm0-z.logsumexp(0)) / (z.softmax(-1) @ (W @ n)))
        projectors = {
          "FP64 state and multiply, FP32 logits and log_softmax": lambda x: (W @ x).float(),
          "FP32 state, FP64 accumulation, FP32 logits and log_softmax": lambda x: (W @ x.float().double()).float(),
          "FP32 state, multiply and log_softmax": lambda x: W32 @ x.float(),
        }
        records = []
        for name, project in projectors.items():
            # Search a bounded line in the retained-row nullspace only for the normalizer.
            best = None
            best_h = None
            grid_count, unit = (18, 2.**-25) if narrow else (96, 2.**-23)
            for k in [0]+[sign*j for j in range(1,grid_count+1) for sign in (-1,1)]:
                trial = h + k * unit * n
                report = score(project(trial))
                key = (report["same_full_bytes"],report["matched_top_words"],report["same_raw_top"])
                if best is None or key > best[0]:
                    best = (key,k,report)
                    best_h=trial.clone()
                if report["same_full_bytes"]:
                    break
            # A bounded residual correction tests the ordinary CPU matvec when the wide accumulation succeeded.
            history=[]
            if name=="FP32 state, multiply and log_softmax" and not best[0][0]:
                v=best_h.clone()
                for j in range(99):
                    z=project(v)
                    rec=score(z)
                    key=(rec["same_full_bytes"],rec["matched_top_words"],rec["same_raw_top"])
                    if key>best[0]:
                        best=(key,j,rec);best_h=v.clone()
                    if j in (0,9,29,59,98):history.append([j,rec["matched_top_words"],rec["same_raw_top"]])
                    if rec["same_full_bytes"]:break
                    adjust=B @ (target-z[ids].double())
                    norm_error=norm0-z.double().logsumexp(0)
                    v += (0.55 if j<60 else 0.25) * (adjust+n*(norm_error-(z.double().softmax(-1)@(W@adjust)))/(z.double().softmax(-1)@(W@n)))
            # Bind the actual operand, using binary32 whenever that is what the timed projection consumed.
            operand=best_h if name.startswith("FP64 state") else best_h.float()
            bound=score(project(operand.double()))
            assert bound==best[2]
            records.append(dict(backend=name,operand_sha256=sha(operand.numpy().tobytes()),
                     ellipsoid=float(((operand.double()/gains)**2).sum()),observation=bound,search_trace=history))
            if bound["same_full_bytes"] and write_operands and not narrow:
                dtype="f64" if operand.dtype==torch.float64 else "f32"
                slug="wide" if "accumulation" in name else ("double" if dtype=="f64" else "single")
                (HERE/f"root-{i}-{slug}.{dtype}").write_bytes(operand.numpy().tobytes())
        final.append(records)
    return dict(source_row_sha256=sha(archive.read_bytes()),torch=str(torch.__version__),
                threads=torch.get_num_threads(),archived_record_sha256=sha(packet0),roots=final)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--output",type=Path)
    cli.add_argument("--narrow",action="store_true",help="Replay the first, shorter partition search.")
    cli.add_argument("--write-operands",action="store_true")
    args=cli.parse_args()
    data=json.dumps(measure(args.narrow,args.write_operands),indent=2)+"\n"
    if args.output:args.output.write_text(data,encoding="ascii",newline="\n")
    print(data,end="")
