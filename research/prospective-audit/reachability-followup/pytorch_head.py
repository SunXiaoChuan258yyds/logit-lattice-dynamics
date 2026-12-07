"""Measure the released sparse writer on the same fixed head with two CPU precisions."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "experiments")]
from released_readers import qeval
from rank_native_gguf import inspect

def packet(writer, logp):
    p = writer(logp, 128)
    return (p.ids.numpy().astype("<i8").tobytes() + p.logprobs.numpy().astype("<f4").tobytes()
            + p.tail.numpy().astype("<f4").tobytes())

def sha(x):
    return hashlib.sha256(x).hexdigest()

def run():
    source = ROOT.parent / "prospective-corpus/qeval-source.py"
    assert sha(source.read_bytes()) == "00896ec22cc74f90974b049dfd50fd69ccd371ed8c0833472cfe5232b9438f01"
    torch, lib = qeval(source)
    torch.set_num_threads(2)
    path = ROOT.parent / "publisher-transfer/weights/smol135-teacher.gguf"
    info = inspect(path)
    assert info["sha256"] == "dbe321b43856cffd6920fc39ce1e9750556c3698aae47ca561652548d23dc2cd"
    raw = np.memmap(path, dtype="<f2", mode="c", offset=info["offset"], shape=tuple(info["shape"]))
    pts = np.fromfile(HERE / "rms-brackets.i64", "<i8").reshape(2,2,576)
    assert sha(pts.tobytes()) == "119335df341235012808b90d26456f8d5e186973973391da7fc111c0b6b0e247"
    mid = torch.from_numpy(pts.astype(np.float64).mean(1) / 2**44)
    ref = (HERE / "observed.qeval").read_bytes()
    qs = [torch.from_numpy(np.load(HERE.parent / "head-conditioned" / "data" / f"lambada-1790-{n}.npy")).double().log_softmax(-1)
          for n in ("bartowski","mradermacher")]
    trials = []
    for dtype in (torch.float32, torch.float64):
        W = torch.from_numpy(raw).to(dtype)
        runs = []
        for h in mid:
            z = W @ h.to(dtype)
            logp = z.log_softmax(-1)
            pk = packet(lib["topk_of"], logp)
            p = z.double().softmax(-1)
            runs.append(dict(packet_sha256=sha(pk), equal_archived_bytes=pk==ref, equal_ids=pk[:1024]==ref[:1024],
                             equal_logps=int(np.count_nonzero(np.frombuffer(pk[1024:1536],"<u4")==np.frombuffer(ref[1024:1536],"<u4"))),
                             equal_tail=pk[-4:]==ref[-4:], contrast=float(p@(qs[1]-qs[0])), logits_sha256=sha(z.numpy().tobytes())))
        trials.append(dict(dtype=str(dtype), roots=runs, pair_bytes_equal=runs[0]["packet_sha256"]==runs[1]["packet_sha256"]))
    return dict(torch=str(torch.__version__),threads=torch.get_num_threads(), source_sha256=sha(source.read_bytes()),
                head_sha256=info["sha256"], observed_sha256=sha(ref),trials=trials)

if __name__ == "__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    result=json.dumps(run(),indent=2)+"\n"
    if args.output:args.output.write_text(result,encoding="ascii",newline="\n")
    print(result,end="")
