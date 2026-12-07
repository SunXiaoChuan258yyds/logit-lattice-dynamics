"""Fresh-process check of both operands, with independent certified KL difference arithmetic."""
import argparse
import json
from pathlib import Path

import numpy as np

from probe import HERE, HC, BASE, encoded, file_sha, interval, parts, qeval, sha
from rank_native_gguf import inspect


def verify():
    head=BASE/"publisher-transfer/weights/smol135-teacher.gguf"
    whole=file_sha(head)
    assert whole=="f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57"
    meta=inspect(head)
    assert meta["sha256"]=="dbe321b43856cffd6920fc39ce1e9750556c3698aae47ca561652548d23dc2cd"
    data=np.memmap(head,mode="c",offset=meta["offset"],dtype="<f2",shape=tuple(meta["shape"]))
    torch,lib=qeval(BASE/"prospective-corpus/qeval-source.py")
    torch.set_num_threads(1)
    anchor=np.fromfile(HERE/"anchor.f32","<f4")
    indices=np.argsort(-np.abs(anchor),kind="stable")
    W=torch.from_numpy(data.astype(np.float32))
    blocks=[(k, W[:,k].contiguous()) for k in np.split(indices,[432])]
    observed=(HERE/"observed.qeval").read_bytes()
    assert len(observed)==1540 and sha(observed)=="d7cdd53e9f9092228b5775303ec36292fcb4056cd9040aba900fa9ec51f26030"
    locked=json.loads((HC/"candidate-rows.json").read_bytes())["models"]
    rows=[]
    for name in ("bartowski","mradermacher"):
        desc=locked[name]["rows"][1]
        path=HC/"data"/desc["row"]
        assert file_sha(path)==desc["row_sha256"]
        rows.append(np.load(path,allow_pickle=False).astype(np.float64))
    norm_a,norm_b=[parts(x)[2] for x in rows]
    offset=[np.nextafter(norm_a[0]-norm_b[1],-np.inf),np.nextafter(norm_a[1]-norm_b[0],np.inf)]
    diff=rows[1]-rows[0]
    original=np.load(HC/"data/lambada-1790-teacher.npy",allow_pickle=False)
    ids=np.frombuffer(observed[:1024],dtype="<i8")
    reports=[]
    for i in (0,1):
        operand=HERE/f"fp32_search.calibrated.{i}.f32"
        h=np.fromfile(operand,"<f4")
        assert h.shape==(576,)
        v=[torch.mv(matrix,torch.from_numpy(h[k])) for k,matrix in blocks]
        z=(v[0]+v[1]).numpy()
        assert z.dtype==np.float32
        record=encoded(z,torch,lib)
        assert record==observed==(HERE/f"fp32_search.calibrated.{i}.qeval").read_bytes()
        assert np.array_equal(z[ids],original[ids])
        bounds=interval(z.astype(np.float64),diff,offset)
        assert bounds[0]>.0001 if i==0 else bounds[1]<-.0001
        reports.append(dict(logits_sha256=sha(z.tobytes()),operand_sha256=file_sha(operand),
                            archived_1540_equal=record==observed,raw_top_equal=128,kl_difference_enclosure=bounds))
    return dict(roots=reports,whole_gguf_sha256=whole,head_tensor_sha256=meta["sha256"],archived_sha256=sha(observed),qeval_source_sha256=file_sha(BASE/"prospective-corpus/qeval-source.py"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    text=json.dumps(verify(),indent=2)+"\n"
    if args.out:args.out.write_bytes(text.encode())
    else:print(text)
