"""Post-reveal signed score-error decomposition for the two original three-file menus."""
import argparse
from itertools import combinations
import math
from pathlib import Path

import numpy as np

import readers as r

GROUPS = ("1", "2-10", "11-100", ">100")


def qrows(path, doc, indices, width, bits, rows_sha, receipt, torch, api, logits):
    k = r.topk_width(width, bits)
    r.require(receipt == dict(bytes=path.stat().st_size, sha256=r.digest(path), k=k), "Invalid qeval packet")
    with path.open("rb") as stream:
        if stream.read(r.WIRE.size) != r.document_header(f"SCQ{bits}".encode(), len(indices), width, rows_sha, doc):
            raise ValueError("Invalid qeval header")
        for idx in indices:
            ids = np.frombuffer(stream.read(8*k), "<i8").copy()
            lp = np.frombuffer(stream.read(4*k), "<f4").copy()
            mass = np.frombuffer(stream.read(4), "<f4").copy().reshape(())
            head = api["CachedPosition"](*[torch.from_numpy(x).unsqueeze(0) for x in (ids,lp,mass)])
            logq = {a:torch.from_numpy(arr[idx].copy()).unsqueeze(0).log_softmax(-1) for a,arr in logits.items()}
            losses = {a:float(api["topk_kl"](head, q)[0].item()) for a,q in logq.items()}
            if min(losses.values()) <= 0:
                raise ArithmeticError("Global qeval clamp may affect additive attribution")
            yield ids, np.exp(lp.astype(float)), {a:q.numpy()[0] for a,q in logq.items()}, losses
        if stream.read(1):
            raise ValueError("Trailing qeval bytes")


def buckets(first, total):
    pieces = [float(first[0]), float(first[1:10].sum()), float(first[10:100].sum())]
    return [*pieces, total-math.fsum(pieces)]


def run_family(work, family, torch, api):
    folder = work/family   # only the already-revealed initial draw
    width, rows, docs, row_sha = r.identity(folder, family)
    shape = (len(rows),width)
    zs, csha = r.checked_arrays(folder,r.NAMES,shape,row_sha,"candidates-capture.json")
    teacher,tsha = r.checked_arrays(folder,("teacher",),shape,row_sha,"teacher-capture.json")
    packets = folder/"packets"
    index = r.read(packets/"packets.json")
    forecasts = r.read(r.HERE/"records"/(family+"-forecast.json"))
    dense = r.read(work/"dense.json")["families"][family]["scopes"]["all"]["kl"]
    r.require(forecasts["candidate_sha256"]==csha and forecasts["packets_sha256"]==r.digest(packets/"packets.json")
              and index["teacher_sha256"]==tsha["teacher"] and index["rows_sha256"]==row_sha, "Initial bindings differ")
    moments = {}
    for doc, indices in docs.items():
        receipt = index["docs"][doc]
        for bits,headers,codes in r.native_rows(packets,doc,len(indices),width,row_sha,receipt["native"]):
            qread = qrows(packets/f"{doc}.q{bits}",doc,indices,width,bits,row_sha,receipt["topk"][str(bits)],torch,api,zs)
            for j,(ids,wq,student,qloss) in enumerate(qread):
                idx = indices[j]
                t = teacher["teacher"][idx]
                head = np.argsort(-t,kind="stable")[:100]  # token ID breaks exact FP32 logit ties
                prob = np.exp(r.normalized(t))
                order = np.argsort(ids)
                raw = np.searchsorted(ids[order],head)
                if np.any(raw >= len(order)) or not np.array_equal(ids[order[raw]],head):
                    raise ArithmeticError("A dense top-100 ID is missing from the physical qeval head")
                topweights = wq[order[raw]]
                scale = float(headers[j,0])
                box = r.PeakBox(scale,codes[j],bits)
                if box.lo is None:
                    pmid = np.full(width,1/width)
                else:
                    lo,hi = r.weight_table(scale,bits)
                    pmid = lo[codes[j]]+hi[codes[j]]
                    pmid /= pmid.sum()
                logs = {a:r.normalized(v[idx]) for a,v in zs.items()}
                for a,b in combinations(r.NAMES,2):
                    delta = logs[b] - logs[a]
                    truth = float(np.sum(prob*delta))
                    nterms = (pmid-prob)*delta
                    ntotal = float(nterms.sum())
                    qtotal = qloss[a]-qloss[b]-truth
                    topq = topweights*(student[b][head].astype(float)-student[a][head].astype(float))-prob[head]*delta[head]
                    for method,total,top in (("midpoint",ntotal,nterms[head]),("matched_qeval",qtotal,topq)):
                        key = (bits,method,a,b)
                        moments.setdefault(key,[]).append((truth,total,buckets(top,total)))
    result = {}
    max_residual = 0.
    for (bits,method,a,b), values in moments.items():
        pts = forecasts["scopes"]["all"]["tiers"][str(bits)]["points"][method]
        certified_truth = dense[a]-dense[b]
        expected_error = pts[a]-pts[b]-certified_truth
        vs = [r.mean([x[2][g] for x in values]) for g in range(4)]
        residual = max(abs(math.fsum(vs)-expected_error),abs(r.mean([x[0] for x in values])-certified_truth))
        if residual > 2e-12 or len(values)!=24:
            raise ArithmeticError(f"Could not reproduce published point/dense differences: {family} {bits} {a}/{b} {residual}")
        max_residual = max(max_residual,residual)
        dest = result.setdefault(str(bits),{}).setdefault(method,{})
        dest[a+"/"+b] = dict(dense_gap=certified_truth, point_gap=pts[a]-pts[b],
                             signed_error=expected_error, signed_bins=dict(zip(GROUPS,vs)),
                             signed_top={str(cut):math.fsum(vs[:k+1]) for k,cut in enumerate((1,10,100))})
    return dict(packets_sha256=r.digest(packets/"packets.json"), forecast_sha256=r.digest(r.HERE/"records"/(family+"-forecast.json")),
                rows_sha256=row_sha, teacher_sha256=tsha["teacher"], candidate_sha256=csha,
                max_reconciliation_residual=max_residual, tiers=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=r.BASE/"selfrun-common-input")
    p.add_argument("--output",type=Path,default=r.HERE/"records/token-attribution.json")
    args = p.parse_args()
    torch, api = r.qeval(r.QEV)
    families = {f:run_family(args.work,f,torch,api) for f in r.FAMILIES}
    r.save(args.output,dict(families=families, scope="post-reveal; two initial 24-row menus only",
          sign="(point loss of A minus B) minus (dense loss of A minus B), in mean nats per position",
          rank="Within each row sort the original teacher logits descending; break ties by ascending token ID.",
          qeval_tail="All dense top-100 IDs are in each physical qeval head. The >100 bin includes its unallocated aggregate tail.",
          script_sha256=r.digest(Path(__file__)), dense_sha256=r.digest(args.work/"dense.json")))
    print(args.output)
