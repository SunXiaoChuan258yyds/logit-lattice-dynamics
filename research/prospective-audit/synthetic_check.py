"""Exercise the prediction seal and reveal on synthetic arrays only."""
import json
import tempfile
from pathlib import Path

import numpy as np

import combine
import predict
import reveal
from market_score import certificate_packet


def run(temp):
    # For 513 equal logits, 2**40 has remainder 16 modulo 513.
    # Fixing all 512 head masses at their floors leaves 15 ticks beyond the
    # physical single-tail cap. The point distribution assigns the residual
    # to the only tail token, while the strict envelope keeps its original cap.
    flat=np.zeros(513,dtype="<f4")
    pkt=certificate_packet(flat,512)
    remain=1.-float(pkt["ticks"].sum())/predict.SCALE
    cap=(int(pkt["ticks"][-1])+1)/predict.SCALE
    assert round((remain-cap)*predict.SCALE)==15
    z=np.stack([flat,np.arange(513,dtype=float)/1000,-np.arange(513,dtype=float)/2000])
    scores=predict.point_scores(pkt,z)
    for method in ("geometric","arithmetic","single_by_id"):
        np.testing.assert_allclose(scores[method],scores["uniform"],rtol=0,atol=3.e-15)
    upper=predict.row_pair_ticks(pkt,z)
    true_p=np.full(513,1./513)
    exact=-predict.normalized(z)@true_p
    assert np.all((exact[:,None]-exact[None,:])*predict.SCALE<=upper+.02)
    reports=[]
    for family_index in range(2):
        root=temp/str(family_index)
        root.mkdir()
        rng=np.random.default_rng(500+family_index)
        rows=[dict(corpus=source,id=str(i),position=p) for source in ("A","B") for i in range(3)
              for p in (64,80,96,112)]
        names=["b","c","a"]
        valid=540
        z=rng.normal(size=(len(rows),valid)).astype("<f4")
        meta={"family":str(family_index),"valid":valid,"names":names,"rows":rows,"positions":[64,80,96,112],
              "context":128,"backend":"cpu","tokenizer_input_rows":6,
              "distinct_tensor_candidates":{name:predict.hashlib.sha256(name.encode()).hexdigest() for name in names}}
        predict.dump(root/"meta.json",meta)
        np.stack([certificate_packet(row,512) for row in z]).tofile(root/"head512.bin")
        arrays={}
        for j,name in enumerate(names):
            arrays[name]=(z+rng.normal(scale=.04*(j+1),size=z.shape)).astype("<f4")
            np.save(root/(name+".npy"),arrays[name])
        out=root/"published"
        predict.run(root,out)
        sealed=out/"predictions.json"
        sha=predict.digest(sealed)
        # At this point a dense NPY has never existed in the capture.
        try:
            reveal.run(root,sealed,"0"*64,root/"bad")
        except ValueError as exc:
            assert "SHA-256 mismatch" in str(exc)
        else:
            raise AssertionError("Unsealed dense outcome was accepted")
        np.save(root/"teacher.npy",z)
        result_dir=root/"result"
        reveal.run(root,sealed,sha,result_dir)
        reports.append(result_dir/"report.json")
        got=json.loads(reports[-1].read_bytes())
        pred=json.loads(sealed.read_bytes())
        order=got["names"]
        for source,details in got["cells"].items():
            dense=np.array(details["per_doc_dense_kl"])
            measures=[]
            for doc in details["doc_ids"]:
                indices=[j for j,r in enumerate(rows) if (r["corpus"],r["id"])==(source,doc)]
                t=z[indices].astype(float)
                teacher_p=np.exp(t-t.max(1,keepdims=True))
                teacher_p/=teacher_p.sum(1,keepdims=True)
                scores=[]
                for name in order:
                    cand=arrays[name][indices].astype(float)
                    cand_p=np.exp(cand-cand.max(1,keepdims=True))
                    cand_p/=cand_p.sum(1,keepdims=True)
                    scores.append(np.sum(teacher_p*np.log(teacher_p/cand_p),axis=1).mean())
                measures.append(scores)
            np.testing.assert_allclose(dense,measures,atol=2.e-14,rtol=0.)
            upper=np.array(pred["cells"][source]["upper_ticks"])
            opened=np.array(details["opened_upper_ticks"])
            for j,k in np.ndindex(len(order),len(order)):
                gap=(dense[:,j]-dense[:,k])*4*predict.SCALE
                assert np.all(gap<=upper[:,j,k]+.02)
                assert np.all(gap<=opened[:,j,k]+.02)
            priority=[details["doc_ids"].index(d) for d in details["order"]]
            c=order.index(details["initial"])
            for budget in range(len(priority)+1):
                remaining=set(priority[budget:])
                vec=np.array([sum(upper[i,c,j] if i in remaining else opened[i,c,j] for i in range(len(priority))) for j in range(len(order))])
                np.testing.assert_array_equal(vec,details["upper_regret_ticks_by_rival"][budget])
        assert got["bootstrap"]["draws"]==10000
    all_four=combine.combine(reports,temp/"four")
    assert len(all_four["family_accuracy_results"])==2
    assert predict.first(np.array([[[0,3],[-3,0]],[[0,1],[-1,0]]]),0,0)==2


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="synthetic-audit-only-") as folder:
        run(Path(folder))
    print("Passed synthetic formula, isolation, paid-count, digest and four-cell checks.")
