"""Rebuild the two physical witness rows and measure tail transport and normalizer sensitivity."""
import importlib.util
import math

from study import (HERE, RAW, STUDY, getrows, matrix, np, partitions, r, read, runtime, save)
from qeval_bounds import Row, exp_bounds, physical, prepare_pair


def details():
    witness = read(HERE/"witness.json")
    fam,d = witness["family"],witness["document"]
    a,b = witness["menu"]
    pred = read(HERE/"prediction.json")
    frame = read(HERE/"frame.json")[fam]
    seal = pred["documents"][fam][d]["seal"]
    rows = getrows(fam,"pure",d,frame,seal)
    j = [x["id"] for x in frame["rows"]["documents"]].index(d)
    ix = slice(2*j,2*j+2)
    ref = matrix(fam,"teacher",read(HERE/"teacher-capture.json"))[ix]
    cap = read(HERE/"candidates-capture.json")
    arrays = {n:matrix(fam,n,cap)[ix] for n in (a,b)}
    prefix = STUDY/"heldout-layout/real-menu-witness/search.py"
    spec = importlib.util.spec_from_file_location("physical_search",prefix)
    search = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(search)
    radii = [0.001,0.004,0.016,0.064,0.125,0.25,0.5]
    sensitivity = {str(delta):[] for delta in radii}
    report,blocks,ideal_bounds = [],[],[]
    parts = partitions(arrays)
    for i,(ids,lp,tail) in enumerate(rows):
        contrast = arrays[a][i].astype(float)-arrays[b][i].astype(float)
        order = search.ordered(ref[i],ids,contrast)
        z = search.construct(ref[i],ids,order,witness["recipe"][i]["recipe"])
        blocks.append(z)
        p,q = (np.exp(r.normalized(x)) for x in (ref[i],z))
        tailp,tailq = [math.fsum(v[order]) for v in (p,q)]
        moved = 0.5*math.fsum(np.abs(p[order]-q[order]))
        c = -float(lp[0])
        norm = []
        for x in (ref[i],z):
            lo,hi = r.certified_softmax(x.astype(float)-float(x.max()))[2]
            norm.append([lo-c,hi-c])
        report.append(dict(source_tail_mass=tailp,other_tail_mass=tailq,tail_half_l1=moved,
                           half_l1_over_source_tail=moved/tailp,conditional_tail_tv=0.5*math.fsum(np.abs(p[order]/tailp-q[order]/tailq)),
                           whole_tv=0.5*math.fsum(np.abs(p-q)),changed_tail_logit_coordinates=int(np.count_nonzero(ref[i,order]!=z[order])),
                           omitted_coordinates=len(order),normalizer_minus_recorded_peak=[norm[0],norm[1]]))
        box = physical(ids,lp,tail,len(p),"offset")
        test = prepare_pair(arrays[a][i],arrays[b][i],parts[a][i],parts[b][i])
        # Exact head probabilities and their ranking, irrespective of how the unobserved
        # mass is assigned. Ties use the actual stored membership. Enclose as in ideal().
        assert ref[i,ids].min() >= ref[i,order].max()
        exact,err,_ = r.certified_softmax(ref[i])
        lo = np.maximum(0.,np.nextafter(exact[ids]*(1.-2*err)-2**-700,-np.inf))
        hi = np.minimum(1.,np.nextafter(exact[ids]*(1.+2*err)+2**-700,np.inf))
        cap = float(hi[np.argmin(ref[i,ids])])
        ideal_bounds.append(Row(len(p),ids,lo,hi,cap,1.,1.).pair(test))
        for delta in radii:
            lower = max(1.,float(exp_bounds(np.array([math.nextafter(c-delta,-math.inf)]))[0][0]))
            upper = min(float(len(p)),float(exp_bounds(np.array([math.nextafter(c+delta,math.inf)]))[1][0]))
            new = Row(len(p),ids,box.lower[ids],box.upper[ids],box.upper[order[0]],lower,upper)
            sensitivity[str(delta)].append(new.pair(test))
    assert search.sha(np.stack(blocks).tobytes()) == witness["outcomes"]["alternative"]["teacher_rows_sha256"]
    return dict(rows=report, ideal_exact_head_bounds=r.intervals(ideal_bounds),
                conditional_document_bounds={k:r.intervals(v) for k,v in sensitivity.items()},
                note="Conditional only: delta bounds the row's absolute log-normalizer error after max-centering. No new producer guarantee on V=50304 is asserted.")


if __name__=="__main__":
    save(HERE/"witness-detail.json",details())

