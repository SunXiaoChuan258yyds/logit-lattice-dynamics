"""Fixed-budget finite-population designs for the verified 20,480-row Qwen panel."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from rank_public_transfer import ROOT, VALID, csv_out, sha
from reference_stream import CAP, KS, LOCK, METHODS, N, write_json


DENSE=4*VALID
INDEX=4
SPARSE=6*512+4
SAMPLES=10000
SEED=20261208
COLS=("A","B","gap")


def allocation(total, strata):
    return [total//strata+(i<total%strata) for i in range(strata)]


def endpoints(a,b):
    return np.stack((a,b,a-b),axis=-1)


def design_draws(residual,baseline,units,block_size,stratify,rng):
    """Sample N distinct reporting units by stratum; reuse their IDs across endpoints."""
    view=residual.reshape(10,2048//block_size,block_size,3).mean(axis=2)
    if not stratify:
        view=view.reshape(1,-1,3)
    counts=allocation(units,len(view))
    if min(counts)<1:
        raise ValueError("all finite strata must have positive inclusion probability")
    draws=np.broadcast_to(baseline,(SAMPLES,3)).copy()
    variance=np.zeros(3)
    key=hashlib.sha256()
    for block_rows,n in zip(view,counts):
        total=len(block_rows)
        choice=np.stack([rng.choice(total,size=n,replace=False) for _ in range(SAMPLES)])
        key.update(choice.astype("<i4").tobytes())
        W=1/len(view)
        draws+=W*block_rows[choice].mean(axis=1)
        variance+=W**2*(1-n/total)*block_rows.var(axis=0,ddof=1)/n
    return draws,np.sqrt(variance),counts,key.hexdigest()


def population(out):
    audit=json.loads((out/"source-verification.json").read_bytes())
    raw=(out/"rows.csv").read_bytes()
    if audit["protocol"]!=LOCK or sha(raw)!=audit["rows_sha256"] or audit["scored_rows"]!=N:
        raise ValueError("unverified full row table")
    with (out/"rows.csv").open(encoding="ascii",newline="") as f:
        dataset=list(csv.DictReader(f))
    if [(int(r["case"]),int(r["position"])) for r in dataset]!=[(i,j) for i in range(10) for j in range(2048)]:
        raise ValueError("source population incomplete")
    values={}
    for m in METHODS:
        a,b=([float(r[f"{m}_{s}"]) for r in dataset] for s in ("A","B"))
        values[m]=endpoints(np.asarray(a),np.asarray(b)).reshape(10,2048,3)
    return values


def run(out, prior):
    values=population(out)
    truth=values["dense"]
    true=truth.mean(axis=(0,1))
    if true[2]==0:
        raise ValueError("true tie requires separate decision accounting")
    sparse=values["k512"]
    base=sparse.mean(axis=(0,1))
    row_count=CAP//(DENSE+INDEX)
    audit_count=(CAP-N*SPARSE)//(DENSE+INDEX)
    methods=[
        ("dense_individual",row_count,1,True,False,"frozen"),
        ("mixed_individual",audit_count,1,True,True,"frozen"),
        ("dense_contiguous",row_count//8,8,True,False,"frozen"),
        ("dense_eight_blocks_srs",audit_count//8,8,False,False,"frozen fallback, dense observations only"),
        ("mixed_eight_blocks_srs",audit_count//8,8,False,True,"supplement, shared global block design"),
    ]
    roi=np.random.Generator(np.random.PCG64(SEED))
    stats,packed={},{}
    ledger=[]
    def describe(name,draws,rmse,bias,status,design,sparse_budget,dense_count,counts,key=""):
        costs=sparse_budget+dense_count*(DENSE+INDEX)
        if costs>CAP:
            raise ValueError("design exceeds cap")
        ledger.append(dict(design=name,status=status,unit=design,allocation=" ".join(map(str,counts)),
                           dense_rows=dense_count,dense_value_bytes=dense_count*DENSE,
                           dense_index_bytes=dense_count*INDEX,sparse_bytes=sparse_budget,
                           candidate_positions_per_checkpoint=N if sparse_budget else dense_count,
                           charged_bytes=costs,cap=CAP,slack=CAP-costs,draw_index_sha256=key))
        gaps=draws[:,2]
        correct=float(np.mean(gaps*true[2]>0))
        wrong=float(np.mean(gaps*true[2]<0))
        record=dict(design=name,status=status,draws=len(draws),p_correct=correct,
                    p_wrong=wrong,p_tie=float(np.mean(gaps==0)),mean_regret=wrong*abs(true[2]))
        if len(draws)>1:
            # Monte Carlo precision for this design frequency on the fixed population.
            n=len(draws)
            z=1.959963984540054
            den=1+z*z/n
            center=(correct+z*z/(2*n))/den
            radius=z*np.sqrt(correct*(1-correct)/n+z*z/(4*n*n))/den
            record.update(p_correct_mc_lo95=max(0.,center-radius),p_correct_mc_hi95=min(1.,center+radius))
        else:
            record.update(p_correct_mc_lo95=correct,p_correct_mc_hi95=correct)
        for col,label in enumerate(COLS):
            diff=draws[:,col]-true[col]
            record.update({f"{label}_target":true[col],f"{label}_estimate_mean":draws[:,col].mean(),
                           f"{label}_design_bias":bias[col],f"{label}_analytic_rmse":rmse[col],
                           f"{label}_empirical_rmse":float(np.sqrt(np.mean(diff**2)))})
        stats[name]=record
        packed[name]=draws
    global_draw_state=None
    for name,units,bs,strat,mixed,status in methods:
        if name=="dense_eight_blocks_srs":
            global_draw_state=roi.bit_generator.state
        if name=="mixed_eight_blocks_srs":
            roi.bit_generator.state=global_draw_state
        baseline=base if mixed else np.zeros(3)
        residual=truth-sparse if mixed else truth
        draws,rmse,counts,key=design_draws(residual,baseline,units,bs,strat,roi)
        describe(name,draws,rmse,np.zeros(3),status,
                 "position" if bs==1 else ("8 contiguous, window-stratified" if strat else "8 contiguous, overall SRS"),
                 N*SPARSE if mixed else 0,units*bs,counts,key)
    for k in KS[:2]:
        proxy=values[f"k{k}"].mean(axis=(0,1))
        err=proxy-true
        describe(f"sparse_k{k}_all",proxy[None,:],np.abs(err),err,"frozen","complete inventory",N*(6*k+4),0,[])
    csv_out(out/"budget-designs.csv",list(stats.values()))
    csv_out(out/"budget-ledger.csv",ledger)
    np.savez_compressed(out/"budget-draws.npz",**packed)
    fullrows,cases=[],[]
    with (prior/"population-estimates.csv").open(encoding="utf8",newline="") as f:
        previous={r["method"]:r for r in csv.DictReader(f) if r["vocab"]=="valid"}
    for method,data in values.items():
        A,B,g=data.mean(axis=(0,1))
        old=previous.get(dict(dense="dense_fp64",llama="llama_uint16").get(method,"mlx_"+method))
        line=dict(method=method,A=A,B=B,gap=g,bias_vs_dense=g-true[2],winner="B" if g>0 else ("A" if g<0 else "tie"),
                  public_fp32_A="",public_fp32_B="",public_fp32_gap="",public_minus_linear="",
                  earlier_estimate="",earlier_lo95="",earlier_hi95="",inside_earlier_interval="")
        if method.startswith("k"):
            A32=float(np.ascontiguousarray(data[:,:,0],dtype="f4").mean())
            B32=float(np.ascontiguousarray(data[:,:,1],dtype="f4").mean())
            line.update(public_fp32_A=A32,public_fp32_B=B32,public_fp32_gap=A32-B32,public_minus_linear=A32-B32-g)
        if old:
            lo,hi=float(old["lo95"]),float(old["hi95"])
            line.update(earlier_estimate=old["adjusted_gap"],earlier_lo95=lo,earlier_hi95=hi,
                        inside_earlier_interval=(int(lo<=g<=hi) if method!="dense" else int(abs(g-lo)<1e-12)))
        fullrows.append(line)
        for c in range(10):
            m=data[c].mean(axis=0)
            cases.append(dict(case=c,method=method,A=m[0],B=m[1],gap=m[2]))
    csv_out(out/"population.csv",fullrows)
    csv_out(out/"case-means.csv",cases)
    dense,mixed=stats["dense_individual"],stats["mixed_individual"]
    ratio=dense["gap_analytic_rmse"]/mixed["gap_analytic_rmse"]
    gain=mixed["p_correct"]-dense["p_correct"]
    budget_winner=stats[f"sparse_k{KS[1]}_all"]["p_correct"]
    write_json(out/"budget-audit.json",dict(protocol=LOCK,cap=CAP,teacher_width=VALID,positions=N,
               dense_value_cost=DENSE,sampled_index_cost=INDEX,sparse_k512_cost=SPARSE,k_budget=KS[1],
               samples=SAMPLES,seed=SEED,bit_generator="PCG64",rmse_factor=float(ratio),
               correct_choice_gain=float(gain),rmse_forecast=bool(ratio>=10),choice_gain_forecast=bool(gain>=.15),
               budget_matched_winner_forecast=bool(budget_winner==1),numpy=np.__version__,
               endpoint_columns=list(COLS),public_source="clipped FP32 row scores, mean differences accumulated in FP64"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"results/reference-storage")
    p.add_argument("--prior",type=Path,default=ROOT/"results/rank-public-transfer")
    a=p.parse_args()
    run(a.out,a.prior)
