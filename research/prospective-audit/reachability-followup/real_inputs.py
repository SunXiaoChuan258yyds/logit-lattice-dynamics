"""Check physical records on authentic token prefixes, continuous input edits, and one small same-head collision."""
import argparse
import ctypes as C
from decimal import Decimal, localcontext
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
from probe import BASE,HERE,HC,STUDY,load_case,sha,file_sha,select,Runtime,Model,Projection
from certificate import writer
from rank_native_api import Batch
from rank_native_gguf import inspect

def decimal_move(x,y,d):
    # Each exponent argument is an exact binary32 difference. Decimal.exp is correctly rounded.
    # With 60 significant digits 49152 additions and |d|<128 leave >40 guard digits.
    assert max(float(abs(d).max()),float(np.ptp(x)),float(np.ptp(y)))<128
    with localcontext() as ctx:
        ctx.prec=60
        basepk=Decimal.from_float(float(x.max()))
        cache={}
        def means(z):
            denom=Decimal(0);numer=Decimal(0)
            for zi,di in zip(z,d):
                zz=float(zi)
                if zz not in cache:cache[zz]=(Decimal.from_float(zz)-basepk).exp()
                prob=cache[zz]
                denom+=prob;numer+=prob*Decimal.from_float(float(di))
            return numer/denom
        delta=means(y)-means(x)
        return [str(delta-Decimal("1e-38")),str(delta+Decimal("1e-38"))]

def finite_context_table(encode):
    registry=json.loads((STUDY/"publisher-transfer/raw-index.json").read_bytes())["files"]
    records=[]
    for corpus in ("lambada","wiki"):
        rel="smol135/packets/"+corpus+"/"
        packets=(BASE/"publisher-transfer"/rel/"qeval.bin").read_bytes()
        meta=(BASE/"publisher-transfer"/rel/"meta.json").read_bytes()
        assert sha(meta)==registry[rel+"meta.json"]["sha256"]
        assert sha(packets)==registry[rel+"qeval.bin"]["sha256"]
        for i,row in enumerate(json.loads(meta)["rows"]):
            name=f"smol135/capture/smol135-teacher/{row['id']}.npy"
            path=BASE/"publisher-transfer"/name
            assert file_sha(path)==registry[name]["sha256"]
            packet=encode(np.load(path,allow_pickle=False)[0])
            assert packet==packets[1540*i:1540*(i+1)]
            records.append((corpus,row["id"],packet))
    ordered=[r[2] for r in records]
    # Set membership compares full values, without relying on cryptographic collision resistance.
    return dict(prefix_count=len(ordered),complete_payloads=len(set(ordered)),
                distinct_ordered_top_ids=len(set(p[:1024] for p in ordered)),
                pair_comparisons=len(ordered)*(len(ordered)-1)//2,packets_in_order_sha256=sha(b"".join(ordered)))

def one_embedding_forward(model,embs):
    x=np.ascontiguousarray(embs,dtype="<f4")
    flags=np.zeros(len(x),dtype=np.int8);flags[-1]=1
    handle=model.api.get_memory(model.context)
    model.api.memory_clear(handle,True)
    arg=Batch(len(x),None,x.ctypes.data,None,None,None,flags.ctypes.data)
    if model.api.decode(model.context,arg)!=0:raise RuntimeError("Continuous-input forward failed")
    raw=model.api.get_logits_ith(model.context,len(x)-1)
    if not raw:raise RuntimeError("Missing logits from input-embedding batch")
    return np.ctypeslib.as_array(raw,shape=(model.v,)).copy()

def run(out):
    row,d,off,path,mm,_=load_case()
    _,contexts=select(BASE/"external-tasks/lambada.parquet",BASE/"publisher-transfer/wiki.parquet")
    runtime=Runtime(BASE/"native-cache/bin")
    model=Model(runtime,path,threads=4,context_size=86,embeddings=False)
    proj=Projection(BASE/"native-cache/bin",path,mm.info,batch=1)
    try:
        with writer() as (encode,version):
            ctable=finite_context_table(encode)
            h=np.fromfile(HERE/"anchor.f32","<f4");assert len(h)==576
            x=h.copy();x[161]=0.;y=x.copy();y[161]=-2.**-24
            z0=proj(x[None,:])[0];z1=proj(y[None,:])[0]
            pk=encode(z0);assert encode(z1)==pk
            strong=next(i for i in json.loads((HERE/"certified.json").read_bytes())["small_coordinate_nontrivial_hits"]
                        if i["component"]==161 and i["subnormal_units"]==-1)
            assert sha(pk)==strong["packet_sha256"] and sha(z0.tobytes())==strong["base_row_sha256"] and sha(z1.tobytes())==strong["alternative_row_sha256"]
            dec=decimal_move(z0,z1,d)
            assert Decimal(dec[0])>Decimal("3.7e-10")
            (out/"micro.qeval").write_bytes(pk)
            x=h.copy();x[2]=0.;y=x.copy();y[2]=2.**-24
            gz=inspect(path,tensor_table=True)['output_norm.weight']
            gamma=np.memmap(path,'<f4','r',offset=gz['offset'],shape=(576,))
            Q=Fraction.from_float
            rms=max(sum((Q(float(v))/Q(float(g)))**2 for v,g in zip(xv,gamma)) for xv in (x,y))
            assert rms<Fraction(57599995,100000)
            zx,zy=proj(x[None,:])[0],proj(y[None,:])[0]
            pk2=encode(zx);assert encode(zy)==pk2 and np.ptp(zy.astype(float)-zx)>0
            dv2=decimal_move(zx,zy,d)
            assert Decimal(dv2[0])>Decimal('2.8e-10')
            micro_inside=dict(component=2,subnormal_units=1,post_rms_squared_norm_strict_upper=575.99995,
                              packet_sha256=sha(pk2),base_sha256=sha(zx.tobytes()),alternate_sha256=sha(zy.tobytes()),delta_contrast=dv2)
            ids=model.tokens(contexts[1])
            assert sha(np.asarray(ids,"<i4").tobytes())==row["ids_sha256"]
            expected=np.load(HC/"data"/row["row"],allow_pickle=False)
            token_row=model.decode(ids,[len(ids)])[0][0]
            token_packet=encode(token_row)
            assert np.array_equal(token_row,expected)
            sequence=mm.rows(ids).astype("<f4")
            direct=one_embedding_forward(model,sequence)
            base=encode(direct)
            tests=[]
            for pos in (0,len(ids)-1):
                indices=np.argsort(np.abs(sequence[pos]),kind="stable")[:2]
                for i in indices:
                    for kind,mul in [('f16_subnormal',v) for v in (-1,1,8,64)]+[('f32_ulp',v) for v in (-64,-4,-1,1,4,64)]:
                        changed=sequence.copy()
                        unit=2.**-24 if kind=='f16_subnormal' else float(abs(np.spacing(sequence[pos,i])))
                        changed[pos,i]=np.float32(float(changed[pos,i])+mul*unit)
                        assert changed[pos,i]!=sequence[pos,i]
                        outrow=one_embedding_forward(model,changed)
                        alt=encode(outrow)
                        tests.append(dict(token_position=pos,component=int(i),step_unit=kind,multiple=mul,step=float(mul*unit),
                                          changed_dense_logits=int(np.count_nonzero(direct!=outrow)),identical_qeval=base==alt,
                                          changed_retained_lp_words=int(np.count_nonzero(np.frombuffer(base[1024:1536],"<u4")!=
                                                                                        np.frombuffer(alt[1024:1536],"<u4"))),
                                          equal_ids=base[:1024]==alt[:1024],full_record_sha256=sha(alt)))
            result=dict(independent_terminal_micro_move=dec,micro_payload_sha256=sha(pk),interior_terminal_micro=micro_inside,checkpoints_on_known_prompts=ctable,
                token_forward_matches_archived_row=True,token_packet_sha256=sha(token_packet),physical_input_embedding_shape=list(sequence.shape),
                continuous_feed_of_token_embedding_matches_token_logits=bool(np.array_equal(token_row,direct)),continuous_feed_baseline_sha256=sha(base),
                continuous_embedding_trials=tests,model_sha256=file_sha(path),pytorch=version)
            (out/"input-checks.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8",newline="\n")
            print(json.dumps(dict(table=ctable,micro_move=dec,token_match=True,embedding_token_match=result["continuous_feed_of_token_embedding_matches_token_logits"],
                       continuous_trials=len(tests),nontrivial=sum(t["identical_qeval"] and t["changed_dense_logits"]>0 for t in tests))))
    finally:
        proj.close()
        model.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=HERE);run(p.parse_args().out)
