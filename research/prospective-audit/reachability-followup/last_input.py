"""Fixed 66-token prefix, local continuation from the actual next input embedding."""
from pathlib import Path
import argparse
import ctypes as C
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import numpy as np
from singleton_decode import HERE,STUDY,ROOT,BASE,metadata,Decoder,sha,inspect,digest_file,qeval,packet

def fetch_ids(dest):
    sys.path.insert(0,str(STUDY/"head-conditioned"))
    from select_documents import select
    from rank_native_api import Runtime,Model
    _,texts=select(BASE/"external-tasks/lambada.parquet",BASE/"publisher-transfer/wiki.parquet")
    runtime=Runtime(BASE/"native-cache/bin")
    model=Model(runtime,BASE/"publisher-transfer/weights/smol135-teacher.gguf",threads=2,embeddings=False,context_size=86)
    try:b=np.asarray(model.tokens(texts[1]),"<i4").tobytes()
    finally:model.close()
    assert sha(b)=="131a7138f6c023e36a25b9fc31a6dced26b845cb892cebdde1fb699c43b31edc"
    dest.write_bytes(b)

class LastInput:
    def __init__(self,model,W,gamma,ids,theta):
        t=model.t
        self.t=t;self.model=model;self.W=W;self.gamma=gamma
        self.ids=ids;self.seq=len(ids)-1
        freq=theta**(-t.arange(0.,64.,2,dtype=t.float64)/64)
        theta=t.arange(len(ids),dtype=t.float64)[:,None]*freq
        self.cs=theta.cos();self.sn=theta.sin()
        x=W[ids[:-1]].clone()
        self.prefix=[]
        for i in range(30):
            w=model.layer(i)
            n=model.norm(x,w["attn_norm"])
            q=self.rotate((n@w["attn_q"].T).reshape(-1,9,64),True)
            k=self.rotate((n@w["attn_k"].T).reshape(-1,3,64),True).repeat_interleave(3,dim=1)
            v=(n@w["attn_v"].T).reshape(-1,3,64).repeat_interleave(3,dim=1)
            attn=(q.transpose(0,1)@k.transpose(0,1).transpose(1,2))/8
            scores=attn.masked_fill(t.ones(self.seq,self.seq,dtype=t.bool).triu(1),-t.inf).softmax(-1)
            att=(scores@v.transpose(0,1)).transpose(0,1).reshape(self.seq,576)
            x=x+att@w["attn_output"].T
            x=x+model.branch(x,w,"ffn")
            self.prefix.append((k.transpose(0,1).contiguous(),v.transpose(0,1).contiguous()))
    def rotate(self,x,prefix=False,inverse=False):
        t=self.t
        s=self.sn[:self.seq,None,:] if prefix else self.sn[self.seq,:]
        c=self.cs[:self.seq,None,:] if prefix else self.cs[self.seq,:]
        if inverse:s=-s
        u=x[...,::2];v=x[...,1::2]
        return t.stack([u*c-v*s,v*c+u*s],dim=-1).flatten(-2)
    def fwd(self,x):
        t=self.t
        contexts=[]
        for i in range(30):
            w=self.model.layer(i)
            a=x
            n=self.model.norm(a,w["attn_norm"])
            q=self.rotate((n@w["attn_q"].T).reshape(9,64))
            k=self.rotate((n@w["attn_k"].T).reshape(3,64)).repeat_interleave(3,dim=0)
            v=(n@w["attn_v"].T).reshape(3,64).repeat_interleave(3,dim=0)
            K=t.cat([self.prefix[i][0],k[:,None,:]],dim=1)
            V=t.cat([self.prefix[i][1],v[:,None,:]],dim=1)
            alpha=((K*q[:,None,:]).sum(-1)/8).softmax(dim=1)
            val=(alpha[:,:,None]*V).sum(1)
            x=a+val.reshape(576)@w["attn_output"].T
            b=x
            n=self.model.norm(b,w["ffn_norm"])
            gate=n@w["ffn_gate"].T;up=n@w["ffn_up"].T
            x=b+(t.nn.functional.silu(gate)*up)@w["ffn_down"].T
            contexts.append((a,b,K,V,q,alpha,val,gate,up))
        return self.W@self.model.norm(x,self.gamma),x,contexts
    def norm_vjp(self,G,x,gain):
        inv=self.t.rsqrt(x.square().mean()+self.model.eps)
        g=G*gain
        return inv*g-(inv**3/576.)*(g@x)[:,None]*x
    def jac(self,G,final,ctx):
        t=self.t
        G=self.norm_vjp(G,final,self.gamma)
        for i in reversed(range(30)):
            a,b,K,V,q,alpha,val,gate,up=ctx[i];w=self.model.layer(i)
            u=G@w["ffn_down"]
            sig=gate.sigmoid()
            G=G+self.norm_vjp((u*up*(sig+gate*sig*(1-sig)))@w["ffn_gate"]+(u*(gate*sig))@w["ffn_up"],b,w["ffn_norm"])
            vu=(G@w["attn_output"]).reshape(len(G),9,64).transpose(0,1)
            ds=(vu@(V-val[:,None,:]).transpose(-1,-2))*alpha[:,None,:]
            dq=self.rotate((ds@K).transpose(0,1)/8,inverse=True).reshape(len(G),576)
            dk=(ds[:,:,-1,None]*q[:,None,:]).transpose(0,1).reshape(len(G),3,3,64).sum(2)/8
            dk=self.rotate(dk,inverse=True).reshape(len(G),192)
            dv=(alpha[:,-1,None,None]*vu).transpose(0,1).reshape(len(G),3,3,64).sum(2).reshape(len(G),192)
            G=G+self.norm_vjp(dq@w["attn_q"]+dk@w["attn_k"]+dv@w["attn_v"],a,w["attn_norm"])
        return G

def stock_runs(ids,xs,out):
    from rank_native_api import Model,Runtime,Batch
    runtime=Runtime(BASE/"native-cache/bin")
    allz=[]
    cert=json.loads((STUDY/'head-conditioned/candidate-rows.json').read_bytes())['models'].copy()
    cert['teacher']=json.loads((STUDY/'head-conditioned/teacher-packets.json').read_bytes())['models']['teacher']
    for name in ("teacher","bartowski","mradermacher"):
        weight=BASE/f"publisher-transfer/weights/smol135-{name}.gguf"
        assert digest_file(weight)==cert[name]['sha256']
        model=Model(runtime,weight,threads=4,embeddings=False,context_size=86)
        try:
            rows=[]
            for raw in xs:
                model.decode(ids[:-1],[len(ids)-1])
                emb=np.ascontiguousarray(raw[None,:],dtype="<f4");flags=np.ones(1,dtype=np.int8)
                arg=Batch(1,None,emb.ctypes.data,None,None,None,flags.ctypes.data)
                assert model.api.decode(model.context,arg)==0
                result=model.api.get_logits_ith(model.context,0)
                assert result
                rows.append(np.ctypeslib.as_array(result,shape=(model.v,)).copy())
            allz.append(rows)
        finally:model.close()
    np.save(out,np.asarray(allz),allow_pickle=False)

def dense_reference(dc,W,gamma,ids,x,theta):
    # Independent monolithic 67-position forward. It never reads the optimizer's prefix KV cache.
    t=dc.t
    X=t.cat([W[ids[:-1]],x[None,:]],dim=0)
    freq=theta**(-t.arange(0,64,2,dtype=t.float64)/64)
    phases=t.arange(len(ids),dtype=t.float64)[:,None]*freq[None,:]
    rotor=t.polar(t.ones_like(phases),phases)[:,None,:]
    def rotated(y,heads):
        pairs=t.view_as_complex(y.reshape(len(ids),heads,32,2).contiguous())
        return t.view_as_real(pairs*rotor).flatten(-2).transpose(0,1)
    mask=t.triu(t.ones(len(ids),len(ids),dtype=t.bool),diagonal=1)
    for layer in range(30):
        w=dc.layer(layer)
        n=dc.norm(X,w['attn_norm'])
        q=rotated(n@w['attn_q'].T,9)
        k=rotated(n@w['attn_k'].T,3).repeat_interleave(3,dim=0)
        v=(n@w['attn_v'].T).reshape(len(ids),3,64).transpose(0,1).repeat_interleave(3,dim=0)
        weights=(q@k.transpose(1,2)/8).masked_fill(mask,-t.inf).softmax(-1)
        X=X+(weights@v).transpose(0,1).reshape(len(ids),576)@w['attn_output'].T
        X=X+dc.branch(X,w,'ffn')
    return W@dc.norm(X[-1],gamma)

def run(out,replay,weighted,local=False,margin=.00012,start_from=None,receipt=False):
    import torch
    torch.set_num_threads(4)
    source=BASE/"prospective-corpus/qeval-source.py";torch,writer=qeval(source);torch.set_num_threads(4)
    path=BASE/"publisher-transfer/weights/smol135-teacher.gguf"
    lock=json.loads((STUDY/"head-conditioned/teacher-packets.json").read_bytes())
    assert digest_file(path)==lock["models"]["teacher"]["sha256"]
    data=STUDY/"head-conditioned/data";row=lock["models"]["teacher"]["rows"][1]
    obs=np.load(data/row["row"],allow_pickle=False)
    assert sha((data/row["row"]).read_bytes())==row["row_sha256"]
    meta=metadata(path)
    dc=Decoder(path,inspect(path,tensor_table=True),torch,meta["llama.attention.layer_norm_rms_epsilon"])
    if (weighted or local) and not replay:
        # Keep one copy of each working matrix in memory for the shorter continuation.
        old_layer=dc.layer
        cache={j:old_layer(j) for j in range(30)}
        dc.layer=cache.__getitem__
    W=dc.tensor("token_embd.weight");gamma=dc.tensor("output_norm.weight")
    with tempfile.TemporaryDirectory() as td:
        name=Path(td)/"tokens.bin"
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--ids",str(name)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        ids=np.fromfile(name,"<i4").tolist()
    ref=(HERE/"observed.qeval").read_bytes();I=np.frombuffer(ref[:1024],"<i8").copy()
    oldlp=torch.from_numpy(obs.copy()).log_softmax(-1)
    assert packet(writer["topk_of"],oldlp)==ref
    actual_lp=torch.tensor(np.frombuffer(ref[1024:1536],"<f4").copy(),dtype=torch.float64)
    sourceorder=np.argsort(-obs,kind="stable");iset=set(I.tolist())
    guards=[i for i in sourceorder if i not in iset][:48]
    Jids=list(I)+guards
    goals=torch.cat([actual_lp,oldlp[guards].double()])
    candidates=[]
    cl=json.loads((STUDY/"head-conditioned/candidate-rows.json").read_bytes())
    for n in ("bartowski","mradermacher"):
        rr=cl["models"][n]["rows"][1];f=data/rr["row"]
        assert sha(f.read_bytes())==rr["row_sha256"]
        candidates.append(torch.tensor(np.load(f),dtype=torch.float64).log_softmax(-1))
    contrast=candidates[1]-candidates[0]
    model=LastInput(dc,W,gamma,ids,float(meta["llama.rope.freq_base"]))
    x0=W[ids[-1]].clone()
    norms=W.norm(dim=1);upper=float(norms.max());lower=float(norms.min())
    def data_at(x,grad=False):
        z,final,ctx=model.fwd(x)
        lp=z.log_softmax(-1);p=lp.exp();c=p@contrast
        outputs=torch.cat([lp[Jids],c[None]])
        if not grad:return outputs,z
        H=torch.cat([W[Jids]-(p@W)[None,:],((p*(contrast-c))@W)[None,:]])
        return outputs,z,model.jac(H,final,ctx)
    outcomes=[]
    def characterize(x,z):
        lp=z.log_softmax(-1);pk=packet(writer["topk_of"],lp)
        # Direct distance, in blocks, to all 49152 original input rows.
        dist=torch.cat([(sub-x).norm(dim=1) for sub in W.split(1024)])
        return dict(packet_sha256=sha(pk),complete_match=pk==ref,equal_ids=pk[:1024]==ref[:1024],equal_logps=int(np.count_nonzero(
            np.frombuffer(pk[1024:1536],"<u4")==np.frombuffer(ref[1024:1536],"<u4"))),tail_equal=pk[-4:]==ref[-4:],
            contrast=float(lp.exp()@contrast),input_norm=float(x.norm()),distance_to_original=float((x-x0).norm()),
            nearest_vocabulary_id=int(dist.argmin()),distance_to_nearest=float(dist.min()),raw_dense_sha256=sha(z.numpy().tobytes()))
    if replay:
        from probe import interval,parts
        if local:ref=(out/'local-baseline.qeval').read_bytes()
        raw=(out/"last-inputs.f64").read_bytes()
        rec=json.loads((out/"last-input.json").read_bytes());assert sha(raw)==rec["inputs_sha256"]
        checks=[];top_values=[]
        recorded_ids=np.frombuffer(ref[:1024],'<i8').copy()
        recorded_lp=np.frombuffer(ref[1024:1536],'<f4').astype(float)
        logits=[np.load(data/cl['models'][n]['rows'][1]['row'],allow_pickle=False).astype(float) for n in ('bartowski','mradermacher')]
        ca,cb=[parts(v)[2] for v in logits]
        partitions=[np.nextafter(ca[0]-cb[1],-np.inf),np.nextafter(ca[1]-cb[0],np.inf)]
        for j in (0,1):
            x=torch.from_numpy(np.frombuffer(raw,"<f8").reshape(2,576)[j].copy())
            zz=model.fwd(x)[0];c=characterize(x,zz)
            assert c["complete_match"] and abs(c["contrast"]-rec["roots"][j]["contrast"])<1e-10
            independent=dense_reference(dc,W,gamma,ids,x,float(meta['llama.rope.freq_base']))
            checked_lp=independent.log_softmax(-1)
            assert packet(writer['topk_of'],checked_lp)==ref
            assert float((independent-zz).abs().max())<1e-9
            top_values.append(checked_lp[recorded_ids].numpy())
            z32=model.fwd(x.float().double())[0]
            p32=packet(writer['topk_of'],z32.log_softmax(-1))
            checks.append(dict(cached_interval=interval(zz.numpy(),logits[1]-logits[0],partitions),
                monolithic_interval=interval(independent.numpy(),logits[1]-logits[0],partitions),
                monolithic_vs_cached_max=float((independent-zz).abs().max()),input_sha256=sha(x.numpy().tobytes()),
                rounded_input_packet_sha256=sha(p32),rounded_input_matches=p32==ref,
                rounded_input_contrast_interval=interval(z32.numpy(),logits[1]-logits[0],partitions),
                rounded_input_matching_lp=int(np.count_nonzero(np.frombuffer(p32[1024:1536],'<u4')==np.frombuffer(ref[1024:1536],'<u4')))))
        a=min(checks[0]['cached_interval'][0],checks[0]['monolithic_interval'][0]);b=-max(checks[1]['cached_interval'][1],checks[1]['monolithic_interval'][1]);assert min(a,b)>.0001
        random_lower=float(np.nextafter(a*b/(a+b)-2**-48,-np.inf))
        if receipt:
            info=dict(reference_sha256=sha(ref),complete_matches=4,root_checks=checks,deterministic_lower=min(a,b),lottery_lower=random_lower,
                maximum_same_id_logp_difference=float(np.abs(top_values[0]-top_values[1]).max()),
                maximum_logp_distance_to_encoded_f32=[float(np.abs(v-recorded_lp).max()) for v in top_values])
            (out/'replay.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8',newline='\n')
        print("Cached-prefix and monolithic PyTorch FP64 forwards reproduce both 1540-byte reference records",flush=True)
        return
    b0,z0,j0=data_at(x0,True)
    zerr=z0.numpy()-obs
    control=dict(ggml_top=int(obs.argmax()),fp64_top=int(z0.argmax()),fp64_to_ggml_logit_rmse=float(np.sqrt(np.mean(zerr*zerr))),
                 fp64_to_ggml_maxlogit=float(abs(zerr).max()),original=characterize(x0,z0),token_ids_sha256=row["ids_sha256"],last_token_id=ids[-1])
    assert control["ggml_top"]==control["fp64_top"] and control["fp64_to_ggml_logit_rmse"]<.15,control
    direction=torch.cos(torch.arange(576,dtype=torch.float64));direction/=direction.norm()
    v1=data_at(x0+direction*1e-6)[0];v2=data_at(x0-direction*1e-6)[0]
    check=float(((v1-v2)/2e-6-j0@direction).abs().max());assert check<.0002,check
    print("calibration",control,"gradient error",check,flush=True)
    x=x0.clone()
    local_info=None
    if local:
        # First approach the fixed pair's decision boundary without constraining the observation.
        for j in range(12):
            z,final,ctx=model.fwd(x);p=z.softmax(0);c=p@contrast
            if abs(float(c))<1e-12:break
            grad=model.jac(((p*(contrast-c))@W)[None,:],final,ctx)[0]
            move=-c*grad/(grad@grad)
            x+=min(1.,.15/float(move.norm()))*move
        anchor=x.clone();z=model.fwd(x)[0];lp=z.log_softmax(-1)
        ref=packet(writer['topk_of'],lp);(out/'local-baseline.qeval').write_bytes(ref)
        I=np.frombuffer(ref[:1024],'<i8').copy();iset=set(map(int,I))
        order=torch.argsort(z,descending=True).tolist();guards=[i for i in order if i not in iset][:12]
        Jids=list(I)+guards;goals=lp[Jids].clone()
        local_info=dict(central=characterize(x,z),archived_packet_sha256=sha((HERE/'observed.qeval').read_bytes()),
                        baseline_packet_sha256=sha(ref),held_top_and_guard_count=len(Jids),requested_margin=margin)
        print('local center',local_info,flush=True)
    # First fit the authenticated probabilities very near the original positive decision.
    # Subsequent stages continue the same physical fiber to the opposite side.
    roots=[];history=[]
    stages=(float(b0[-1]),.002,-.001) if weighted else (float(b0[-1]),.003,.001,-.001,-.002)
    merit_weights=torch.ones_like(b0);merit_weights[-1]=50. if weighted else 1.
    if local:
        for side in (1,-1):
            x=anchor.clone()
            if start_from:
                recorded=(start_from/'last-inputs.f64').read_bytes()
                previous=json.loads((start_from/'last-input.json').read_bytes())
                assert sha(recorded)==previous['inputs_sha256'] and (start_from/'local-baseline.qeval').read_bytes()==ref
                x=torch.from_numpy(np.frombuffer(recorded,'<f8').reshape(2,576)[0 if side==1 else 1].copy())
                local_info['starting_inputs_sha256']=sha(recorded)
            for step in range(30):
                val,z,J=data_at(x,True)
                current=characterize(x,z)
                if current['complete_match'] and side*current['contrast']>margin:
                    roots.append((x.clone(),current));outcomes.append(current);print('material root',side,current,flush=True);break
                top=J[:-1];grad=J[-1];Q=torch.linalg.qr(top.T,mode='reduced').Q
                tangent=grad-Q@(Q.T@grad);gsize=float(tangent.norm());tangent*=side/gsize
                before=x.clone();accepted=False
                for trial_size in (.12,.06,.03,.015,.0075):
                    xx=before+trial_size*tangent
                    for correction in range(7):
                        zv,_,JJ=data_at(xx,True)
                        rr=torch.cat([goals-zv[:-1],(trial_size-tangent@(xx-before))[None]])
                        if float(rr.abs().max())<2e-12:break
                        Jc=torch.cat([JJ[:-1],tangent[None,:]])
                        U,S,Vh=torch.linalg.svd(Jc,full_matrices=False)
                        sm=Vh.T@((U.T@rr)/S.clamp_min(1e-10))
                        if float(sm.norm())>.2:break
                        xx+=sm
                    zv,rawz=data_at(xx);done=characterize(xx,rawz)
                    if done['complete_match'] and lower<=done['input_norm']<=upper and side*float(zv[-1]-val[-1])>0:
                        x=xx;accepted=True;break
                history.append(dict(side=side,step=step,projected_gradient=gsize,trial_size=trial_size,accepted=accepted,contrast=done['contrast'],complete_match=done['complete_match']))
                if not accepted:break
            print('local side',side,len(roots),'steps',len(history),'latest',history[-1] if history else {},flush=True)
    for s,goal in enumerate(() if local else stages):
        wanted=torch.cat([goals,torch.tensor([goal],dtype=torch.float64)])
        for it in range(18):
            val,z,J=data_at(x,True)
            err=wanted-val
            if float(err.abs().max())<1e-10:break
            # Minimum Euclidean norm correction to the complete local observation and contrast.
            U,S,Vh=torch.linalg.svd(J,full_matrices=False)
            step=Vh.T@((U.T@err)/S.clamp_min(1e-9))
            step*=min(1.,.25/max(float(step.norm()),1e-15))
            old=float((err*merit_weights).norm())
            accepted=False
            for ls in range(8):
                trial=x+step*2**(-ls)
                if lower<=float(trial.norm())<=upper:
                    trial_val,_=data_at(trial)
                    if float(((wanted-trial_val)*merit_weights).norm())<old:
                        accepted=True;x=trial;break
            history.append(dict(stage=s,it=it,max_error=float(err.abs().max()),trust_step=float(step.norm()),accepted=accepted))
            if not accepted:break
        val,z=data_at(x);r=characterize(x,z)
        r["stage"]=s;r["target_contrast"]=goal;r["max_fit_error"]=float((val-wanted).abs().max());outcomes.append(r)
        print("stage",s,r,flush=True)
        if r["complete_match"] and (not roots and r["contrast"]>.0001 or len(roots)==1 and r["contrast"]<-.0001):roots.append((x.clone(),r))
        if len(roots)==2:break
        if r["max_fit_error"]>.01:break
    doc=dict(control=control,gradient_finite_difference_error=check,prefix_length=len(ids)-1,token_l2_range=[lower,upper],
            stages=outcomes,iterations=history,merit_contrast_weight=float(merit_weights[-1]),original_gguf_sha256=lock["models"]["teacher"]["sha256"],source_sha256=digest_file(source))
    if len(roots)==2:
        raw=torch.stack([t[0] for t in roots]).numpy().astype("<f8").tobytes()
        (out/"last-inputs.f64").write_bytes(raw);doc["inputs_sha256"]=sha(raw);doc["roots"]=[a[1] for a in roots]
        with tempfile.TemporaryDirectory() as td:
            idpath=Path(td)/"ids.i32";idpath.write_bytes(np.asarray(ids,"<i4").tobytes());result=Path(td)/"scores.npy"
            subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--stock",str(idpath),str(out/"last-inputs.f64"),str(result)],
                           check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            arr=torch.from_numpy(np.load(result,allow_pickle=False))
        controls=[]
        for j in range(2):
            lp=arr[0,j].log_softmax(-1);pk=packet(writer["topk_of"],lp);pp=arr[0,j].double().softmax(-1)
            actual=arr[2,j].double().log_softmax(-1)-arr[1,j].double().log_softmax(-1)
            physical_teacher=roots[j][0]
            py_logits=model.fwd(physical_teacher)[0]
            controls.append(dict(ggml_packet_sha256=sha(pk),ggml_matches_archived=pk==ref,
                ggml_teacher_and_both_rerun_candidates=float(pp@actual),fp64_teacher_and_both_rerun_ggml_candidates=float(py_logits.softmax(-1)@actual),
                candidate_logits_sha256=[sha(arr[i,j].numpy().tobytes()) for i in (1,2)]))
        doc["same_input_reruns"]=controls
    if local:doc['changed_target']=local_info
    file="last-input.json" if len(roots)==2 else "last-input-failure.json"
    (out/file).write_text(json.dumps(doc,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(file,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--ids",type=Path);p.add_argument("--stock",nargs=3,type=Path)
    p.add_argument("--out",type=Path,default=HERE);p.add_argument("--replay",action="store_true");p.add_argument('--weighted',action='store_true');p.add_argument('--local',action='store_true');p.add_argument('--margin',type=float,default=.00012);p.add_argument('--start-from',type=Path);p.add_argument('--receipt',action='store_true');a=p.parse_args()
    if a.ids:fetch_ids(a.ids)
    elif a.stock:stock_runs(np.fromfile(a.stock[0],"<i4").tolist(),np.fromfile(a.stock[1],"<f8").reshape(2,576),a.stock[2])
    else:run(a.out,a.replay,a.weighted,a.local,a.margin,a.start_from,a.receipt)
