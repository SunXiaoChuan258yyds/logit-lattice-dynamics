"""Evaluate the authentic quantized output-only kernel swaps on the same states."""
from basis import RAW,WORK,WIT,arrays,bm,np,read,runtime,save,verifier
def run():
    m,_,_=arrays()
    arrays9={k:v.astype(float) for k,v in m.items() if k!="teacher"}
    sc=read(RAW/"scale.json");meta=read(WIT.parent/"lfm350-packets.json")
    data={name:np.load(RAW/(name+"-projection.npy"),allow_pickle=False) for name in sc}
    risks=verifier.losses({n:x.astype(float) for n,x in data.items()},arrays9)
    rt=runtime()
    result={}
    menus=read(WIT/"verified.json")["menus"]
    for name,z in data.items():
        files={};choices={}
        for i in range(6):
            doc=f"doc{i+7:02d}";file=RAW/(name+"-"+doc+".pure")
            rec,_=bm.write_doc(file,"pure",doc,[2*i,2*i+1],65536,meta["rows_sha256"],z,None,rt)
            files[doc]=dict(**rec,identical=file.read_bytes()==(WORK/"packets"/(doc+".pure")).read_bytes())
        scores=risks[name]
        for menu in menus:
            group=menu.split("/");win=min(group,key=lambda k:scores[k][1])
            margin=min(scores[k][0]-scores[win][1] for k in group if k!=win)
            assert margin>.0001
            choices[menu]=dict(winner=win,lower_gap=float(np.nextafter(margin,-np.inf)))
        result[name]=dict(files=files,choices=choices,kl=risks[name])
        print(name,sum(x["identical"] for x in files.values()),sum(x["winner"]!=menus[k]["worlds"]["source"][0] for k,x in choices.items()))
    save(RAW/"swap-controls.json",result)
if __name__=="__main__":run()
