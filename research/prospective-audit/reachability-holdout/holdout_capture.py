"""Capture the registered native rows and terminal inputs, with distinct llama graphs."""
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from select_heldout import HERE, BASE, STUDY, H, select
sys.path.insert(0,str(STUDY.parents[1]/"experiments"))
from rank_native_api import Runtime,Model
from rank_native_gguf import digest_file


def save(path,data):
    if path.exists():
        assert path.read_bytes()==data
    else:
        with path.open("xb") as f:f.write(data)


def run():
    docs,contexts=select()
    assert docs==json.loads((HERE/"documents.json").read_bytes())
    inputs=json.loads((STUDY/"publisher-transfer/inputs.json").read_bytes())["catalogs"]
    weights={f["id"]:f["sha256"] for group in inputs for f in group["files"] if f.get("id")}
    dest=HERE/"data";dest.mkdir(exist_ok=True)
    rt=Runtime(BASE/"native-cache/bin");rows={};models={}
    streams={}
    for who,hidden in (("teacher",False),("bartowski",False),("mradermacher",False),("teacher",True)):
        which=who if not hidden else "anchor"
        p=BASE/"publisher-transfer/weights"/f"smol135-{who}.gguf"
        assert digest_file(p)==weights["smol135-"+who]
        models[who]=weights["smol135-"+who]
        opt=rt.model_default_params();opt.vocab_only=True;opt.n_gpu_layers=0
        handle=rt.model_load_from_file(os.fsencode(p),opt)
        assert handle
        try:
            helper=SimpleNamespace(api=rt,vocab=rt.model_get_vocab(handle))
            ids=[Model.tokens(helper,c) for c in contexts]
        finally:rt.model_free(handle)
        model=Model(rt,p,threads=4,context_size=max(map(len,ids)),embeddings=hidden)
        try:
            for doc,tokens in zip(docs,ids):
                key=f"{doc['corpus']}-{doc['source_row']}"
                ih=H(np.array(tokens,"<i4").tobytes())
                if key in streams:assert streams[key]==ih
                else:streams[key]=ih
                z,h=model.decode(tokens,[len(tokens)])
                data=np.asarray(h[0] if hidden else z[0],dtype="<f4")
                assert data.shape==((576,) if hidden else (49152,)) and np.isfinite(data).all()
                raw=io.BytesIO();np.save(raw,data,allow_pickle=False)
                name=key+"-"+which+".npy";save(dest/name,raw.getvalue())
                r=rows.setdefault(key,dict(tokens=len(tokens),ids_sha256=ih))
                r[which]=dict(file=name,sha256=H(raw.getvalue()))
        finally:model.close()
    rec=dict(registration_commit="70f8b268b543deefa6a835fdbd8cde33dd23f74a",models=models,rows=rows,
             llama_dll_sha256=digest_file(BASE/"native-cache/bin/llama.dll"))
    save(HERE/"capture.json",(json.dumps(rec,indent=2)+"\n").encode())


if __name__=="__main__":run()
