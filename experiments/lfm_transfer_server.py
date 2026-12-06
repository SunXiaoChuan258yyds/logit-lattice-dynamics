"""Use the official Vulkan server executable to validate the independent-prefix C-API path."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler, Request
from zipfile import ZipFile

import numpy as np

from lfm_transfer import MODEL,VULKAN_SHA
from rank_native_fetch import fetch
from rank_hidden_control import logsoftmax,write_csv
from rank_native_gguf import digest_file


def run(cache,out,no_flash=False):
    archive=cache/'llama-b13032-bin-win-vulkan-x64.zip'
    fetch(archive,'https://github.com/ggml-org/llama.cpp/releases/download/b13032/'+archive.name,VULKAN_SHA)
    binary=cache/'vulkan-server'
    binary.mkdir(exist_ok=True)
    with ZipFile(archive) as z:
        for item in z.infolist():
            name=Path(item.filename).name
            if name.endswith('.dll') or name=='llama-server.exe':
                (binary/name).write_bytes(z.read(item))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    client=build_opener(ProxyHandler({}))
    argv=['-m',str((cache/MODEL).resolve()),'--host','127.0.0.1','--port',str(port),'--device','Vulkan1',
          '-ngl','99','-c','1024','-b','512','-ub','512','-np','1','-t','4','--no-warmup','--no-webui']
    if no_flash:
        argv+=['-fa','off']
    suffix='-no-flash' if no_flash else ''
    panel=json.loads((out/'panel.json').read_bytes())[:8]
    solo=logsoftmax(np.load(cache/f'teacher-solo-vulkan{suffix}.npy'))
    hf=logsoftmax(np.load(cache/'hf-original/independent-prefix-logits.npy'))
    rows=[]
    with (cache/f'vulkan-server{suffix}.log').open('wb') as log:
        proc=subprocess.Popen([str((binary/'llama-server.exe').resolve()),*argv],stdout=log,stderr=log,
                              creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline=time.monotonic()+60
            while time.monotonic()<deadline and proc.poll() is None:
                try:
                    with client.open(url+'/health',timeout=2) as resp:
                        if resp.status==200: break
                except (URLError,TimeoutError):
                    time.sleep(.25)
            else:
                raise RuntimeError('Server failed to start')
            for i,r in enumerate(panel):
                body=dict(prompt=r['context'],n_predict=1,n_probs=128,return_tokens=True,cache_prompt=False,
                          temperature=0.,post_sampling_probs=False,top_k=0,top_p=1.,min_p=0.,seed=0)
                req=Request(url+'/completion',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
                with client.open(req,timeout=60) as response:
                    result=json.load(response)
                if result.get('tokens_evaluated')!=r['position']:
                    raise ValueError(f'Input length mismatch: {result.get("tokens_evaluated")}')
                prob=result['completion_probabilities'][0]['top_logprobs']
                ids=np.array([a['id'] for a in prob])
                lp=np.array([a['logprob'] for a in prob])
                rows.append(dict(doc=r['doc'],position=r['position'],server_top_n=len(prob),server_argmax=int(ids[lp.argmax()]),
                                 capi_argmax=int(solo[i].argmax()),hf_argmax=int(hf[i].argmax()),
                                 max_abs_logprob_server_capi=float(np.max(abs(lp-solo[i,ids]))),
                                 max_abs_logprob_server_hf=float(np.max(abs(lp-hf[i,ids])))))
        finally:
            proc.terminate()
            proc.wait(timeout=15)
    write_csv(out/f'vulkan-server{suffix}.csv',rows)
    report=dict(rows=len(rows),server_executable_sha256=digest_file(binary/'llama-server.exe'),
                source_archive_sha256=VULKAN_SHA,logprob_ids_per_prefix=128,graph='individual original token ID prefixes',
                server_capi_argmax_agreement=sum(r['server_argmax']==r['capi_argmax'] for r in rows),
                server_hf_argmax_agreement=sum(r['server_argmax']==r['hf_argmax'] for r in rows),
                max_returned_logprob_error_server_capi=max(r['max_abs_logprob_server_capi'] for r in rows),
                max_returned_logprob_error_server_hf=max(r['max_abs_logprob_server_hf'] for r in rows))
    report['flash_attention']='off' if no_flash else 'auto'
    (out/f'vulkan-server{suffix}.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('build/lfm-transfer'))
    p.add_argument('--out',type=Path,default=Path('results/lfm-transfer'))
    p.add_argument('--no-flash',action='store_true')
    a=p.parse_args()
    run(a.cache,a.out,a.no_flash)
