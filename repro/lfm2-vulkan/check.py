"""Compare two llama.cpp server Flash Attention settings on eight fixed LFM2 F16 prefixes. Standard library only."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def run(exe,model,fixture,device,setting):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    client=build_opener(ProxyHandler({}))
    flags=['-m',str(model),'--host','127.0.0.1','--port',str(port),'--device',device,'-ngl','99',
           '-c','1024','-b','512','-ub','512','-np','1','-t','4','--no-warmup','--no-webui','-fa',setting]
    rows=[]
    with tempfile.TemporaryFile('w+b') as log:
        proc=subprocess.Popen([str(exe),*flags],stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            deadline=time.monotonic()+90
            while proc.poll() is None and time.monotonic()<deadline:
                try:
                    with client.open(url+'/health',timeout=2) as rsp:
                        if rsp.status==200: break
                except (URLError,TimeoutError):
                    time.sleep(.25)
            else:
                log.seek(0)
                raise RuntimeError(log.read().decode('utf8',errors='replace')[-2500:])
            for doc in fixture['articles']:
                for obs in doc['positions']:
                    n=obs['prefix_length']
                    body=dict(prompt=doc['token_ids'][:n],n_predict=1,n_probs=128,temperature=0.,cache_prompt=False,
                              post_sampling_probs=False,return_tokens=True,top_k=0,top_p=1.,min_p=0.,seed=0)
                    req=Request(url+'/completion',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
                    with client.open(req,timeout=120) as rsp:
                        result=json.load(rsp)
                    if result.get('tokens_evaluated')!=n:
                        raise ValueError('The server evaluated a different prefix length')
                    data=result['completion_probabilities'][0]['top_logprobs']
                    predictions={v['id']:v['logprob'] for v in data}
                    reference={i:lp for i,lp in obs['reference_top_32']}
                    overlap=set(predictions)&set(reference)
                    rows.append(dict(doc=doc['title_sha256'],position=n,server_argmax=max(predictions,key=predictions.get),
                               reference_argmax=obs['reference_top_32'][0][0],common_top_32=len(overlap),
                               max_abs_logprob_common=max((abs(reference[i]-predictions[i]) for i in overlap),default=None)))
        finally:
            proc.terminate()
            proc.wait(timeout=15)
    return dict(setting=setting,flags=flags,rows=rows,
                argmax_agreement=sum(r['server_argmax']==r['reference_argmax'] for r in rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--device',default='Vulkan1')
    parser.add_argument('--fixture',type=Path,default=Path(__file__).with_name('inputs.json'))
    parser.add_argument('--output',type=Path)
    a=parser.parse_args()
    obs=json.loads(a.fixture.read_bytes())
    if sha(a.model)!=obs['gguf_sha256']:
        raise ValueError('Wrong GGUF; use the pinned LiquidAI F16 checkpoint')
    meta=dict(fixture_sha256=sha(a.fixture),model_sha256=obs['gguf_sha256'],server_sha256=sha(a.server),
              settings=[run(a.server.resolve(),a.model.resolve(),obs,a.device,s) for s in ('auto','off')])
    text=json.dumps(meta,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if a.output: a.output.write_bytes(text.encode())
    else: print(text,end='')
