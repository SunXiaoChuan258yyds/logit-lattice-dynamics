"""Capture the independently published challenge metadata and dated results snapshot."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import requests
from bs4 import BeautifulSoup

HERE=Path(__file__).resolve().parent
P={"https":"http://127.0.0.1:10808"}
HF="https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge"
REV="2dcf0061cb683152742b904e2965ce7cd92b2da6"
SITE="https://radiance.stilldeadco.de/leaderboard/"
def dig(b):return hashlib.sha256(b).hexdigest()
def save(n,o):
 b=(json.dumps(o,sort_keys=True,ensure_ascii=False,indent=2)+"\n").encode()
 p=HERE/n
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
def issue(u,**kw):
 r=requests.get(u,proxies=P,timeout=35,**kw);r.raise_for_status();return r
def proxytext(path):
 r=issue("https://r.jina.ai/"+SITE+path,headers={"x-respond-with":"html"})
 return BeautifulSoup(r.text,"html.parser").get_text() if "<html" in r.text[:300] else r.text
def grab():
 root=issue("https://huggingface.co/api/datasets/StillDeadcode/qwen3.8-27b-quant-challenge/revision/"+REV+"?blobs=true").json()
 files={};docs={};rows=[]; card=""
 for f in root["siblings"]:
  n=f['rfilename']
  if not n.startswith(('tools/','golden/','corpus/')) and n not in ("README.md","LICENSE.md"):continue
  files[n]=dict(size=f['size'],git_blob=f['blobId'],lfs_sha256=f.get('lfs',{}).get('sha256'))
  if n in ('README.md','LICENSE.md','golden/public/kld.json','golden/calib/kld.json','corpus/manifest.json','tools/score.py','tools/mergerep.py','tools/llama_kld.cpp'):
   r=issue(HF+'/resolve/'+REV+'/'+n);files[n]['retrieved_sha256']=dig(r.content)
   if n=='README.md':card=r.text
   if n.endswith('kld.json'):
    j=r.json();d=j.pop('docs');j['doc_count']=len(d);j['group_counts']=dict(Counter(v['source'] for v in d)); j['sum_tokens']=sum(v['tokens'] for v in d)
    assert j['rows']==sum(v['tokens']-1-v['score_from'] for v in d)
    docs[n]=j
   if n=='LICENSE.md':files[n]['golden_tools_leaderboard_license']=r.text[r.text.rfind('**leaderboard**'):].strip()
 for i,s in enumerate(card.splitlines(),1):
  m=re.match(r'^\| (\d+) \|',s)
  if m:
   cells=[v.strip() for v in s.strip('|').split('|')]
   if len(cells)==12:rows.append(dict(zip(('rank','name','engine','GB','bpw','mean','median','p99','p99_9','top1','ppl_ratio','agent_mean'),cells),line=i))
 assert len(rows)==32
 save('october.json',dict(repo=HF,revision=REV,created=root['createdAt'],modified=root['lastModified'],files=files,
                          reference_metadata=docs,original_board=rows))
 web=json.loads(proxytext('results.json'));assert web['updated']=='2026-11-21' and len(web['entries'])==141
 save("november.json",web)
 js=proxytext('leaderboard.js');(HERE/'snapshot-info.json').exists()
 save("snapshot-info.json",dict(origin=SITE+'results.json',retrieval="public reader relay; direct host TLS negotiation failed",
                               scoring_javascript=SITE+'leaderboard.js',retrieved_js_text_sha256=dig(js.encode()),
                               hf_declared_license=files['LICENSE.md']['golden_tools_leaderboard_license'],
                               snapshot_date=web['updated']))
if __name__=='__main__':grab()
