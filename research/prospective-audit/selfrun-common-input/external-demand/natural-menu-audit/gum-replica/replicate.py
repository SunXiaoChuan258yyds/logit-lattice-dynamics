"""Pinned native forward on the GUM example, and streamed blind SimpleWiki cross-scores."""
import argparse
import ast
from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np

HERE=Path(__file__).resolve().parent
SEALED='d7ccbfa10e427fe204a21ec597bd923b5289990f'
ORIGINAL='c9333c17839f61690004985972fb17619f7cd497'
NAMES=['control','artemis','importance','rom','static','unsloth']
WIDTH=248320
DEFAULT_ZIP=Path.home()/'Downloads/logit-cache-market-20261207/market-prospective-complete-a2fc7da75823.zip'


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for buf in iter(lambda:f.read(4<<20),b''):h.update(buf)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_bytes())


def save(p,x):
    tmp=p.with_suffix('.partial'); tmp.write_bytes((json.dumps(x,indent=2,sort_keys=True)+'\n').encode()); tmp.replace(p)


def require(ok,why):
    if not ok:raise ValueError(why)


def init(repo):
    with ExitStack() as stack:
        private=HERE
        present=subprocess.run(['git','-C',str(private),'cat-file','-e',SEALED+'^{commit}'],capture_output=True)
        if present.returncode:
            private=Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='qmenu-')))
            git=['git','-c','core.longpaths=true','-C',str(private)]
            subprocess.run([*git,'init','--bare','-q'],check=True)
            subprocess.run([*git,'fetch','-q',str(HERE/'protocol.bundle'),'HEAD'],check=True)
        for n in ('PROTOCOL.md','metadata-before-scores.json'):
            blob=subprocess.check_output(['git','-C',str(private),'show',SEALED+':'+n]); require(blob==(HERE/n).read_bytes(),'registration mismatch')
    sys.path.insert(0,str(repo/'experiments')); base=repo/'research/prospective-audit'
    sys.path.insert(0,str(base/'native/orbits'));sys.path.insert(0,str(base/'selfrun-common-input/external-demand/native-sufficiency'))
    subprocess.run(['git','-C',str(repo),'diff','--quiet','--no-renames','--diff-filter=DMT',ORIGINAL,'--','experiments','results/market-corpus','research/prospective-audit/qwen-stress','research/prospective-audit/native/orbits','research/prospective-audit/geometry/progressive','research/prospective-audit/selfrun-common-input/external-demand/native-sufficiency'],check=True)


def native_ledger(rawbase,source_rows,out,zig):
    from check_cpp_writer import compiled_writer
    from native_oracle import compiled_oracle,subset,ZIG
    source=rawbase/'native-cache/upstream-perplexity.cpp'; compiler=zig or ZIG
    rows=[]
    with compiled_writer(source,compiler) as (write,writer),compiled_oracle(source,compiler) as oracle:
        for metadata,arrays,actual_target in source_rows:
            scores=[]; hashes=[]
            for i,z in enumerate(arrays):
                words=write(z);_,lp,ids=subset(words,len(z));dec=lp[ids];top=int(lp.argmax())
                hashes.append(hashlib.sha256(words.tobytes()).hexdigest())
                signed=[]
                for j,y in enumerate(arrays):
                    if i==j:signed.append(None);continue
                    lo=oracle.score(y,words,0)['kld']; hi=oracle.sparse_score(y,ids,dec,actual_target,lp[actual_target],top)['kld']
                    require(lo.hex()==hi.hex(),'dense versus sparse or target disagreement');signed.append(lo.hex())
                scores.append(signed)
            rows.append(dict(metadata,scores=scores,word_sha256=hashes,actual_target=actual_target))
            if len(rows)%4==0: print(out.name, len(rows),'rows',flush=True)
        scores_only={'registration':SEALED,'source_commit':ORIGINAL,'names':NAMES,'rows':rows,'writer':writer,'scorer':oracle.metadata,'dense_sparse_checked':sum(len(row['scores'])*5 for row in rows)}
    save(out,scores_only)


def forward(repo,z,rawdir,rawbase,zig,out):
    from rank_native_api import Runtime,Model
    import market_corpus
    source=read(repo/'experiments/market_sources.json')['models'];gum=read(repo/'results/market-corpus/panel.json')
    doc='GUM_speech_austria'; idx=next(i for i,d in enumerate(gum['selected']) if d['id']==doc)
    corpus=z.read('prospective/data/prospective-corpus/en_gum-ud-test.conllu');require(hashlib.sha256(corpus).hexdigest()==market_corpus.DIGEST,'GUM source')
    corpus=corpus.decode('utf-8').replace('\r\n','\n');doc_text=' '.join(next(d for d in market_corpus.documents(corpus) if d['id']==doc)['sentences'])
    qin=read(repo/'research/prospective-audit/qwen-stress/inputs.json');tokens=np.load(rawbase/'qwen-stress/private-tokens.npy',allow_pickle=False)
    for j,article in enumerate(qin['articles']):require(hashlib.sha256(tokens[j].astype('<i4').tobytes()).hexdigest()==article['token_prefix_sha256'],'holdout token hash')
    rtdir=rawbase/'native-cache/bin';require(digest(rtdir/'llama.dll')==qin['runtime_sha256'],'runtime DLL')
    rt=Runtime(rtdir); done={};target=None; paths=[];overlap=None
    with tempfile.TemporaryDirectory(prefix='single-weight-',dir=out) as scratch:
        for tag in NAMES:
            receipt=read(repo/'results/market-corpus'/(tag+'.json'))
            require(digest(rawdir/(tag+'.npy'))==receipt['sha256'] and receipt['runtime_sha256']==qin['runtime_sha256'],'GUM binding '+tag)
            entry,=[k for k in z.infolist() if k.filename.startswith('04-') and ('/'+tag+'/') in k.filename and k.filename.endswith('.gguf')]
            require(entry.file_size==source[tag][-2]<1600000000,'weight staging limit')
            weight=Path(scratch)/'current.gguf';start=time.perf_counter();hasher=hashlib.sha256()
            with z.open(entry) as inp,weight.open('xb') as stream:
                for b in iter(lambda:inp.read(4<<20),b''): stream.write(b);hasher.update(b)
            require(hasher.hexdigest()==source[tag][-1],'GGUF archive digest '+tag)
            m=Model(rt,weight,threads=4,embeddings=False,context_size=128)
            try:
                eligible,selection=market_corpus.select(m,corpus)
                require(eligible==gum['eligible_documents'] and [q[2] for q in selection]==gum['selected'],'GUM tokenization')
                _,n,_,seq=selection[idx];require(n==doc,'wrong document');full=m.tokens(doc_text);require(list(full[:128])==list(seq),'wrong prefix');target=int(full[128]);row,_=m.decode(seq,[128]); arr=np.load(rawdir/(tag+'.npy'),mmap_mode='r',allow_pickle=False);require(np.array_equal(row[0].view('<u4'),arr[idx].view('<u4')),'fresh native logits mismatch '+tag)
                if overlap is None:
                    earlier={tuple(map(int,ss[k:k+32])) for _,_,_,ss in selection for k in range(len(ss)-31)}
                    overlap={a['id']:sum(tuple(map(int,ss[k:k+32])) in earlier for k in range(len(ss)-31)) for a,ss in zip(qin['articles'],tokens)}
                paths.append(row[0].copy())
            finally:
                m.close()
            weight.unlink()
            done[tag]={'gguf_sha256':hasher.hexdigest(),'archived_full_array_sha256':receipt['sha256'],'row_sha256':hashlib.sha256(paths[-1].tobytes()).hexdigest(),'archive_member':entry.filename,'bytes_staged':entry.file_size,'seconds':time.perf_counter()-start}
            save(out/'gum-forwards.json',{'registration':SEALED,'document':doc,'index':idx,'source_sha256':market_corpus.DIGEST,'prefix_sha256':gum['selected'][idx]['prefix_sha256'],'actual_target':target,'complete':done,'gum24_vs_holdout24_32gram_matches_by_article':overlap})
            print('fresh-model bit match',tag,flush=True)
    native_ledger(rawbase,[(dict(document=doc,index=idx,position=127),paths,target)],out/'gum-native.json',zig)
    # Compare every off-diagonal value with the released independent original run.
    old=repo/'research/prospective-audit/selfrun-common-input/external-demand/natural-menu-audit';info=read(old/'gum.json'); raw=gzip.decompress((old/'gum.f64.gz').read_bytes());require(hashlib.sha256(raw).hexdigest()==info['ledger_sha256'] and info['names']==NAMES,'GUM score archive binding');ledger=read(out/'gum-native.json')['rows'][0]['scores'];mat=np.frombuffer(raw,dtype='<f8').reshape(24,6,6)[idx]
    require(all(mat[i,j].item().hex()==ledger[i][j] for i in range(6) for j in range(6) if i!=j),'original native row mismatch');save(out/'gum-score-check.json',{'off_diagonal_bit_matches':30,'original_ledger_sha256':info['ledger_sha256'],'fresh_ledger_sha256':digest(out/'gum-native.json'),'position':127})


def holdout(repo,z,rawbase,zig,out):
    from numpy.lib.format import magic
    frozen=read(HERE/'metadata-before-scores.json'); pre='prospective/data/qwen-stress/capture/'
    meta=json.loads(z.read(pre+'meta.json')); tokens=np.load(rawbase/'qwen-stress/private-tokens.npy',allow_pickle=False); inputs=read(repo/'research/prospective-audit/qwen-stress/inputs.json');require(len(tokens)==len(inputs['articles'])==24,'holdout docs')
    for j,a in enumerate(inputs['articles']):require(hashlib.sha256(tokens[j].astype('<i4').tobytes()).hexdigest()==a['token_prefix_sha256'],'holdout token hash')
    def rows():
        with ExitStack() as stack:
            streams=[]; digests=[]
            for t in NAMES:
                arc='teacher' if t=='control' else t
                f=stack.enter_context(z.open(pre+arc+'.npy'));head=f.read(10); require(head[:8]==magic(1,0),'NPY format'); hdr=f.read(struct.unpack('<H',head[8:])[0]); h=ast.literal_eval(hdr.decode('ascii').strip());require(h=={'descr':'<f4','fortran_order':False,'shape':(96,WIDTH)},'NPY schema');digests.append(hashlib.sha256(head+hdr));streams.append(f)
            for i,m in enumerate(meta['rows']):
                a=inputs['articles'][i//4];pos=inputs['positions'][i%4];require(m['id']==a['id'] and m['position']==pos,'row order');arr=[]
                for f,h in zip(streams,digests):
                    bits=f.read(WIDTH*4);require(len(bits)==WIDTH*4,'premature end');h.update(bits);arr.append(np.frombuffer(bits,dtype='<f4'))
                yield {'document':a['id'],'title':a['title'],'index':i,'position':pos},arr,int(tokens[i//4,pos+1])
            for t,f,h in zip(NAMES,streams,digests):require(not f.read(1) and h.hexdigest()==frozen['gguf_and_archived_array_identities'][t]['holdout_array_sha256'],'input hash '+t)
    native_ledger(rawbase,rows(),out/'holdout-native.json',zig)


if __name__=='__main__':
    import zipfile
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('forward','holdout'));ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--archive',type=Path,default=DEFAULT_ZIP);ap.add_argument('--gum-raw',type=Path);ap.add_argument('--raw-base',type=Path,help='Parent of native-cache and qwen-stress');ap.add_argument('--zig',type=Path,help='Zig x64 Windows executable');ap.add_argument('--output',type=Path,default=HERE);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);repo=args.repo.resolve();rawbase=(args.raw_base or repo.parent).resolve();init(repo)
    with zipfile.ZipFile(args.archive) as z:
        if args.stage=='forward':forward(repo,z,args.gum_raw or rawbase.parent/'q35-holdout',rawbase,args.zig,out)
        else:holdout(repo,z,rawbase,args.zig,out)

