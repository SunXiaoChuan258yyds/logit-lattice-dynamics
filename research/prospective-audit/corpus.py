"""Recover pinned sources and select documents without consulting model outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments'))

from rank_native_gguf import digest_file

GUM_COMMIT='34d01cb603867d0c085896e8286a0fe01229fa37'
WIKI_REV='b04c8d1ceb2f5cd4588862100d08de323dccfbaa'
MEMBERS={
 'en_gum-ud-dev.conllu':('https://raw.githubusercontent.com/UniversalDependencies/UD_English-GUM/'+GUM_COMMIT+'/en_gum-ud-dev.conllu','6625c7dcdf8440cc8d098aef13e84ed5585c7a9484c47a07ac9f15e73a6b02a6'),
 'en_gum-ud-test.conllu':('https://raw.githubusercontent.com/UniversalDependencies/UD_English-GUM/'+GUM_COMMIT+'/en_gum-ud-test.conllu','99deb5746618d8ab83e5cafc2d07851e76389b2c8babf5ad9e5ef176a4619114'),
 'simple.parquet':('https://huggingface.co/datasets/wikimedia/wikipedia/resolve/'+WIKI_REV+'/20231101.simple/train-00000-of-00001.parquet','31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0')
}

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def fetch(folder):
    for name,(url,expected) in MEMBERS.items():
        file=folder/name
        if not file.exists():
            partial=folder/(name+'.partial')
            with urlopen(url,timeout=90) as source,partial.open('wb') as dest:
                while chunk:=source.read(1<<20):
                    dest.write(chunk)
            if digest_file(partial)!=expected: raise ValueError('Bad source bytes: '+name)
            partial.replace(file)
        if digest_file(file)!=expected: raise ValueError('Source has changed: '+name)

def documents(text):
    groups={}
    doc=None
    for block in text.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("# newdoc id = "):
                key=line.split(" = ",1)[1]
                if key in groups:raise ValueError("Duplicate GUM ID")
                doc=groups[key]=dict(id=key,sentences=[],complete=True,attribution={})
            elif line.startswith(("# meta::author = ","# meta::title = ","# meta::sourceURL = ","# meta::genre = ")):
                key,value=line[8:].split(" = ",1);doc["attribution"][key]=value
            elif line.startswith("# text = "):
                sentence=line[9:].strip()
                if not sentence.strip(" _") or sentence.casefold() in ("[redacted]","[deleted]","[removed]"):
                    doc["complete"]=False
                doc["sentences"].append(sentence)
    return groups

def previous_spans(folder,panel):
    previous={r['id'] for r in json.loads(panel.read_bytes())['selected']}
    docs=documents((folder/'en_gum-ud-test.conllu').read_text('utf8'))
    spans=set()
    for key in previous:
        words=' '.join(docs[key]['sentences']).casefold().split()
        # A whole prior evaluation document is a conservative exclusion set.
        for i in range(len(words)-31): spans.add(' '.join(words[i:i+32]))
    return previous,spans

def pick(folder,panel):
    import pyarrow.parquet as parquet
    previous,overlap=previous_spans(folder,panel)
    all_rows={}
    gum=documents((folder/'en_gum-ud-dev.conllu').read_text('utf8'))
    entries=[(d['id'],' '.join(d['sentences']),d['attribution']) for d in gum.values()
             if d['complete'] and d['id'] not in previous and 'reddit' not in d['id'].lower()]
    def keep(tag,entries):
        selected=[]
        eligible=0
        excluded_overlap=0
        for key,text,attr in entries:
            ws=text.casefold().split()
            if len(ws)<160:continue
            h=digest('prospective-cache-v1|'+tag+'|'+key)
            if any(' '.join(ws[i:i+32]) in overlap for i in range(min(len(ws)-31,160))):
                excluded_overlap+=1
                continue
            eligible+=1
            selected.append((h,dict(corpus=tag,id=key,text=text,text_sha256=digest(text),selection_sha256=h,attribution=attr)))
        selected.sort(key=lambda x:x[0])
        if len({r['id'] for _,r in selected})!=len(selected): raise ValueError('Duplicate IDs')
        return dict(eligible=eligible,excluded_overlap=excluded_overlap,documents=[x for _,x in selected[:32]])
    all_rows['gum-dev']=keep('gum-dev',entries)
    def wiki():
        table=parquet.ParquetFile(folder/'simple.parquet')
        for batch in table.iter_batches(batch_size=1024,columns=['id','title','text','url']):
            for row in batch.to_pylist():
                yield str(row['id']),row['text'],dict(title=row['title'],sourceURL=row['url'])
    all_rows['simplewiki']=keep('simplewiki',wiki())
    return all_rows

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=Path,required=True)
    parser.add_argument('--old-panel',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    a.sources.mkdir(exist_ok=True,parents=True)
    fetch(a.sources)
    data=pick(a.sources,a.old_panel)
    a.output.write_bytes((json.dumps(data,ensure_ascii=False,indent=2)+'\n').encode())
    for name,panel in data.items():print(name,panel['eligible'],len(panel['documents']),panel['excluded_overlap'])
