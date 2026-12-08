"""Exhaust deterministic non-self cells and menus using exact means of binary64 observations."""
import argparse
from fractions import Fraction
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 8
ALL = (1 << N) - 1
BITS = [tuple(i for i in range(N) if m & (1 << i)) for m in range(ALL+1)]
PAIRS = [tuple((1 << a) | (1 << b) for a,b in combinations(BITS[m], 2)) for m in range(ALL+1)]


def units(rows):
    for i, row in enumerate(rows):
        yield 'row%02d' % i, [i]
    docs = sorted(set(row['doc'] for row in rows))
    for doc in docs:
        yield doc,[i for i,row in enumerate(rows) if row['doc']==doc]
    for index in range(2):
        yield 'panel%d' % (index+1),[i for i,row in enumerate(rows) if row['doc'] in docs[index*6:(index+1)*6]]
    yield 'pooled',list(range(len(rows)))


def table(rows, indices):
    native = [[[None if v is None else float.fromhex(v).as_integer_ratio() for v in row] for row in rows[i]['scores_hex']] for i in indices]
    den = max(q[1] for mat in native for row in mat for q in row if q is not None)
    s = [[0 if a==t else sum(m[t][a][0]*(den//m[t][a][1]) for m in native) for a in range(N)] for t in range(N)]
    return s,den*len(indices)


def all_values(s):
    # Exact H as a function of the effective teacher mask and menu. Reachable
    # inputs never read a diagonal score. Empty and singleton menus have cost 0.
    h = [[0]*(ALL+1) for _ in range(ALL+1)]
    for d in range(1,ALL+1):
        if len(BITS[d]) < 2:
            continue
        free = ALL ^ d
        regrets = {t: [s[t][a]-min(s[t][b] for b in BITS[d]) for a in BITS[d]] for t in BITS[free]}
        tmask = free
        while tmask:
            h[d][tmask] = min(max(regrets[t][i] for t in BITS[tmask]) for i in range(len(BITS[d])))
            tmask = (tmask-1)&free
    return h


def initial():
    return dict(tested=0, negative=0, equal=0, positive=0, material=0, cross_1e4=0, cross_2e4=0,
                material_cross_1e4=0, material_cross_2e4=0, max_gap=None)


def apply_count(q, c, d, b, f, den):
    q['tested']+=1
    g = f-b
    if g<0:
        q['negative']+=1
    elif g==0:
        q['equal']+=1
    else:
        q['positive']+=1
        material = g*5000 >= den
        q['material']+=int(material)
        for label, k in [('1e4',10000),('2e4',5000)]:
            cross = b*k<=den<f*k
            q['cross_'+label]+=int(cross)
            q['material_cross_'+label]+=int(cross and material)
    if q['max_gap'] is None or q['max_gap'][4] < g:
        q['max_gap']=[c,d,b,f,g]


def certify(s,c,d):
    def excess(t,a,mask):
        w = min(BITS[mask],key=lambda b:s[t][b])
        return s[t][a]-s[t][w],w
    pairs = []
    for pair in PAIRS[d]:
        choices = [(max((excess(t,a,pair)[0] for t in BITS[c & ~pair]), default=0),a) for a in BITS[pair]]
        bound,action = min(choices)
        pairs.append([pair,action,bound])
    rejected = []
    for a in BITS[d]:
        val,t,w = max((excess(t,a,d)[0],t,excess(t,a,d)[1]) for t in BITS[c & ~d])
        rejected.append([a,t,w,val])
    return {'pairs':pairs,'full_actions':rejected}


def dump_line(stream,row):
    stream.write((json.dumps(row,separators=(',',':'))+'\n').encode())


def analyze(unit,s,den,teacher_bit,streams):
    h = all_values(s)
    roles = {'original7':(ALL ^ teacher_bit, ALL ^ teacher_bit),
             'service':(ALL, ALL ^ teacher_bit),'eight':(ALL,ALL)}
    result = {'units_per_nat':den,'roles':{}}
    for name,(teachers, candidates) in roles.items():
        gs = {k:initial() for k in ('whole','local_disjoint','local_3by3','local_3by3_ref_teacher','local_overlapping')}
        menus = [d for d in range(1,ALL+1) if d&candidates==d and len(BITS[d])>=2]
        for c in range(1,ALL+1):
            if c&teachers != c:
                continue
            costs = [h[d][c&~d] for d in range(ALL+1)]
            pair = max((d for d in menus if len(BITS[d])==2),key=costs.__getitem__)
            full = max(menus,key=costs.__getitem__)
            b, f = costs[pair], costs[full]
            k = 3 if name=='original7' else 4
            assert max(costs[d] for d in menus if len(BITS[d])<=k) == f
            apply_count(gs['whole'],c,full,b,f,den)
            dump_line(streams[0],[unit,name,c,pair,full,b,f])
            for d in menus:
                if len(BITS[d])<3 or not (c&~d):
                    continue
                binary = max(costs[q] for q in PAIRS[d])
                obj = costs[d]
                what = 'local_overlapping' if c&d else 'local_disjoint'
                apply_count(gs[what],c,d,binary,obj,den)
                if not (c&d) and len(BITS[c])==len(BITS[d])==3:
                    apply_count(gs['local_3by3'],c,d,binary,obj,den)
                    if c&teacher_bit:
                        apply_count(gs['local_3by3_ref_teacher'],c,d,binary,obj,den)
                if obj>binary:
                    dump_line(streams[1],[unit,name,c,d,binary,obj])
                    if (obj-binary)*5000 >= den:
                        witness = certify(s,c,d)
                        assert max(p[2] for p in witness['pairs'])==binary
                        assert min(p[3] for p in witness['full_actions'])==obj
                        dump_line(streams[2],[unit,name,c,d,binary,obj,witness])
        result['roles'][name] = gs
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE/'native-ledger.json')
    p.add_argument('--output',type=Path,default=HERE)
    args=p.parse_args(); args.output.mkdir(exist_ok=True,parents=True)
    data = json.loads(args.source.read_bytes())
    report = {'source_sha256':hashlib.sha256(args.source.read_bytes()).hexdigest(),'names':data['names'], 'units':{}}
    teacher_bit = 1<<data['names'].index('teacher')
    paths = [args.output/n for n in ('all-cells.jsonl.gz','local-positive.jsonl.gz','material-certificates.jsonl.gz')]
    streams = [gzip.GzipFile(str(p),mode='wb',mtime=0) for p in paths]
    try:
        for unit,ids in units(data['rows']):
            s,den = table(data['rows'],ids)
            rec = analyze(unit,s,den,teacher_bit,streams)
            rec['rows']=ids
            report['units'][unit]=rec
            r = rec['roles']['service']
            print(unit, 'whole, local 3x3, material:',r['whole']['positive'],r['local_3by3']['positive'],r['local_3by3']['material'],flush=True)
    finally:
        for stream in streams:
            stream.close()
    report['record_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (args.output/'menu-results.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='ascii')


if __name__=='__main__':
    main()

