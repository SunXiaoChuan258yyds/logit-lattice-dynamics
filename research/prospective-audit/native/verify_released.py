"""Independent aggregation of native results from per-document dense scores and public receipts."""
import csv
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CONFIG={'pythia-160m-50304':'pythia-160m','granite-4.0-350m-100352':'granite-4.0-350m','pythia-160m-50277':'pythia-valid-50277'}
PRIMARY=list(CONFIG)[:2]
TOL=.0001

def read(p):return json.loads(p.read_bytes())
def sign(x):return int(x>0)-int(x<0)

def main():
    truthroot=ROOT.parent/'results';out=ROOT/'results';pred=ROOT/'predictions'
    records=[];checks=0;maxdiff=0.
    for cfg,tag in CONFIG.items():
        t=read(truthroot/tag/'report.json');candidates=t['names']
        with (out/(cfg+'-pairs.csv')).open() as h:csvs=list(csv.DictReader(h))
        stats=read(out/(cfg+'-stats.json'))['cells']
        for corpus,cell in t['cells'].items():
            docs=cell['per_doc_dense_kl']
            assert len(docs)==cell['N'] and all(len(row)==len(candidates) for row in docs)
            means={n:math.fsum(row[i] for row in docs)/len(docs) for i,n in enumerate(candidates)}
            assert all(math.isclose(means[n],cell['true_mean_dense_kl'][n],abs_tol=5e-14) for n in candidates)
            best=min(means,key=lambda n:(means[n],n))
            first=next((w for w in (4,6,8,12,16) if stats[corpus]['prefix-'+str(w)]['gamma_actions']),None)
            by_method={}
            for method,frozen in stats[corpus].items():
                rr=[r for r in csvs if r['corpus']==corpus and r['reader']==method]; assert len(rr)==len(candidates)*(len(candidates)-1)//2
                pt={}
                for rule in ['native_point_gap','bin_center_gap','interval_midpoint_gap']:pt[rule]=[]
                rank_count=0;true_material=0
                for r in rr:
                    a,b=r['pair'].split('/');ia,ib=candidates.index(a),candidates.index(b)
                    g=math.fsum(row[ia]-row[ib] for row in docs)/len(docs)
                    maxdiff=max(maxdiff,abs(g-float(r['true_A_minus_B'])))
                    lo,hi=float(r['lo']),float(r['hi']);assert lo<=g<=hi
                    cert=-1 if hi<0 else int(lo>0);assert cert==int(r['certificate_sign']) and (not cert or cert==sign(g))
                    true_material+=int(abs(g)>TOL);rank_count+=int(bool(cert));checks+=1
                    for rule in pt:
                        if r[rule]:pt[rule].append((float(r[rule])-g,sign(float(r[rule]))!=sign(g),abs(g)>TOL))
                assert rank_count==frozen['strict_decisions'] and true_material==frozen['material_pairs']
                for n in frozen['gamma_actions']:assert means[n]-means[best]<=TOL
                by_method[method]={'strict_pairs':rank_count,'total_pairs':len(rr),'true_material_pairs':true_material,
                    'gamma_actions':frozen['gamma_actions'],
                    'point':{k:{'mae':math.fsum(abs(x) for x,_,_ in v)/len(v),'wrong_signs':sum(y for _,y,_ in v),
                                  'material_wrong_signs':sum(y and z for _,y,z in v)} for k,v in pt.items() if v}}
            s=stats[corpus];p8=s['prefix-8'];n=s['native16-16'];sub=s['matched-rows-8']
            records.append({'configuration':cfg,'corpus':corpus,'winner':best,'fixed_incumbent':read(ROOT.parent/'predictions'/tag/'predictions.json')['cells'][corpus]['initial'],
                    'worst_minus_best':max(means.values())-means[best],'runner_up_margin':sorted(means.values())[1]-means[best],
                    'dense_means':means,'first_certified_bits':first,'prefix8_strict_pairs':p8['strict_decisions'],
                    'prefix8_certified':p8['gamma_actions'],'native16_point':n['native_point']['choice'],
                    'matched8_point':sub['native_point']['choice'],'matched8_certified':sub['gamma_actions'],'methods':by_method})
    assert maxdiff<1e-13
    pr=[r for r in records if r['configuration'] in PRIMARY];assert len(pr)==4
    accepted=[r for r in pr if r['first_certified_bits'] is not None and r['first_certified_bits']<=8]
    gate=(len(accepted)>=3 and all(any(r['configuration']==c and r['worst_minus_best']>TOL for r in accepted) for c in PRIMARY))
    declared=read(out/'native-gate.json')
    assert declared['qualifying_cells_out_of_four']==len(accepted) and declared['registered_storage_gate']==gate
    data={'rows_of_released_pairwise_bounds_checked':checks,'max_difference_between_two_dense_averages':maxdiff,
          'registered_primary_gate':gate,'qualifying_primary_cells':len(accepted),'separate_sensitivity_cells':2,'cells':records}
    (out/'independent-validation.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf8')
    lines=['# Prospective native cache results','','The three frozen packet configurations were scored against their released dense cell means. Their six cells and eleven readers yielded '+str(checks)+' pairwise intervals. All contain the independently averaged per-document dense differences; no certified strict sign was wrong. The preregistered storage gate '+('passed' if gate else 'failed')+' in '+str(len(accepted))+' of four primary cells, with informative primary cells in each family.','',
         '| Configuration | Corpus | Dense winner | Runner-up margin | Largest regret | First tested bits | Strict pairs at 8 | Matched 8-bit point / certified count |',
         '|---|---|---|---:|---:|---:|---:|---|']
    for r in records:
        lines.append('| '+' | '.join([r['configuration'],r['corpus'],r['winner'],format(r['runner_up_margin'],'.8g'),format(r['worst_minus_best'],'.8g'),
            str(r['first_certified_bits']),str(r['prefix8_strict_pairs'])+'/'+str(r['methods']['prefix-8']['total_pairs']),
            r['matched8_point']+' / '+str(len(r['matched8_certified']))])+' |')
    lines+=['','Official-reader estimates in this table use the pinned b13032 source semantics on the nonconsecutive positions. Full native point and matched-row point scores, their signed errors, material reversals, and all lower and upper endpoints are retained in the per-configuration CSV and JSON. The equal-byte comparator reads complete articles while the progressive method reads higher bits for every article. Point winner agreement and a deterministic tolerance guarantee are separate outcomes.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8');print(checks,gate,maxdiff)
if __name__=='__main__':main()

