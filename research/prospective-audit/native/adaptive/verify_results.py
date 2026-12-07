"""Verify real request sequences, integer allocation and independent knapsack lower certificates."""
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
E=HERE/'evidence';S=1<<40;BITS=(4,6,8,12,16);COST=(0,1,2,4,6)

def get(p):return json.loads(p.read_bytes())

def verify():
    compact=[];files={}
    for ticks_path in sorted(E.glob('*-ticks.json')):
        stem=ticks_path.name[:-len('-ticks.json')];data=get(ticks_path)
        sim=get(E/(stem+'-simulated.json'));first=get(E/(stem+'-real-schedule.json'));real=get(E/(stem+'-real.json'))
        U=data['doc_upper_ticks'];docs=data['document_ids'];n=data['nrows'];nr=len(data['rivals'])
        assert 4*len(docs)==n and hashlib.sha256(ticks_path.read_bytes()).hexdigest()==sim['source_ticks_sha256']
        seq=[(docs[i],BITS[z]) for i,z in first['actual_purchases']]
        assert seq==[(x['id'],x['bits']) for x in real['events']]
        assert real['passed'] and sum(x['length'] for x in real['events'])==real['added_bytes']==first['cost_units']*data['vocab']
        assert real['total_bytes']==real['initial_bytes']+real['added_bytes'] and real['final_upper_ticks']==first['final_upper_ticks']
        assert real['range_count_including_initial']==1+len(seq)
        oracle=sim['hindsight_oracle'];a=oracle['assignment']
        total=[sum(U[i][a[i]][j] for i in range(len(docs))) for j in range(nr)]
        assert 10000*max(total)<=n*S and sum(COST[x] for x in a)==oracle['upper_units']
        w=oracle['directional_lower_bound_witness']
        if w:
            b=w['budget'];coeff=w['weights'];best=[0]*(b+1)
            required=sum(wj*(sum(U[i][0][j] for i in range(len(docs)))-n*S//10000) for j,wj in enumerate(coeff))
            for doc in U:
                v=[sum(wj*(doc[0][j]-level[j]) for j,wj in enumerate(coeff)) for level in doc]
                best=[max(h+best[cost-c] for c,h in zip(COST,v) if c<=cost) for cost in range(b+1)]
            assert best[-1]==w['upper_weighted_gain']<required==w['required_weighted_gain']
        fam='pythia-160m' if stem.startswith('pythia-') else 'granite-4.0-350m'
        c=stem[len(fam)+1:];v=data['vocab']
        preds=HERE.parent/'predictions'/(fam+'-'+str(v))
        h=get(preds/'packet-manifest.json')['cells'][c]
        assert all(s['passed']==(data['incumbent'] in get(preds/('prefix-'+str(s['bits'])+'.json'))['cells'][c]['certified_gamma_actions']) for s in sim['uniform_stages'])
        for name,policy in sim['policy_runs'].items():
            hist={int(x):int(y) for x,y in policy['histogram_cost_units'].items()}
            assert sum(hist.values())==1000
            assert math.isclose(sum(k*val for k,val in hist.items())*v/1000,policy['added_bytes']['mean'],rel_tol=1e-15)
        compact.append({'cell':stem,'incumbent':data['incumbent'],'initial_bytes':data['initial_bytes'],
            'full_file_bytes':h['progressive_bytes'],'offline_lookup_prefix_bytes':sum(h['prefix_bytes'].values()),
            'offline_row_rival_bounds':n*nr*5,'uniform':sim['uniform_stop'],
            'mean_added_bytes':{k:r['added_bytes']['mean'] for k,r in sim['policy_runs'].items()},
            'mean_total_bytes':{k:r['total_bytes']['mean'] for k,r in sim['policy_runs'].items()},
            'mean_added_divided_by_oracle':{k:r['mean_added_cost_to_oracle_ratio_bounds'] for k,r in sim['policy_runs'].items()},
            'oracle':oracle,'first_replay':{'component':first['component'],'additional':real['added_bytes'],'total':real['total_bytes'],
                          'ranges':real['range_count_including_initial'],'counts_by_bits':{b:sum(e['bits']==b for e in real['events']) for b in BITS[1:]},
                          'choice_certified':real['passed'],'seconds':real['seconds']}})
        for suffix in ('ticks','simulated','real-schedule','real'):
            p=E/(stem+'-'+suffix+'.json');files[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    if len(compact)!=4:raise ValueError('Four finished cells required')
    out={'protocol_sha256':hashlib.sha256((HERE/'EXPLORATORY.md').read_bytes()).hexdigest(),'dense_truth_used':False,
          'already_seen_uniform_eight_bit_result':True,'cells':compact,'files_sha256':files}
    (E/'summary.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    for q in compact:print(q['cell'],q['initial_bytes'],q['oracle']['lower_units'],q['oracle']['upper_units'],q['mean_added_bytes'],q['first_replay'])
if __name__=='__main__':verify()

