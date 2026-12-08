"""Write every free binary decision and exact three-action rejection for the natural document."""
from fractions import Fraction as Q
from itertools import combinations
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def build(root):
    data=json.loads((root/'native-ledger.json').read_bytes())
    names=data['names']; docs=[row for row in data['rows'] if row['doc']=='doc08']
    def mean(t,a):
        return sum(Q(float.fromhex(row['scores_hex'][names.index(t)][names.index(a)])) for row in docs)/len(docs)
    catalogue=[n for n in names if n!='teacher']; teachers=['IQ4_XS','Q4_1','Q4_K_S']; triple=['IQ4_NL','Q3_K_M','Q4_K_M']; delta=Q(63,100)
    def actions(d):
        eligible=[t for t in teachers if t not in d]; out=[]
        for a in d:
            trials=[]
            for t in eligible:
                best=min(d,key=lambda b:mean(t,b)); trials.append((mean(t,a)-mean(t,best),t,best))
            regret,t,best=max(trials,default=(Q(0),None,None))
            out.append({'action':a,'worst_excess':str(regret),'value':float(regret),'witness_teacher':t,'witness_best':best})
        return out
    pairs=[];values={}
    for size in range(2,len(catalogue)+1):
        for d in combinations(catalogue,size):
            scores=actions(d); best=min(scores,key=lambda a:Q(a['worst_excess']))
            values[d]=Q(best['worst_excess'])
            if size==2:
                pairs.append({'pair':list(d),'approved_action':best['action'],'worst_excess':best['worst_excess'],'value':best['value'],'eligible_teachers':[t for t in teachers if t not in d]})
    b=max(v for d,v in values.items() if len(d)==2);f=max(values.values()); triple_scores=actions(triple)
    assert b<=delta<f and min(Q(a['worst_excess']) for a in triple_scores)==f
    output={'source_commit':data['commit'],'architecture':'Gemma-3-270m-it','unit':'doc08','rows':[{k:r[k] for k in ('row','doc','position0','target_id')} for r in docs], 'catalogue':catalogue,'teachers':teachers,'delta':str(delta),'number_of_free_pairs':len(pairs),'nonempty_compatible_menus_of_size_at_least_two':sum(any(t not in d for t in teachers) for d in values),'binary_limit':str(b),'binary_value':float(b),'full_limit':str(f),'full_value':float(f),'positive_width':str(f-b),'width_value':float(f-b),'pairs':pairs,'triple':triple,'full_actions':triple_scores,'three_by_three_exact_means':{t:{a:str(mean(t,a)) for a in triple} for t in teachers},'three_by_three_position_native_hex':{str(row['row']):{t:{a:row['scores_hex'][names.index(t)][names.index(a)] for a in triple} for t in teachers} for row in docs}}
    return output


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    result=build(root)
    path=root/'doc08-witness.json'
    if path.is_file():
        assert json.loads(path.read_bytes())==result
    else:
        path.write_text(json.dumps(result,indent=2)+'\n',encoding='ascii')
    print(result['binary_limit'],result['full_limit'],result['positive_width'])

