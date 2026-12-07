"""Compare frozen per-pair intervals with released dense cell means; never load a teacher."""
import argparse
import csv
import json
from pathlib import Path
from panel_io import digest

GAMMA=.0001
PRIMARY=('pythia-160m-50304','granite-4.0-350m-100352')


def read(p):return json.loads(p.read_bytes())


def sign(v):return int(v>0)-int(v<0)


def score(config,truth_path,root,out):
    data=read(truth_path);receipt=root/'packet-only-receipts.json'
    committed=read(receipt)['evidence_sha256'][config]
    packet_manifest=read(root/config/'packet-manifest.json')
    nrows=sum(len(c['absolute_rows']) for c in packet_manifest['cells'].values())
    valid=packet_manifest['vocab']
    if 'dense_npy_payload_bytes' in data:
        if data['dense_npy_payload_bytes']!=4*nrows*valid:raise ValueError('Released vocabulary width differs')
    elif data.get('valid',data.get('vocab'))!=valid:raise ValueError('Missing or different released vocabulary width')
    records=[];stats={}
    for filename,expected in sorted(committed.items()):
        if filename=='packet-manifest.json':continue
        p=root/config/filename
        if digest(p)!=expected:raise ValueError('Post-freeze change: '+str(p))
        packet=read(p);method=p.stem
        if data['family']!=packet['family']:raise ValueError('Wrong released family')
        for corpus,c in packet['cells'].items():
            truth=data['cells'][corpus]['true_mean_dense_kl']
            if set(truth)!=set(c['upper_regret']):raise ValueError('Candidate set differs')
            winner=min(truth,key=lambda n:(truth[n],n))
            if 'winner' in data['cells'][corpus] and data['cells'][corpus]['winner']!=winner:
                raise ValueError('Released winner inconsistent')
            info=max(truth.values())-truth[winner]>GAMMA
            item={'bytes':c['bytes_read'],'true_winner':winner,'strict_decisions':0,'strict_wrong':0,
                  'material_pairs':0,'material_decided':0,'coverage_misses':0,'pairs':len(c['pair_intervals']),
                  'material_cell':info,'max_true_regret':max(truth.values())-truth[winner],
                  'gamma_actions':c['certified_gamma_actions'],'opened_rows':c['opened_rows']}
            point_methods={'native_point':(c['b13032_point_choice'],c['b13032_truncated_point_kl']),
                           'bin_center':(c['bin_center_choice'],c['bin_center_cross_entropy']),
                           'interval_midpoint':(c['interval_midpoint_choice'],None)}
            for rule,(choice,by_model) in point_methods.items():
                item[rule]={'choice':choice,'true_regret':truth[choice]-truth[winner] if choice else None,
                            'sign_errors':0 if choice else None,'material_sign_errors':0 if choice else None}
            for pair,(lo,hi) in c['pair_intervals'].items():
                a,b=pair.split('/');g=truth[a]-truth[b]; cert=-1 if hi<0 else int(lo>0)
                material=abs(g)>GAMMA
                item['strict_decisions']+=int(bool(cert));item['strict_wrong']+=int(bool(cert) and sign(g)!=cert)
                item['material_pairs']+=int(material);item['material_decided']+=int(material and bool(cert))
                item['coverage_misses']+=int(not lo<=g<=hi)
                point={}
                for rule,(choice,by_model) in point_methods.items():
                    if not choice:point[rule]=None;continue
                    x=by_model[a]-by_model[b] if by_model is not None else .5*(lo+hi)
                    point[rule]=x;item[rule]['sign_errors']+=int(sign(x)!=sign(g))
                    item[rule]['material_sign_errors']+=int(material and sign(x)!=sign(g))
                records.append([config,corpus,method,pair,g,lo,hi,int(lo<=g<=hi),cert,material,
                                point['native_point'],point['bin_center'],point['interval_midpoint']])
            if item['coverage_misses'] or item['strict_wrong']:raise ValueError('Failed containment on '+method+' '+corpus)
            if any(truth[n]-truth[winner]>GAMMA for n in c['certified_gamma_actions']):
                raise ValueError('False tolerance certificate')
            stats.setdefault(corpus,{})[method]=item
    out.mkdir(parents=True,exist_ok=True)
    with (out/(config+'-pairs.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['config','corpus','reader','pair','true_A_minus_B','lo','hi',
                   'covered','certificate_sign','material','native_point_gap','bin_center_gap','interval_midpoint_gap'])
        w.writerows(records)
    result={'configuration':config,'family':data['family'],'release_sha256':digest(truth_path),'packet_receipt_sha256':digest(receipt),'cells':stats}
    (out/(config+'-stats.json')).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf8')


def combine(out):
    rows=[]
    for config in PRIMARY:
        stats=read(out/(config+'-stats.json'))['cells']
        if set(stats)!={'gum-dev','simplewiki'}:raise ValueError('Incomplete or unexpected corpus')
        for corpus,methods in stats.items():
            bits=[b for b in [4,6,8,12,16] if methods['prefix-'+str(b)]['gamma_actions']]
            x=methods['prefix-8'];n=methods['native16-16'];m=methods['matched-rows-8']
            rows.append({'configuration':config,'corpus':corpus,'first_certified_tested_bits':min(bits,default=None),
                         'certified_by_8':any(b<=8 for b in bits),'informative_cell':x['material_cell'],
                         'true_winner':x['true_winner'],'dense_winner_certified_at_8':x['true_winner'] in x['gamma_actions'],
                         'stock_winner':n['native_point']['choice'],'matched_8_point_winner':m['native_point']['choice'],
                         'matched_8_gamma_actions':m['gamma_actions']})
    fam_info={cfg:any(x['configuration']==cfg and x['certified_by_8'] and x['informative_cell'] for x in rows) for cfg in PRIMARY}
    count=sum(x['certified_by_8'] for x in rows)
    gate={'cells':rows,'qualifying_cells_out_of_four':count,'informative_by_family':fam_info,
          'registered_storage_gate':count>=3 and all(fam_info.values())}
    (out/'native-gate.json').write_text(json.dumps(gate,indent=2,sort_keys=True)+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='op',required=True)
    a=sub.add_parser('score');a.add_argument('--configuration',required=True);a.add_argument('--released-report',required=True,type=Path)
    a.add_argument('--prediction-root',required=True,type=Path);a.add_argument('--output',required=True,type=Path)
    a=sub.add_parser('combine');a.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.op=='score':score(a.configuration,a.released_report,a.prediction_root,a.output)
    else:combine(a.output)

