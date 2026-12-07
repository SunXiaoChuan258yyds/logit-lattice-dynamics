"""Check aggregate integer evidence, bijections, sparse map, source identity and head replay."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from fractions import Fraction
import numpy as np

HERE=Path(__file__).resolve().parent
GRID=1<<40

def load(name):
    return json.loads((HERE/name).read_bytes())

def read():
    smol=load('smol-result.json')
    qwen=load('qwen-scores.json')
    sparse=load('smol-sparse.json')
    native=load('smol-native-head.json')
    out={}
    for name,res in [('smol',smol),('qwen',qwen)]:
        n,v=res['rows'],res['vocabulary']
        pm=np.load(HERE/(name+'-permutation.npy'),allow_pickle=False)
        assert len(pm)==v and np.array_equal(np.sort(pm),np.arange(v))
        assert int((pm!=np.arange(v)).sum())==res['zero_open']['moved']
        scenarios={'identity':res['identity']['ticks'],'fixed':res['zero_open']['attained']['ticks']}
        if name=='smol': scenarios['sparse']=sparse['ticks']
        actual={k:[0,0] for k in scenarios}
        stream={k:set() for k in scenarios}
        with gzip.open(HERE/(name+'-rows.csv.gz'),'rt',encoding='utf8',newline='') as f:
            for r in csv.DictReader(f):
                l,h=int(r['lower_ticks']),int(r['upper_ticks'])
                key=r['scenario']; i=int(r['row'])
                assert i not in stream[key] and r['same_ids_and_logits_above_cutoff']=='1' and l<=h
                assert len(bytes.fromhex(r['fp32_valid_logits_sha256']))==32
                stream[key].add(i)
                actual[key][0]+=l;actual[key][1]+=h
        assert actual==scenarios and all(t==set(range(n)) for t in stream.values())
        if name=='smol': assert len(res['opened'])==59
        out[name]={k:[x/(n*GRID) for x in ticks] for k,ticks in actual.items()}
    swaps=(HERE/'smol-sparse-swaps.bin').read_bytes()
    ids=np.frombuffer(swaps,dtype='<u2')
    assert len(np.unique(ids))==len(ids)==2*sparse['swaps'] and len(swaps)==sparse['raw_swap_table_bytes']
    assert hashlib.sha256(swaps).hexdigest()==sparse['raw_swap_table_sha256']
    assert sparse['ticks'][0]*10000>sparse['denominator']
    assert smol['identity']['ticks'][1]*10000 < -smol['identity']['denominator']
    assert smol['zero_open']['attained']['ticks'][0]*10000>smol['identity']['denominator']
    assert all(x['native_bit_mismatches']==0 and x['total_logits']==236*49152 for x in native.values())
    interp=load('interpolation-result.json')
    assert interp['ewt']['mod_65521_rank']==192 and interp['wiki']['mod_65521_rank']==236
    dual=load('qwen-dual-exact.json')
    discounts=0
    seen=set()
    with gzip.open(HERE/'qwen-dual-donors.csv.gz','rt',encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            source_id,price,maximum,discount=(int(row[name]) for name in ['source_id','old_price','all_destination_max','decrease'])
            assert source_id not in seen and discount==max(0,price-maximum)
            seen.add(source_id)
            discounts+=discount
    assert len(seen)==dual['checked_donors']==8192 and discounts==dual['integer_discount']
    upper=(Fraction(*dual['original_upper_fraction'])+Fraction(dual['integer_gain']-discounts,
          dual['rows']*dual['sx']*dual['sy'])+Fraction(*dual['quantization_error_fraction']))
    assert upper==Fraction(*dual['upper_fraction']) and upper < Fraction(-1,10000)
    groups=load('smol-signatures.json')
    assert len(groups['articles'])==59 and all(r['all_remaining_groups_equal_across_entire_template'] for r in groups['articles'])
    assert groups['complete_nonsingleton_groups']==[[5,9],[7,45175]]
    opened=load('qwen-open-direct.json')
    assert len(opened)==22 and all(row['relaxed']['ticks'][1]*10000 < -row['relaxed']['denominator'] for row in opened.values())
    physical=load('physical-reencoding.json')
    for nm,report in [('qwen',qwen),('smol',smol)]:
        record=physical[nm]
        assert record['reencoded_physical_rows']==report['rows'] and record['bytes_compared']==report['rows']*6144
        assert record['attained_ticks']==report['zero_open']['attained']['ticks']
        assert record['map_sha256']==hashlib.sha256((HERE/(nm+'-permutation.npy')).read_bytes()).hexdigest()
    assert physical['qwen']['packet_sha256']==load('qwen-independent.json')['rederived_packet_sha256']
    archived=next((p/'results/market/head512.bin' for p in HERE.parents if (p/'results/market/head512.bin').is_file()),None)
    if archived is not None:
        assert physical['qwen']['packet_sha256']==hashlib.sha256(archived.read_bytes()).hexdigest()
    out['qwen']['common_assignment_upper']=float(upper)
    return out

if __name__=='__main__':
    print(json.dumps(read(),indent=2))
