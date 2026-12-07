"""Closed-data arithmetic and cumulative byte replay for the retrospective two-format policy."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
NATIVE=ROOT/'native'
WIDTHS=(4,6,8,12,16)
CONFIG={'pythia-160m':50304,'granite-4.0-350m':100352}

def read(p):return json.loads(p.read_bytes())
def sha(x):return hashlib.sha256(x).hexdigest()
def verify_hash(path,expected):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    if h.hexdigest()!=expected:raise ValueError('Archived bytes changed: '+str(path))

def audit(captures,packs):
    rows=[];store={};base={}
    for fam,vocab in CONFIG.items():
        cap=captures/fam;pp=packs/(fam+'-'+str(vocab))
        forecast=read(ROOT/'predictions'/fam/'predictions.json');report=read(ROOT/'results'/fam/'report.json')
        meta=read(cap/'meta.json');m=read(pp/'packet-manifest.json');names=forecast['names'];seg=512*12
        full=report['bytes_per_doc']['full']
        assert full==4*vocab*4 and (cap/'head512.bin').stat().st_size==len(meta['rows'])*seg
        assert all(sha((cap/s).read_bytes())==forecast['input_sha256'][s] for s in ['meta.json','head512.bin'])
        verify_hash(pp/'packet-manifest.json',sha((NATIVE/'predictions'/(fam+'-'+str(vocab))/'packet-manifest.json').read_bytes()))
        total_native=0;raw_words=0
        for cell,rr in report['cells'].items():
            f=forecast['cells'][cell];inc=f['initial'];a=names.index(inc)
            assert inc==rr['initial'] and rr['certified'] and rr['actual_fixed']==rr['paid_full_record_count']
            docids=f['doc_ids'];upper=[sum(x[a][j] for x in f['upper_ticks']) for j in range(len(names))]
            tau=f['threshold_ticks'];assert upper==rr['upper_regret_ticks_by_rival'][0]
            # Replay the registered sparse order and signed integer decision, including its first success.
            trace=rr['upper_regret_ticks_by_rival'];first=next(i for i,row in enumerate(trace) if max(row)<=tau)
            assert first==rr['actual_fixed'] and list(f['order'])==list(rr['order'])
            spec=m['cells'][cell];ids=spec['absolute_rows'];assert len(ids)==96 and ids==list(range(ids[0],ids[0]+len(ids)))
            row0=ids[0];budget=len(ids)*seg
            def get_native(width):return read(NATIVE/'predictions'/(fam+'-'+str(vocab))/('prefix-'+str(width)+'.json'))['cells'][cell]
            cert=[b for b in WIDTHS if inc in get_native(b)['certified_gamma_actions']]
            native_bits=cert[0] if cert else None
            ncost=spec['prefix_bytes'][str(native_bits)] if native_bits is not None else None
            # Retrospective physical teacher-byte replay. Audited interval records supply the checkpoint arithmetic.
            with (cap/'head512.bin').open('rb') as sf:
                sf.seek(row0*seg);sparse_raw=sf.read(budget)
            assert len(sparse_raw)==budget
            ev=[{'file':'head512.bin','offset':row0*seg,'bytes':len(sparse_raw),'sha256':sha(sparse_raw)}]
            which='top512';spent=budget
            if max(upper)>tau:
                prev=0;h=hashlib.sha256();which='fall_back_to_registered_sparse'
                with (pp/spec['progressive_file']).open('rb') as nf:
                    for width in WIDTHS:
                        stop=spec['prefix_bytes'][str(width)]
                        raw=nf.read(stop-prev);assert len(raw)==stop-prev;h.update(raw)
                        assert h.hexdigest()==spec['prefix_sha256'][str(width)]
                        ev.append({'file':spec['progressive_file'],'bits':width,'offset':prev,'bytes':len(raw),'cumulative_sha256':h.hexdigest()})
                        spent+=len(raw);prev=stop
                        if inc in get_native(width)['certified_gamma_actions']:
                            which='native'+str(width);break
                if which=='fall_back_to_registered_sparse':
                    # File metadata is charged once per family in the separate cold-reader scenario.
                    # The same sealed incumbent and original sparse order continue after native abstention.
                    docs={d:[i for i in ids if meta['rows'][i]['id']==d] for d in docids}
                    with (cap/'teacher.npy').open('rb') as tf:
                        version=np.lib.format.read_magic(tf)
                        parse=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
                        shape,fortran,dtype=parse(tf);start=tf.tell()
                        assert not fortran and dtype.str=='<f4' and shape==(len(meta['rows']),vocab)
                        for step,doc in enumerate(f['order'],1):
                            indexes=docs[doc];assert len(indexes)==4 and indexes==list(range(indexes[0],indexes[0]+4))
                            offset=start+indexes[0]*4*vocab;tf.seek(offset);raw=tf.read(full);assert len(raw)==full
                            ev.append({'file':'teacher.npy','doc':doc,'offset':offset,'bytes':len(raw),'sha256':sha(raw)})
                            spent+=len(raw)
                            if max(trace[step])<=tau:break
            sparse_cost=budget+first*full
            row={'family':fam,'corpus':cell,'incumbent':inc,'nrows':len(ids),'sparse_packet_bytes':budget,
                 'sparse_zero_read_pass':max(upper)<=tau,'sparse_dense_documents':first,'sparse_full_doc_bytes':full,
                 'sparse_upper_ticks_initial':upper,'sparse_integer_tolerance':tau,'registered_sparse_read_bytes':sparse_cost,
                 'native_first_bits':native_bits,'native_read_bytes':ncost,'new_policy_stop':which,
                 'new_policy_read_bytes':spent,'hindsight_min_of_two_bytes':sparse_cost if ncost is None else min(ncost,sparse_cost),'events':ev}
            expected=budget if first==0 else (budget+ncost if ncost is not None else budget+spec['prefix_bytes']['16']+first*full)
            assert spent==sum(x['bytes'] for x in ev)==expected
            rows.append(row);total_native+=(pp/spec['progressive_file']).stat().st_size;raw_words+=(pp/spec['native_file']).stat().st_size
        sparse=(cap/'head512.bin').stat().st_size;teacher=(cap/'teacher.npy').stat().st_size
        candidates=sum((cap/(n+'.npy')).stat().st_size for n in names)
        native_meta=(pp/'packet-manifest.json').stat().st_size
        store[fam]={'top512':sparse,'native_progressive':total_native,'dual_cache':sparse+total_native,
           'exact_teacher_npy':teacher,'exact_teacher_payload':report['dense_npy_payload_bytes'],
           'teacher_npy_header':teacher-report['dense_npy_payload_bytes'],'registered_sparse_plus_exact':sparse+teacher,
           'dual_with_guaranteed_exact_fallback':sparse+total_native+teacher,
           'extra_original_uint16_archive':raw_words,'actual_producer_packet_writes_r16a_rbp1_top512':sparse+raw_words+total_native,
           'physical_cache_and_exact_capture_total':sparse+raw_words+total_native+teacher,
           'common_meta_json':(cap/'meta.json').stat().st_size,'native_integrity_manifest':native_meta,
           'optional_token_panel_for_reproduction':(cap/'token-panel.json').stat().st_size,'common_candidate_npy_files':candidates}
    fields=['registered_sparse_read_bytes','native_read_bytes','new_policy_read_bytes','hindsight_min_of_two_bytes']
    totals={k:sum(r[k] for r in rows) if all(r[k] is not None for r in rows) else None for k in fields}
    for fld in fields:
        extra=0;cand=0;details={}
        for fam,s in store.items():
            fs=[r for r in rows if r['family']==fam]
            if fld=='registered_sparse_read_bytes':used_native=False;opened=any(r['sparse_dense_documents'] for r in fs)
            elif fld=='native_read_bytes':used_native=True;opened=False
            elif fld=='new_policy_read_bytes':used_native=any(not r['sparse_zero_read_pass'] for r in fs);opened=any(r['new_policy_stop']=='fall_back_to_registered_sparse' for r in fs)
            else:
                used_native=any(r['native_read_bytes'] is not None and r['native_read_bytes']<r['registered_sparse_read_bytes'] for r in fs)
                opened=any((r['native_read_bytes'] is None or r['registered_sparse_read_bytes']<=r['native_read_bytes']) and r['sparse_dense_documents'] for r in fs)
            details[fam]=s['common_meta_json']+int(used_native)*s['native_integrity_manifest']+int(opened)*s['teacher_npy_header']
            extra+=details[fam];cand+=s['common_candidate_npy_files']
        base[fld]={'teacher_payload_and_packet':totals[fld],'cold_shared_headers_and_metadata':extra,
                   'by_family_metadata_and_headers':details,'including_cold_metadata':totals[fld]+extra if totals[fld] is not None else None,
                   'including_cold_metadata_and_candidates':totals[fld]+extra+cand if totals[fld] is not None else None}
    cache_sets = {
        'registered_sparse_read_bytes': ('top512', 'exact_teacher_npy'),
        'native_read_bytes': ('native_progressive',),
        'new_policy_read_bytes': ('top512', 'native_progressive', 'exact_teacher_npy'),
    }
    one_use = {}
    for field, components in cache_sets.items():
        retained = sum(family[name] for family in store.values() for name in components)
        if totals[field] is not None:
            one_use[field] = {'retained': retained, 'plus_one_four_cell_query': retained + totals[field]}
    return {'conditional_on_both_codecs_available':True,'retrospective':True,'new_model_evaluations':0,'cells':rows,
            'four_cell_totals':totals,'cold_read_scenarios':base,'family_storage':store,
            'one_materialization_plus_one_warm_query':one_use}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--captures',required=True,type=Path)
    p.add_argument('--packets',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();out=audit(a.captures,a.packets);a.output.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps(out['four_cell_totals']))

