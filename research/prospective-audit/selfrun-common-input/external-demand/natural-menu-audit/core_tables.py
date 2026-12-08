"""Natural-catalogue tables generated from the compact experimental ledgers and exact witnesses."""
from contextlib import redirect_stdout
from decimal import localcontext
from fractions import Fraction
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def digest(name):
    return hashlib.sha256((HERE/name).read_bytes()).hexdigest()


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,HERE/path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def natural(table):
    game=load('natural_model_replay','replay.py')
    names, data=game.build()
    raw=gzip.decompress((HERE/'audit.json.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()=='c99358f7f00f9e540a8eeeee5488d7704cd93c67510138b0c7f5cf9e8073ca02'
    assert json.loads(raw)==dict(names=names,results=data)
    rows=[]
    for family,label in [('gum','Qwen3.5-0.8B, GUM'),('tiny','TinyLlama, SimpleWiki')]:
        for kind in ('document','batch','pooled'):
            units=[r for r in data[family] if r['kind']==kind]
            if not units:continue
            for scope,key in [('All eligible menus','complete'),('Disjoint 3 teachers / 3 files','restricted')]:
                counter,best=game.counts(units,key)
                rows.append([label,kind,scope,len(units),counter['positive_units'],counter['positive_roles'],
                             counter['role_tests'],counter['at_registered'],f'{float(best[0]) if best else 0:.8f}'])
    # The full supplementary verifier exhausts 3,255,408 Gemma subcatalogues. Bind its outputs,
    # and independently reconstruct every whole-catalogue pair on the strongest document.
    assert digest('gemma/independent-audit.json')=='3a6a13e3c4c4e4a90812b2eb761d7d5601a8608c808e744dc8026a278a654c1f'
    audit=read('gemma/independent-audit.json'); ledger=read('gemma/native-ledger.json'); summary=read('gemma/menu-results.json')
    assert digest('gemma/native-ledger.json')==summary['source_sha256']==audit['score_ledger_sha256']
    assert digest('gemma/menu-results.json')==audit['summary_sha256']
    assert all(digest('gemma/'+p)==h for p,h in summary['record_sha256'].items())
    witness=load('natural_gemma_witness','gemma/make_witness.py').build(HERE/'gemma')
    assert witness==read('gemma/doc08-witness.json') and witness['number_of_free_pairs']==21
    fresh=read('gemma/fresh-forwards.json');assert set(fresh['completed'])==set(ledger['names'])==set(fresh['required'])
    assert all(r['array_file_sha256']==ledger['inputs'][n]['array_sha256'] for n,r in fresh['completed'].items())
    for role,label in [('original7','Gemma, 7 quantizations'),('service','Gemma, 8 teachers / 7 quantizations'),('eight','Gemma, 8 shared files')]:
        for prefix,unit in [('row','position'),('doc','document'),('panel','batch'),('pooled','pooled')]:
            group=[r for k,r in summary['units'].items() if k.startswith(prefix)]
            for scope,key in [('All eligible menus','whole'),('Disjoint 3 teachers / 3 files','local_3by3')]:
                counts=[v['roles'][role][key] for v in group]
                gap=max(Fraction(v['roles'][role][key]['max_gap'][4],v['units_per_nat']) for v in group)
                rows.append([label,unit,scope,len(group),sum(c['positive']>0 for c in counts),sum(c['positive'] for c in counts),
                             sum(c['tested'] for c in counts),sum(c['cross_1e4'] for c in counts),f'{max(float(gap),0):.8f}'])
    table('Deterministic natural-catalogue census on native scores, including zero outcomes',
          ['Files / corpus','Unit','Scope','Units','Positive units','Positive roles','Roles tested','Roles crossing 0.0001 nat','Largest positive width (nat)'],rows)


def transfer(table):
    root=HERE/'gum-replica'; verification=load('natural_transfer_verifier','gum-replica/check_decisions.py').check(root)
    assert verification==read('gum-replica/verification.json')
    native=read('gum-replica/gum-native.json')
    old=read('gum.json')
    forward=read('gum-replica/gum-forwards.json')
    binding=read('gum-replica/gum-score-check.json')
    frozen=read('gum-replica/metadata-before-scores.json')['gguf_and_archived_array_identities']
    buf=gzip.decompress((HERE/'gum.f64.gz').read_bytes())
    assert hashlib.sha256(buf).hexdigest()==old['ledger_sha256']==binding['original_ledger_sha256']
    assert digest('gum-replica/gum-native.json')==binding['fresh_ledger_sha256']
    assert old['names']==native['names'] and set(old['names'])==set(frozen)==set(forward['complete'])
    n=len(native['names'])
    for i,name in enumerate(native['names']):
        actual=forward['complete'][name]
        assert actual['gguf_sha256']==frozen[name]['gguf_sha256'] and actual['archived_full_array_sha256']==frozen[name]['gum_array_sha256']
        for j in range(n):
            if i!=j:
                value,=struct.unpack_from('<d',buf,8*((forward['index']*n+i)*n+j))
                assert value.hex()==native['rows'][0]['scores'][i][j]
    gum=read('gum-replica/gum-decisions.json')['units'][0]; hold=read('gum-replica/holdout-decisions.json')
    assert hold['gamma']=='57/5000' and hold['teachers']==['control','rom','unsloth'] and hold['requested']==['artemis','importance','static']
    pooled=next(r for r in hold['units'] if r['level']=='panel');rows=[]
    def fmt(q):return f'{float(Fraction(q)):.10f}'
    for scope,label in [('restricted','Fixed three'),('whole','Whole six')]:
        for phase,group in [('GUM discovery',[gum]),('SimpleWiki documents',[r for r in hold['units'] if r['level']=='document']),('SimpleWiki pooled',[pooled]),('SimpleWiki positions',[r for r in hold['units'] if r['level']=='position'])]:
            unique=len(group)==1;r=group[0];values=r[scope]
            rows.append([phase,label,len(group),sum(q[scope]['strict_interval'] for q in group),sum(q[scope]['cross_gamma'] for q in group),
                         fmt(values['B']) if unique else 'per unit',fmt(values['F']) if unique else 'per unit',
                         fmt(r['mixed']['max_pair']) if unique and scope=='restricted' else '—',
                         fmt(r['mixed']['full']['value']) if unique and scope=='restricted' else '—'])
    table('GUM discovery and locked SimpleWiki transfer for the same three teachers at 0.0114 nat',
          ['Unit','Action scope','Units','Positive intervals','Crossings at 0.0114','Pure worst pair','Pure triple / worst menu','Mixed worst pair','Mixed triple'],rows)


def pythia(table):
    base='pythia-choices/'
    expected={'losses.npz':'6359b7906a7cab92d75463aaef38ac0886b19da008dabb4858d1a960d0a17a74',
              'witness.json':'da484e2102468fc521caedb20987d6ac53f6a08a244512e8334f3983a23c8994',
              'count-check.json':'3ed2d5e99501c8c1157c3302fc96fbbdad974133c45c71a2ab70e9226bf4c5ed',
              'results.json':'65b86eca4d9cca6249df75fa75d3d9d2df4b2bafabaecf83150a2ea8c04d5aca',
              'known-teacher-results.json':'9ecf214c96ff664d3d52a6d7f04fccfe6493ae6753f6d7b8cc55d00f646616c9'}
    assert all(digest(base+k)==v for k,v in expected.items())
    with localcontext(),redirect_stdout(io.StringIO()):
        witness=load('pythia_decimal_witness',base+'witness.py')
    data=read(base+'results.json');counts=read(base+'count-check.json')['all'];fixed=read(base+'known-teacher-results.json')
    q=data['levels']['question']['all'];assert (q['units'],q['global_strict_gap_units'],q['units_with_interval'])==(counts['questions'],counts['global_gap_questions'],counts['questions_with_sensitivity_interval'])
    assert all((q['counts'][k]['fixed'],q['counts'][k]['positive_interval'])==tuple(pair) for k,pair in counts['fixed_menu_counts_by_size_and_sensitivity'].items())
    rows=[]
    for level in ('question','subject','test'):
        state=data['levels'][level]['all']; rows.append(['Unidentified model',level,state['units'],state['global_strict_gap_units'],state['units_with_interval'],state['global_fixed_units'],'—','—','—'])
    rows.append(['Unidentified model',witness.source['subject']+' example',1,1,1,0,f'{witness.catalogue_pair:.10f}',f'{witness.catalogue_full:.10f}','—'])
    for level in ('subject','question'):
        state=fixed[level]; assert fixed['fixed_teacher']=='12b' and not state['positive_intervals'] and state['global_worst_pair']==state['global_worst_menu']
        full=state['full_menu']; records=state['by_mask']; endpoints=[]
        for mask,r in records.items():
            mask=int(mask)
            if mask.bit_count()>=3:
                pair=max(v['risk'] for m,v in records.items() if int(m).bit_count()==2 and int(m)&mask==int(m))
                assert abs(pair-r['pair'])<=data['epsilon'];endpoints.append(r['risk']-pair)
        assert max(endpoints)<=data['epsilon'] and full['reader']=='6.9b'
        rows.append(['Known 12B, unknown workload',f"{state['states']} {level} states",1,0,0,0,f"{state['global_worst_pair']:.10f}",f"{state['global_worst_menu']:.10f}",f"{full['risk']:.10f} ({full['reader']})"])
    table('Pythia MMLU four-choice KL: unknown identity and fixed 12B reference',
          ['Teacher','Aggregation','Tests','Whole-catalogue positive','Any restricted positive','Whole crossing 0.0001','Worst pair (nat)','Worst menu (nat)','All seven candidates, fixed choice'],rows)


def named_operator(table):
    base='named-operator/'
    assert digest(base+'summary.json')=='b1c8179b984d9eb1d546805285e9267445c5af118520574816674121ad02670c'
    report=read(base+'summary.json')
    assert digest('../sources/grouped-decisions/fle-measurements.json')==report['source_sha256']=='babd3dff35923e34ceb29a7ac761829a163c08563217cae173328558ae8f750c'
    with redirect_stdout(io.StringIO()):
        load('fle_independent_menus',base+'independent.py').verify()
    rows=[]
    for key,label in [('all','All advertised files'),('120GB','Files at most 120 decimal GB')]:
        record=report['catalogues'][key]
        triangles=record['triangles']
        assert record['denominator']==2**len(record['files'])-1
        assert not triangles['possible_global_gamma_union_doubled_units']
        for scaled in ('780','10'):
            tol=int(scaled)/report['units_per_nat']
            point=record['at_gamma'][scaled]
            rounded=record['joint_rounding_at_gamma'][scaled]
            assert rounded['certain']==rounded['unresolved']==0 and rounded['excluded']==point['menus']
            rows.append([label,len(record['files']),record['denominator'],f'{tol:.4f}',point['printed_pairwise_pass'],
                         point['printed_witness'],record['continuous']['printed']['menu_count'],triangles['examined'],
                         triangles['feasible']])
    table('FLE published known-reference KL on three corpora, with joint printed-cell rounding',
          ['Catalogue','Files','Nonempty menus','Tolerance (nat)','Menus passing every pair','Printed witnesses at tolerance',
           'Printed witnesses at any tolerance','Triples checked','Triples feasible under rounding at any tolerance'],rows)

