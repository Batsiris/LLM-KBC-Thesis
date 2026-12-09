"""Synthetic casebook checks; reference archives are never opened here."""

import copy
import hashlib
import json
import os
import subprocess
import sys
import time
import tracemalloc
import tarfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from llm_kbc import rag_casebook as d
from llm_kbc._vendor.lm_kbc_2026 import evaluate as official
from test_rag_error_analysis import prepared as prepare_fixture, synthetic_run
from test_rag_object_diagnostics import inputs as object_fixture
from test_rag_retrieval_generation_diagnostics import packed

MODELS = ['one', 'two', 'three', 'four']
enc = d._encoded


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fp(b):
    return {'sha256': sha(b), 'bytes': len(b)}


def ident(n):
    return sha(str(n).encode())


def compact(index=0, *, pattern='00000', vector='UUUU', relation='personHasCityOfDeath', cardinality=1,
            availability='full_candidate_availability'):
    qid, gid = ident(('query', index)), ident(('gold', index))
    q = {'query_id': qid, 'Relation': relation, 'gold_cardinality': cardinality,
         'source_availability': {'status': availability},
         'models': [{'score': {'tp': 0}} for _ in MODELS]}
    states = {s: {'covered': b == '1', 'status': 'covered' if b == '1' else 'absent',
                   'excluded_observation': False} for s, b in zip(d.cross.STAGES, pattern, strict=True)}
    p = {'eligible': True, 'pattern': pattern, 'stages': states}
    g = {'gold_id': gid, 'query_id': qid, 'Relation': relation, 'gold_group_index': 0,
         'fully_resolved': 'A' not in vector, 'shared_failure': vector == 'UUUU',
         'model_outcomes': list(vector), 'availability': dict.fromkeys(d.cross.STAGES, 'verified_nonempty'),
         'policies': {name: copy.deepcopy(p) for name in d.cross.POLICIES}}
    return q, g


def numeric(q, g, *, error=.08, count=1, factors=(), rejected=True, positive=100):
    candidate = {'gold_group_index': 0, 'prediction_index': 0, 'gold_officially_matched': False,
        'prediction_officially_matched': False, 'scale': {'eligible': True, 'factors': list(factors)}}
    return [{'model_id': m, 'query_id': q['query_id'],
        'gold_values': [{'classification': 'finite', 'value': positive}],
        'trace': [{'prediction_index': 0, 'examined_gold': [{'gold_group_index': 0, 'skip_reason': None,
            'official_comparison': {'within_tolerance': not rejected}}]}],
        'populations': {'unmatched_gold_proximity': [{'anchor': {'gold_group_index': 0},
            'candidate_count': count, 'candidates': [copy.deepcopy(candidate) for _ in range(count)],
            'metrics': {'absolute_relative_error': {'value': error, 'reason': None}},
            'scale': {'all_eligible': True, 'all_factors': list(factors)}}]}} for m in MODELS]


@pytest.mark.parametrize('slot,kwargs', [
    ('A1', {}), ('A2', {'availability': 'unresolved_discovery'}),
    ('A3', {'availability': 'partial_candidate_availability'}),
    ('A3', {'availability': 'resolved_no_usable_evidence'}),
    *[(f'{letter}{i}', {'pattern': pattern}) for letter, pattern in [('B', '10000'), ('C', '11100'), ('D', '11111')] for i in range(1, 4)],
    *[(f'E{i}', {'vector': 'MUMU'}) for i in range(1, 4)],
    *[(f'G{i+1}', {'vector': 'U' * i + 'M' + 'U' * (3-i)}) for i in range(4)],
    ('H1', {'relation': 'awardWonBy', 'cardinality': 101}),
    ('H2', {'relation': 'awardWonBy', 'cardinality': 21}),
    ('H3', {'cardinality': 6}),
])
def test_non_numeric_slot_predicates(slot, kwargs):
    q, g = compact(**kwargs)
    matches = d.candidates([q], [g], [], MODELS)
    assert slot in {r['slot'] for r in matches}
    if slot.startswith('H'):
        c = next(r for r in matches if r['slot'] == slot)
        assert c['unit'] == 'query' and c['gold_id'] is None


@pytest.mark.parametrize('slot,error,vector,pattern,factors', [
    ('F1', .08, 'UUUU', '00000', ()), ('F2', 1, 'UUUU', '00000', ()),
    ('F3', 99, 'UUUU', '00000', ('power10_2',)), ('F4', .01, 'MMMM', '00000', ()),
    ('F5', .01, 'UUUU', '11111', ()),
])
def test_numeric_slots(slot, error, vector, pattern, factors):
    q, g = compact(relation='hasArea', vector=vector, pattern=pattern)
    rows = d.candidates([q], [g], numeric(q, g, error=error, factors=factors), MODELS)
    assert {(c['slot'], c['model_id']) for c in rows if c['slot'] == slot} == {(slot, m) for m in MODELS}


@pytest.mark.parametrize('error,expected', [(.05, False), (.05000001, True), (.10, True), (.1000001, False)])
def test_near_boundary_uses_published_metric(error, expected):
    q, g = compact(relation='hasArea')
    assert any(c['slot'] == 'F1' for c in d.candidates([q], [g], numeric(q, g, error=error), MODELS)) == expected


@pytest.mark.parametrize('count,rejected,positive', [(2, True, 100), (1, False, 100), (1, True, 0), (1, True, -100)])
def test_f1_rejects_ties_unvisited_accepted_and_nonpositive(count, rejected, positive):
    q, g = compact(relation='hasArea')
    assert 'F1' not in {c['slot'] for c in d.candidates([q], [g], numeric(q, g, count=count, rejected=rejected, positive=positive), MODELS)}


def test_ambiguous_attribution_and_observations_not_coerced():
    q, g = compact(vector='AUUU', pattern='11111')
    assert not d.candidates([q], [g], [], MODELS)
    q, g = compact(vector='MUMU')
    g['policies']['string_aliases']['stages'][d.cross.STAGES[-1]]['status'] = 'ambiguous_only'
    assert {c['slot'] for c in d.candidates([q], [g], [], MODELS)} == {'E1', 'E2', 'E3'}


def catalogue():
    # One independent query per slot yields exactly all 27 slots. No predicate
    # producer is used to calculate the expected allocation.
    return [{'slot': s, 'query_id': ident(('q', s)), 'gold_id': None if s[0] == 'H' else ident(('g', s)),
             'model_id': MODELS[0] if s[0] == 'F' else None,
             'Relation': 'hasArea' if s[0] == 'F' else 'personHasCityOfDeath',
             'unit': 'query' if s[0] == 'H' else 'model_gold' if s[0] == 'F' else 'gold_group'} for s in
            ['G1','G2','G3','G4','F1','F2','F3','F4','F5','H1','H2','H3','D1','D2','D3','B1','B2','B3','C1','C2','C3','A1','A2','A3','E1','E2','E3']]


def test_all_27_slots_order_and_input_order_invariance():
    c = catalogue()
    chosen, counts = d.select(c, MODELS)
    assert [r['slot'] for r in chosen] == [r['slot'] for r in c]
    assert chosen == d.select(list(reversed(c)), MODELS)[0]
    assert all(r['selected'] == 1 for r in counts)


def test_hash_key_independent_reference_and_tiebreak():
    a = catalogue()[12]
    b = dict(a, query_id=ident('other'), gold_id=ident('other-gold'))
    def key(c):
        return hashlib.sha256((json.dumps({'policy_version':'rag-casebook-selection-v1','seed':0,
            'slot_id':'D1','query_id':c['query_id'],'gold_id':c['gold_id'],'model_id':None},
            sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode()).hexdigest()
    assert d.selection_key('D1', a) == key(a)
    assert d.select([a,b], MODELS)[0][0]['query_id'] == min((a,b), key=key)['query_id']


def test_relation_balance_precedes_hash_and_global_balance():
    a, b = catalogue()[12:14]
    b = dict(b, Relation='countryLandBordersCountry')
    same = dict(b, query_id=ident('third'), gold_id=ident('third-g'), Relation=a['Relation'])
    chosen, _ = d.select([a,b,same], MODELS)
    assert [r['Relation'] for r in chosen] == ['personHasCityOfDeath', 'countryLandBordersCountry']


def test_global_relation_balance_and_final_identity_tie(monkeypatch):
    first=catalogue()[0]
    a=catalogue()[12]
    b=dict(a,query_id='f'*64,gold_id='e'*64,Relation='countryLandBordersCountry')
    monkeypatch.setattr(d,'selection_key',lambda slot,c:'0'*64)
    chosen,_=d.select([b,a,first],MODELS)
    assert chosen[-1]['query_id']==b['query_id']  # Category counts tie; global count breaks it.
    b['Relation']=a['Relation']
    assert d.select([b,a],MODELS)[0][0]['query_id']==min(a['query_id'],b['query_id'])


def test_query_overlap_award_cap_and_shortfalls_no_refill():
    c = catalogue()[:6]
    for r in c:r['Relation'] = 'awardWonBy'
    c[1]['query_id'] = c[0]['query_id']
    chosen, counts = d.select(c, MODELS)
    assert len(chosen) == 4 and len({r['query_id'] for r in chosen}) == 4
    assert counts[1]['excluded_prior_query'] == 1
    assert counts[5]['excluded_award_cap'] == 1
    assert not counts[5]['selected'] and counts[-1]['unfilled_reason'] == 'no_eligible_candidates'


@pytest.mark.parametrize('change', [lambda c:c.update(unit='query'), lambda c:c.update(gold_id=True),
    lambda c:c.update(model_id='unknown'), lambda c:c.update(slot='Z1')])
def test_invalid_candidate_types(change):
    c = catalogue()[4];change(c)
    with pytest.raises(d.CasebookError):d.select([c], MODELS)


def test_duplicate_candidates_rejected():
    c = catalogue()[0]
    with pytest.raises(d.CasebookError):d.select([c,c], MODELS)


@pytest.mark.parametrize('bad',[True,1.0,'1'])
def test_recorded_witness_indices_are_strict_integers(bad):
    row={'gold':[{},{}],'predictions':[{},{}],'score':{'tp':1},
        'compatibility_edges':[{'gold_group_index':1,'prediction_index':1}],
        'witness':{'role':'non_authoritative_maximum_matching_witness',
                   'pairs':[{'gold_group_index':bad,'prediction_index':1}]}}
    with pytest.raises(d.CasebookError):d._recorded_attribution(row,None)


def archive_files(root, module, prefix, files, manifest):
    source_name = ('source_snapshot/' if prefix == 'analysis/' else '')+'src/llm_kbc/'+module
    source = (Path(d.__file__).parent/module).read_bytes()
    payload = {prefix+n:b for n,b in files.items()}
    payload[source_name] = source
    manifest['analysis_code'] = {'git_head':'1'*40,'files_sha256':{module:sha(source)}}
    manifest['outputs'] = {n:fp(b) for n,b in files.items()}
    payload[prefix+'manifest.json'] = enc(manifest)
    p=root/(module+'.tar.gz');p.write_bytes(packed(payload));return p,payload


@pytest.fixture(scope='module')
def frozen(tmp_path_factory):
    root=tmp_path_factory.mktemp('casebook-input')
    p=prepare_fixture.__wrapped__(root)
    p.responses[5]='24522\u27e9'
    p.payloads[:]=[synthetic_run(p.gold,p.responses,profile,sha((root/'gold/val.jsonl').read_bytes())) for profile in p.profiles]
    arguments=object_fixture.__wrapped__(p,root)
    pa=arguments['parent_analysis']
    pm=json.loads((pa/'manifest.json').read_bytes())
    prediction_archive=arguments['parent_archive']
    oa=arguments['output'];expected=arguments['expected']
    d.attribution.analyze(**arguments)
    om=json.loads((oa/'manifest.json').read_bytes())
    # Keep the actual output manifest/source bytes to preserve parent bindings.
    obfiles={'analysis/'+f.name:f.read_bytes() for f in oa.iterdir()}
    obfiles['source_snapshot/src/llm_kbc/rag_object_diagnostics.py']=Path(d.attribution.__file__).read_bytes()
    object_archive=root/'objects.tar.gz';object_archive.write_bytes(packed(obfiles))
    cq,co,ws=[],[],[]
    for i,label in enumerate(p.gold,1):
        evidence={s:[d.coverage._unit('raw_body' if si==0 else 'cleaned_body' if si==1 else 'passage_body','Unrelated source text',
            {'doc_id':f'doc-{i}','page_id':i,'revision_id':str(i),'passage_id':f'passage-{i}',
             'source_url':f'https://example.org/{i}','article_title':'Synthetic article'})] for si,s in enumerate(d.cross.STAGES)}
        # A true raw-only mention exercises witnesses and separate enrichment.
        if i==6:
            evidence[d.cross.STAGES[0]][0]=d.coverage._unit('raw_body','Winner',{'doc_id':f'doc-{i}',
                'page_id':i,'revision_id':str(i),'passage_id':f'passage-{i}'})
        groups,witnesses=d.coverage.match_query(label,expected.gold_sha256,evidence)
        qid=d.native._query_id(expected.gold_sha256,label)
        co.extend(groups);ws.extend(witnesses)
        cq.append({'input_index':i,'query_id':qid,'SubjectEntity':label['SubjectEntity'],'Relation':label['Relation'],
            'gold_cardinality':len(groups),'gold_ids':[g['gold_id'] for g in groups],
            'source_availability':{'status':'full_candidate_availability','candidate_page_ids':[i]},
            'stages':{s:{'availability':'verified_nonempty','units':[{k:v for k,v in u.items() if k!='text'} for u in us],
                'positions':{}} for s,us in evidence.items()},'heading_title_units':[]})
    cm={'schema_version':d.coverage.VERSION,'status':'complete','scope':'full_validation','policy':d.coverage.POLICY,
        'packing_identity_sha256':d.parent.PACKING_ID,'historical_source':{'commit':d.parent.SOURCE_COMMIT,'files':{}},
        'selected_query_ids':[q['query_id'] for q in cq],'verification':{'native_artifact_readers':True,
            'native_tokenizers_replayed':False,'preprocessing_reconstructed':True,'ranking_reconstruction':'integrity-only-no-alternative-retrieval'},
        'inputs':{'gold':pm['inputs']['gold'],'object_archive':fp(object_archive.read_bytes())},
        'object_binding':{'archive_sha256':sha(object_archive.read_bytes()),'objects_sha256':om['outputs']['objects.jsonl']['sha256'],
            'model_order':pm['model_order'],'historical_working_tree_dirty':om['historical_working_tree_dirty'],
            'verified_model_query_instances':len(p.gold)*4}}
    coverage_archive,_=archive_files(root,'rag_validation_coverage.py','coverage/',
        {'queries.jsonl':b''.join(enc(q) for q in cq),'objects.jsonl':b''.join(enc(o) for o in co),
         'witnesses.jsonl':b''.join(enc(w) for w in ws),'summary.json':enc({'fixture':True})},cm)
    joined=root/'joined'
    d.native.analyze(d.native.Inputs(prediction_archive,object_archive,coverage_archive),joined,
        pins=d.native.Pins(*(sha(f.read_bytes()) for f in (prediction_archive,object_archive,coverage_archive))))
    files={'diagnostics/'+f.name:f.read_bytes() for f in joined.iterdir()}
    files['src/llm_kbc/rag_retrieval_generation_diagnostics.py']=Path(d.native.__file__).read_bytes()
    joined_archive=root/'joined.tar.gz';joined_archive.write_bytes(packed(files))
    crossed=root/'crossed';d.cross.analyze(joined_archive,crossed,expected_sha256=sha(joined_archive.read_bytes()))
    files={'diagnostics/'+f.name:f.read_bytes() for f in crossed.iterdir()}
    files['src/llm_kbc/rag_cross_model_diagnostics.py']=Path(d.cross.__file__).read_bytes()
    cross_archive=root/'cross.tar.gz';cross_archive.write_bytes(packed(files))
    inputs=d.Inputs(object_archive,coverage_archive,cross_archive,arguments['bundle'])
    pins=d.Pins(*(sha(f.read_bytes()) for f in (object_archive,coverage_archive,cross_archive,arguments['bundle'])))
    return inputs,pins


def test_complete_synthetic_casebook_and_verification(frozen,tmp_path):
    inputs,pins=frozen;output=tmp_path/'out'
    m=d.analyze(inputs,output,pins=pins)
    cases=[json.loads(line) for line in (output/'cases.jsonl').read_bytes().splitlines()]
    assert cases and len(cases)<=27 and len({c['query']['query_id'] for c in cases})==len(cases)
    assert len(m['candidate_accounting'])==27
    for c in cases:
        assert len(c['models'])==4 and not c['evidence_completeness']['full_packed_messages']
        if c['slot'].startswith('H'):assert c['focal_gold'] is None and c['coverage'] is None
        for w in c['witnesses']:assert 'normalized' in w['excerpt_representation']
    assert d.verify(inputs,output,pins=pins)['manifest']==m


def test_no_matching_scoring_or_retrieval_at_runtime(frozen,tmp_path,monkeypatch):
    def forbidden(*a,**kw):raise AssertionError('Forbidden upstream execution')
    for module,names in ((d.attribution,('maximum_matching','string_attribution','numerical_diagnostics','numeric_trace')),
                         (d.coverage,('match_query','_build')), (official,('evaluate_per_sr_pair','true_positives'))):
        for name in names:monkeypatch.setattr(module,name,forbidden)
    d.analyze(frozen[0],tmp_path/'out',pins=frozen[1])


@pytest.mark.parametrize('name',(*d.FILES,'manifest.json'))
def test_rehashed_semantic_tampering(frozen,tmp_path,name):
    inputs,pins=frozen;out=tmp_path/'out';d.analyze(inputs,out,pins=pins)
    path=out/name;data=path.read_bytes()
    if name=='cases.jsonl':
        rows=[json.loads(line) for line in data.splitlines()];rows[0]['slot']='X1';data=b''.join(enc(r) for r in rows)
    elif name=='casebook.md':data+=b'Unjustified interpretation\n'
    else:
        m=json.loads(data);m['case_count']+=1;data=enc(m)
    path.write_bytes(data)
    if name!='manifest.json':
        m=json.loads((out/'manifest.json').read_bytes());m['outputs'][name]=fp(data);(out/'manifest.json').write_bytes(enc(m))
    with pytest.raises(d.CasebookError,match='Semantic reconstruction'):d.verify(inputs,out,pins=pins)


def test_overwrite_interruption_and_missing_completion(frozen,tmp_path,monkeypatch):
    inputs,pins=frozen;out=tmp_path/'exists';out.mkdir()
    with pytest.raises(d.CasebookError):d.analyze(inputs,out,pins=pins)
    publish=d.native.corpus._publish
    def fail(path,data):
        if path.name=='casebook.md':raise OSError('synthetic interruption')
        return publish(path,data)
    monkeypatch.setattr(d.native.corpus,'_publish',fail)
    with pytest.raises(d.CasebookError):d.analyze(inputs,tmp_path/'partial',pins=pins)
    assert not (tmp_path/'partial/manifest.json').exists()
    with pytest.raises(d.CasebookError):d.verify(inputs,tmp_path/'partial',pins=pins)


def test_concurrent_publication_does_not_clobber(frozen,tmp_path,monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    inputs,pins=frozen;contents,manifest=d._build(inputs,pins,d.Limits());barrier=threading.Barrier(2)
    def ready(*a):
        barrier.wait(timeout=30)
        return contents,manifest
    def run():
        try:return d.analyze(inputs,tmp_path/'race',pins=pins)
        except d.CasebookError:return None
    with monkeypatch.context() as patch:
        patch.setattr(d,'_build',ready)
        with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(lambda _:run(),range(2)))
    assert sum(r is not None for r in results)==1
    assert d.verify(inputs,tmp_path/'race',pins=pins)['manifest']==manifest


def cli(inputs,pins,out):
    args=[sys.executable,'-B','-m','llm_kbc.rag_casebook']
    for role,path,pin in zip(('objects','coverage','cross-model','bundle'),vars(inputs).values(),vars(pins).values(),strict=True):
        args+=['--'+role,str(path),'--'+role+'-sha256',pin]
    return args+['--output',str(out)]


def test_fresh_process_replay(frozen,tmp_path):
    inputs,pins=frozen
    for seed in ('7','809'):
        args=cli(inputs,pins,tmp_path/seed)
        env={**os.environ,'PYTHONHASHSEED':seed,'PYTHONDONTWRITEBYTECODE':'1'}
        for suffix in ([],['--verify']):
            p=subprocess.run(args+suffix,capture_output=True,text=True,env=env,timeout=180)
            assert p.returncode==0,p.stderr
    for name in (*d.FILES,'manifest.json'):assert (tmp_path/'7'/name).read_bytes()==(tmp_path/'809'/name).read_bytes()


def test_executed_helper_fingerprints_and_resources(frozen,tmp_path):
    seen=set();root=Path(d.__file__).parent
    def profile(frame,event,arg):
        filename=frame.f_code.co_filename
        if event=='call' and filename.startswith(str(root)):
            seen.add(Path(filename).relative_to(root).as_posix())
    tracemalloc.start();start=time.perf_counter()
    m=d.analyze(frozen[0],tmp_path/'out',pins=frozen[1])
    elapsed=time.perf_counter()-start;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    # Call tracing is a separate invocation, not part of the allocation timing.
    sys.setprofile(profile)
    try:d.analyze(frozen[0],tmp_path/'profile',pins=frozen[1])
    finally:sys.setprofile(None)
    assert seen<=m['analysis_code'].keys()
    for f in seen:assert m['analysis_code'][f]==sha((root/f).read_bytes())
    process_peak = None
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD),
                *[(n,ctypes.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage',
                  'QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]]
        metrics=Counters();metrics.cb=ctypes.sizeof(metrics)
        current=ctypes.windll.kernel32.GetCurrentProcess
        current.restype=wintypes.HANDLE
        query=ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes=(wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD)
        if query(current(),ctypes.byref(metrics),metrics.cb):process_peak=metrics.PeakWorkingSetSize
    else:
        import resource
        value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        process_peak=value if sys.platform=='darwin' else value*1024
    print('SYNTHETIC_RESOURCE',json.dumps({'seconds':elapsed,'peak_python_allocations':peak,
        'process_peak_bytes_including_fixture_and_imports':process_peak,
        'output_bytes':{p.name:p.stat().st_size for p in (tmp_path/'out').iterdir()},'executed_modules':sorted(seen)}))


@pytest.mark.parametrize('role',list(vars(d.Pins())))
def test_bad_trusted_pin_no_publication(frozen,tmp_path,role):
    with pytest.raises(d.CasebookError):d.analyze(frozen[0],tmp_path/'out',pins=replace(frozen[1],**{role:'0'*64}))
    assert not (tmp_path/'out').exists()


def test_selection_not_affected_by_presentation_fields():
    q,g=compact(pattern='11111');before=d.select(d.candidates([q],[g],[],MODELS),MODELS)
    q['raw_response']='uninteresting response';g['optional_context']='Unavailable';g['excerpt']='different prose'
    assert d.select(d.candidates([q],[g],[],MODELS),MODELS)==before


def test_help_and_controlled_cli_failure(frozen,tmp_path,capsys):
    with pytest.raises(SystemExit) as e:d.main(['--help'])
    assert e.value.code==0
    args=cli(frozen[0],replace(frozen[1],bundle='bad'),tmp_path/'out')[4:]
    with pytest.raises(SystemExit) as e:d.main(args)
    assert e.value.code==2


@pytest.mark.parametrize('excluded,raw_available,expected',[(False,'verified_nonempty',True),
    (True,'verified_nonempty',False),(False,'verified_empty',False)])
def test_a1_requires_absent_nonexcluded_nonempty(excluded,raw_available,expected):
    q,g=compact();g['policies']['string_aliases']['stages'][d.cross.STAGES[0]]['excluded_observation']=excluded
    g['availability'][d.cross.STAGES[0]]=raw_available
    assert ('A1' in {c['slot'] for c in d.candidates([q],[g],[],MODELS)})==expected


@pytest.mark.parametrize('cardinality,relation,expected',[(20,'awardWonBy',None),(21,'awardWonBy','H2'),
    (100,'awardWonBy','H2'),(101,'awardWonBy','H1'),(5,'personHasCityOfDeath',None),
    (6,'personHasCityOfDeath','H3'),(20,'personHasCityOfDeath','H3'),(21,'personHasCityOfDeath',None)])
def test_h_cardinality_boundaries(cardinality,relation,expected):
    q,g=compact(cardinality=cardinality,relation=relation)
    assert [c['slot'] for c in d.candidates([q],[g],[],MODELS) if c['slot'].startswith('H')]==([expected] if expected else [])
    q['models'][0]['score']['tp']=cardinality
    assert not any(c['slot'].startswith('H') for c in d.candidates([q],[g],[],MODELS))


def test_f_model_candidates_are_not_collapsed_before_allocation():
    q,g=compact(relation='hasArea')
    rows=d.candidates([q],[g],numeric(q,g),MODELS)
    rows=[r for r in rows if r['slot']=='F1']
    assert len(rows)==4
    chosen,counts=d.select(rows,MODELS)
    assert len(chosen)==1 and counts[4]['eligible_candidates']==4 and counts[4]['distinct_eligible_queries']==1


@pytest.fixture(scope='module')
def decoded(frozen,tmp_path_factory):
    root=tmp_path_factory.mktemp('decoded-casebook')
    archives,xm,gm,models,gold,runs=d._load_archives(frozen[0],frozen[1],root,d.Limits())
    aligned=d._align(archives,models,gold,runs,d.Limits())
    return archives,models,gold,runs,aligned


@pytest.mark.parametrize('kind',['source','alias','stage','position','excerpt','missing','duplicate','ambiguity','ineligible','alias_text'])
def test_witness_and_provenance_contradictions(decoded,tmp_path,kind):
    archives,models,gold,runs,aligned=decoded
    queries,groups,objects,numbers,co,cq,units,raw=aligned
    a={**archives[1],'files':dict(archives[1]['files'])};co=copy.deepcopy(co)
    rows=list(d.native._rows(a['files']['coverage/witnesses.jsonl'],d.Limits()))
    assert rows
    w=rows[0];old=w['witness_id']
    if kind=='source':w['revision_id']='not-the-frozen-revision'
    elif kind=='alias':w['alias_index']=999
    elif kind=='stage':w['stages'].append(d.cross.STAGES[-1])
    elif kind=='position':w['stage_positions']={d.cross.STAGES[-1]:{'packed_position':999}}
    elif kind=='excerpt':w['excerpt']='invented excerpt'
    elif kind=='missing':rows=[]
    elif kind=='duplicate':rows.append(copy.deepcopy(w))
    elif kind=='ambiguity':co[w['query_id'],w['gold_id']]['alias_inventory'][0]['ambiguity_reasons']=['invented']
    elif kind=='ineligible':
        co[w['query_id'],w['gold_id']]['policies']['numeric_exact_primary']['stages'][w['stages'][0]]['witness_ids']=[old]
    elif kind=='alias_text':
        w['matched_text']='Losers';w['excerpt']='Losers'
        w['normalized_text_sha256']=sha(b'Losers')
    if kind in ('source','alias','excerpt','alias_text'):
        w['witness_id']='witness-'+d._digest({k:v for k,v in w.items() if k not in ('witness_id','stages','stage_positions')})
        for obj in co.values():
            for p in obj['policies'].values():
                for s in p['stages'].values():s['witness_ids']=[w['witness_id'] if wid==old else wid for wid in s['witness_ids']]
    p=tmp_path/'witnesses.jsonl';p.write_bytes(b''.join(enc(r) for r in rows));a['files']['coverage/witnesses.jsonl']=p
    with pytest.raises(d.CasebookError):d._observations(a,co,cq,units,[],d.Limits())


@pytest.mark.parametrize('kind',['raw_hash','missing','duplicate','aliases','index','identity'])
def test_record_identity_and_coverage_corruption(decoded,tmp_path,kind):
    archives,models,gold,runs,aligned=decoded
    changed=[{**a,'files':dict(a['files'])} for a in archives]
    role=0 if kind in ('raw_hash','missing','duplicate') else 1
    name='analysis/objects.jsonl' if role==0 else 'coverage/objects.jsonl'
    rows=list(d.native._rows(changed[role]['files'][name],d.Limits()))
    if kind=='raw_hash':rows[0]['raw_response_sha256']='0'*64
    elif kind=='missing':rows.pop()
    elif kind=='duplicate':rows.append(copy.deepcopy(rows[0]))
    elif kind=='aliases':rows[0]['aliases']=list(reversed(rows[0]['aliases']))
    elif kind=='index':rows[0]['evidence_object_index']=True
    elif kind=='identity':rows[0]['SubjectEntity']='Different subject'
    p=tmp_path/'mutated.jsonl';p.write_bytes(b''.join(enc(r) for r in rows));changed[role]['files'][name]=p
    with pytest.raises(d.CasebookError):d._align(changed,models,gold,runs,d.Limits())


@pytest.mark.parametrize('field,value',[('status','partial'),('policy',{}),('limits',{'member':True}),
    ('native_tokenizers_replayed',1),('environment',[]),('analysis_code',None),('extra',True)])
def test_completion_schema_rejection(decoded,tmp_path,field,value):
    a={**decoded[0][2],'files':dict(decoded[0][2]['files'])}
    m=json.loads(a['files']['diagnostics/manifest.json'].read_bytes());m[field]=value
    p=tmp_path/'manifest.json';p.write_bytes(enc(m));a['files']['diagnostics/manifest.json']=p
    with pytest.raises((d.CasebookError,TypeError)):d._cross_manifest(a,tmp_path,d.Limits())


@pytest.mark.parametrize('path',['../escape','/absolute','./a/../escape','A/../escape'])
def test_hostile_analytical_archive_paths(tmp_path,path):
    archive=tmp_path/'hostile.tar.gz';archive.write_bytes(packed({path:b'bad'}));destination=tmp_path/'spool';destination.mkdir()
    with pytest.raises(d.CasebookError):d.native._unpack(archive,sha(archive.read_bytes()),destination,{'manifest.json'},d.Limits())


def test_focal_witnesses_and_all_overlaps_are_retained(frozen,tmp_path):
    d.analyze(frozen[0],tmp_path/'out',pins=frozen[1])
    rows=[json.loads(line) for line in (tmp_path/'out/cases.jsonl').read_bytes().splitlines()]
    b=next(c for c in rows if c['category']=='B')
    assert b['witnesses'] and {v['slot'] for v in b['eligible_memberships']}=={'B1','B2','B3'}
    assert len(b['witnesses'])==b['witness_inventory_count']
    assert all('raw_record_reference' in m and 'prediction_record_reference' in m for m in b['models'])
    # A true malformed raw response is preserved even in a query-level case.
    assert any('24522\u27e9'==m['raw_response'] for c in rows for m in c['models']) or any(
        'parse_failure_abstention'==m['parsing_status'] for c in rows for m in c['models'])


def test_normalized_excerpt_cap_and_untrusted_markdown():
    c={'slot':'D1','case_id':'a'*64,'query':{'SubjectEntity':'<script>bad</script>','Relation':'hasArea','gold_cardinality':1},
       'models':[{'model_id':'m','score':{'tp':0},'false_positives':0,'false_negatives':1,'parsing_status':'parsed_empty',
                  'raw_response':'<img src=x onerror=bad>'}],
       'witnesses':[{'witness_id':str(i),'stages':['shared_packed'],'excerpt':'<unsafe>'} for i in range(7)],
       'witness_inventory_count':7}
    text=d.render([c]).decode()
    assert '<script>' not in text and '<img ' not in text and '&lt;script&gt;' in text
    assert 'omitted: 3' in text and text.count('Normalized witness ')==4


def reseal_inputs(frozen, root, mutate):
    """Rebuild all dependent archive bindings after a synthetic mutation."""
    inputs, pins = frozen
    payloads = []
    for path in list(vars(inputs).values())[:3]:
        with tarfile.open(path, 'r:gz') as archive:
            payloads.append({m.name: archive.extractfile(m).read() for m in archive
                             if m.isfile() and m.name != 'SHA256SUMS'})
    ob, cv, cr = payloads
    mutate(ob, cv, cr)
    def finish(payload, prefix, names):
        manifest = json.loads(payload[prefix+'manifest.json'])
        manifest['outputs'] = {name: fp(payload[prefix+name]) for name in names}
        payload[prefix+'manifest.json'] = enc(manifest)
    def inventory(payload):
        return {**{name: fp(data) for name, data in payload.items()},
                'SHA256SUMS': fp(''.join(sha(b)+'  ./'+n+'\n' for n,b in sorted(payload.items())).encode())}
    finish(ob, 'analysis/', d.attribution.FILES)
    obdata = packed(ob)
    cm = json.loads(cv['coverage/manifest.json'])
    cm['inputs']['object_archive'] = fp(obdata)
    cm['object_binding'].update(archive_sha256=sha(obdata), objects_sha256=sha(ob['analysis/objects.jsonl']))
    cv['coverage/manifest.json'] = enc(cm)
    finish(cv, 'coverage/', d.coverage.FILES)
    cvdata = packed(cv)
    xm = json.loads(cr['diagnostics/manifest.json'])
    gm = xm['upstream_completion']
    for i, payload, data, prefix in ((1,ob,obdata,'analysis/'), (2,cv,cvdata,'coverage/')):
        gm['upstream'][i] = {'archive': fp(data), 'payloads': inventory(payload),
                             'completion': json.loads(payload[prefix+'manifest.json'])}
    gm['inputs'].update(object_archive=fp(obdata), coverage_archive=fp(cvdata))
    gm['trusted_archive_sha256'].update(objects=sha(obdata), coverage=sha(cvdata))
    xm['upstream_payloads']['diagnostics/manifest.json'] = fp(enc(gm))
    cr['diagnostics/manifest.json'] = enc(xm)
    finish(cr, 'diagnostics/', d.cross.FILES)
    root.mkdir()
    paths = []
    for name, data in (('objects',obdata), ('coverage',cvdata), ('cross',packed(cr))):
        path = root/(name+'.tar.gz'); path.write_bytes(data); paths.append(path)
    return d.Inputs(*paths, inputs.inference_bundle), d.Pins(*(sha(p.read_bytes()) for p in paths), pins.bundle)


@pytest.mark.parametrize('kind,diagnostic', [
    ('rejected_credit','tolerance contradiction'), ('unparseable_credit','prediction skip'),
    ('skipped_credit','gold skip'), ('wrong_quotient','quotient/operand'),
    ('operand_text','operand/text'), ('false_edge','compatibility edges'),
    ('missing_edge','Recorded matching witness'), ('normalized_key','Prediction identities/occurrences'),
    ('foreign_prediction','Prediction identities/occurrences')])
def test_resealed_semantic_contradictions_both_entrypoints(frozen, tmp_path, kind, diagnostic):
    def mutate(ob, cv, cr):
        numeric = kind in ('rejected_credit','unparseable_credit','skipped_credit','wrong_quotient','operand_text')
        name = 'analysis/numerical.jsonl' if numeric else 'analysis/objects.jsonl'
        rows = [json.loads(line) for line in ob[name].splitlines()]
        if numeric:
            row = next(r for r in rows if any(t['credited_gold_group_index'] is not None for t in r['trace']))
            trace = next(t for t in row['trace'] if t['credited_gold_group_index'] is not None)
            if kind == 'rejected_credit': trace['examined_gold'][-1]['official_comparison']['within_tolerance'] = False
            elif kind == 'unparseable_credit': trace.update(skip_reason='unparseable_prediction', examined_gold=[])
            elif kind == 'skipped_credit': trace['examined_gold'][-1]['skip_reason'] = 'zero_gold'
            elif kind == 'wrong_quotient': trace['examined_gold'][-1]['official_comparison']['value'] = 1.0
            else: row['prediction_values'][0].update(value=200.0, float_hex=float(200).hex())
        else:
            row = next(r for r in rows if r['SubjectEntity'] == 'partial')
            if kind == 'false_edge': row['compatibility_edges'].append({'gold_group_index':1,'prediction_index':0})
            elif kind == 'missing_edge': row['compatibility_edges'] = []; row['witness']['pairs'] = []
            elif kind == 'normalized_key': row['predictions'][0]['normalized_key'] = 'spain'
            else: row['predictions'][0]['prediction_index'] = 99
            # Keep the cross-model binding current so rejection is semantic.
            qs = [json.loads(line) for line in cr['diagnostics/queries.jsonl'].splitlines()]
            for q in qs:
                if q['query_id'] == row['query_id']:
                    for model in q['models']:
                        if model['model_id'] == row['model_id']: model['object_record_sha256'] = sha(enc(row))
            cr['diagnostics/queries.jsonl'] = b''.join(enc(q) for q in qs)
        ob[name] = b''.join(enc(r) for r in rows)
    inputs, pins = reseal_inputs(frozen, tmp_path/'inputs', mutate)
    # Verify a valid completed output against the contradictory original inputs:
    # the expected failure must precede output-byte comparison.
    out = tmp_path/'out'; d.analyze(frozen[0], out, pins=frozen[1])
    for function, destination in ((d.analyze,tmp_path/'rejected'), (d.verify,out)):
        with pytest.raises(d.CasebookError, match=diagnostic): function(inputs, destination, pins=pins)
    assert not (tmp_path/'rejected/manifest.json').exists()


def numeric_record(groups, values):
    trace = d.attribution.numerical_diagnostics(groups, values, 'hasArea', official)
    row = {'gold':[{'aliases':a,'status':s} for a,s in zip(groups,trace['gold_statuses'])],
           'predictions':[{'value':v,'status':s} for v,s in zip(values,trace['prediction_statuses'])],
           'score':{'tp':trace['tp']},'compatibility_edges':None,'witness':None}
    return row, trace


@pytest.mark.parametrize('groups,values,credit,skips', [
    ([['100']],['105'],0,[None]), ([['100']],['105.0001'],None,[None]),
    ([['-100']],['999'],0,[None]), ([['0'],['-0'],['bad'],['100']],['100'],3,
        ['zero_gold','zero_gold','unparseable_first_alias',None]),
    ([['100']],['bad'],None,[]), ([['nan']],['100'],None,[None]),
    ([['-100']],['inf'],0,[None]),
    ([['inf']],['inf'],None,[None]), ([['-inf']],['100'],None,[None])])
def test_valid_recorded_numeric_quirks(groups, values, credit, skips):
    row, number = numeric_record(groups, values)
    assert number['trace'][0]['credited_gold_group_index'] == credit
    assert [v['skip_reason'] for v in number['trace'][0]['examined_gold']] == skips
    d._recorded_attribution(row, number)


def test_already_credited_gold_scan_is_preserved():
    row, number = numeric_record([['100'],['200']], ['100','200'])
    assert number['trace'][1]['examined_gold'][0]['skip_reason'] == 'already_credited'
    d._recorded_attribution(row, number)


@pytest.mark.parametrize('gold,token,policy,distance', [
    ('104.4','104.40','numeric_exact','0'), ('-100','-105','numeric_tolerance','5'),
    ('100','105','numeric_tolerance','5'), ('0','-0','numeric_tolerance','0'),
    ('0.1','0.105','numeric_tolerance','1/200'), ('1,000','1000.00','numeric_exact','0')])
def test_numeric_witness_boundaries(gold, token, policy, distance):
    value = str(d.coverage._numeric(token))
    d._numeric_witness({'matched_text':token,'numeric_value':value,'matching_policy':policy,
                        'absolute_distance_fraction':distance}, {'alias':gold})


@pytest.mark.parametrize('gold,token,policy,distance', [
    ('104.4','104.4','numeric_exact','1'), ('100','105','numeric_tolerance','4'),
    ('100','105.0000000000000000001','numeric_tolerance','50000000000000000001/10000000000000000000'),
    ('0','0.001','numeric_tolerance','1/1000'), ('-100','100','numeric_tolerance','200'),
    ('105','104.4','numeric_exact','3/5'), ('100','105','numeric_tolerance','10/2'),
    ('100','100','numeric_exact','0/1'), ('100','100','numeric_exact','0.0'),
    ('100','105','numeric_tolerance','bad')])
def test_numeric_witness_rejects_bad_relationship(gold, token, policy, distance):
    with pytest.raises(d.CasebookError):
        d._numeric_witness({'matched_text':token,'numeric_value':str(d.coverage._numeric(token)),
            'matching_policy':policy,'absolute_distance_fraction':distance}, {'alias':gold})


@pytest.mark.parametrize('groups,values,edges,tp', [
    ([["Kaua'i"]],['Kauaʻi'],[(0,0)],1),
    ([['France','FRANCE!'],['France']],['france'],[(0,0),(1,0)],1),
    ([['Paris','City of Paris']],['Paris','City of Paris'],[(0,0),(0,1)],1)])
def test_string_edge_equivalence_and_ambiguity(groups, values, edges, tp):
    result = d.attribution.string_attribution(groups,values,official)  # Fixture construction only.
    assert result['tp'] == tp
    assert [(e['gold_group_index'],e['prediction_index']) for e in result['compatibility_edges']] == edges
    row={'gold':[{'aliases':g,'status':s} for g,s in zip(groups,result['gold_statuses'])],
         'predictions':[{'prediction_index':i,'value':v,'normalized_key':official.normalize_string(v),
                         'status':s} for i,(v,s) in enumerate(zip(values,result['prediction_statuses']))],
         'score':{'tp':tp},'compatibility_edges':result['compatibility_edges'],'witness':result['witness']}
    d._recorded_attribution(row,None)


def test_missing_nonwitness_edge_is_rejected():
    row={'gold':[{'aliases':['France']},{'aliases':['France']}],
         'predictions':[{'prediction_index':0,'value':'France','normalized_key':'france'}],
         'score':{'tp':1},'compatibility_edges':[{'gold_group_index':0,'prediction_index':0}],
         'witness':{'role':'non_authoritative_maximum_matching_witness',
                    'pairs':[{'gold_group_index':0,'prediction_index':0}]}}
    with pytest.raises(d.CasebookError,match='Complete normalized'): d._recorded_attribution(row,None)


def test_normalized_duplicate_prediction_occurrences_remain_valid():
    nodes=d.attribution._prediction_nodes(['France','FRANCE!'],official,'a'*64,'model','b'*64,'c'*64)
    assert len(nodes)==1 and len(nodes[0]['occurrences'])==2
    nodes[0]['status']='definitely_matched'
    row={'gold':[{'aliases':['France'],'status':'definitely_matched'}], 'predictions':nodes,
         'score':{'tp':1},'compatibility_edges':[{'gold_group_index':0,'prediction_index':0}],
         'witness':{'role':'non_authoritative_maximum_matching_witness',
                    'pairs':[{'gold_group_index':0,'prediction_index':0}]}}
    d._recorded_attribution(row,None)


@pytest.mark.parametrize('kind',['raw_body','raw_heading','title_metadata','passage_body'])
def test_numerical_witness_channels(kind, tmp_path):
    label={'SubjectEntity':'Synthetic stadium','Relation':'hasCapacity','ObjectEntities':[['100']]}
    unit=d.coverage._unit(kind,'105',{'doc_id':'doc','page_id':1,'revision_id':'1','passage_id':'p'})
    heading=kind in ('raw_heading','title_metadata')
    stage=d.cross.STAGES[2] if kind=='passage_body' else d.cross.STAGES[0]
    evidence={s:[] for s in d.cross.STAGES}
    if not heading:evidence[stage]=[unit]
    groups,witnesses=d.coverage.match_query(label,'a'*64,evidence,[unit] if heading else [])
    assert witnesses and all(w['matching_policy']=='numeric_tolerance' for w in witnesses)
    qid=groups[0]['query_id']
    cq={qid:{'gold_ids':[g['gold_id'] for g in groups], 'Relation':'hasCapacity',
             'memberships':{s:{unit['unit_id']} if (s=='heading_title_observations' and heading or s==stage and not heading)
                            else set() for s in [*d.cross.STAGES,'heading_title_observations']},
             'positions':{s:{} for s in d.cross.STAGES}}}
    path=tmp_path/'witnesses.jsonl';path.write_bytes(b''.join(enc(w) for w in witnesses))
    archive={'role':'coverage','archive':fp(b'synthetic archive'),'files':{'coverage/witnesses.jsonl':path},
             'fingerprints':{'coverage/witnesses.jsonl':fp(path.read_bytes())}}
    metadata={k:v for k,v in unit.items() if k!='text'}
    metadata.update(placeholder_origins=None,preprocessing_event_kinds=None)
    d._observations(archive,{(qid,g['gold_id']):g for g in groups},cq,
                    {unit['unit_id']:metadata},[],d.Limits())
