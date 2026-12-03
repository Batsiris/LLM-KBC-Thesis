"""Synthetic CPU-only diagnostics; never analyze the real validation bundle.

Legacy fixtures exercise the frozen archive contract. Matching expectations use
an independent exhaustive oracle; numerical credit calls upstream directly.
"""

import copy
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import threading
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from llm_kbc import rag_error_analysis as parent
from llm_kbc import rag_object_diagnostics as diag
from llm_kbc._vendor.lm_kbc_2026 import evaluate as official
from test_rag_error_analysis import prepared as legacy_prepared, tar_bytes


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def oracle(adjacency, p_count):
    """Enumerate all matchings only for tiny test graphs, independent of production."""
    matchings = []

    def visit(g, used, pairs):
        if g == len(adjacency):
            matchings.append(tuple(pairs))
            return
        visit(g + 1, used, pairs)
        for p in adjacency[g]:
            if p not in used:
                visit(g + 1, used | {p}, [*pairs, (g, p)])

    visit(0, set(), [])
    k = max(map(len, matchings))
    maximal = [m for m in matchings if len(m) == k]

    def statuses(side, count):
        result = []
        for node in range(count):
            flags = [any(pair[side] == node for pair in m) for m in maximal]
            result.append("definitely_matched" if all(flags) else "ambiguous" if any(flags) else "definitely_unmatched")
        return result

    return k, statuses(0, len(adjacency)), statuses(1, p_count)


def test_exhaustive_graph_oracle_through_three_by_three():
    checked = 0
    for g_count, p_count in itertools.product(range(4), repeat=2):
        for mask in range(1 << (g_count * p_count)):
            adj = [[p for p in range(p_count) if mask & (1 << (g * p_count + p))] for g in range(g_count)]
            groups = [[f"p{p}" for p in row] or [f"isolated-g{g}"] for g, row in enumerate(adj)]
            values = [f"p{p}" for p in range(p_count)]
            result = diag.string_attribution(groups, values, official)
            k, gs, ps = oracle(adj, p_count)
            assert (result["tp"], result["gold_statuses"], result["prediction_statuses"]) == (k, gs, ps)
            assert k == official.string_true_positives(values, groups)
            pairs = result["witness"]["pairs"]
            assert len({p["gold_group_index"] for p in pairs}) == len({p["prediction_index"] for p in pairs}) == k
            assert all(p["prediction_index"] in adj[p["gold_group_index"]] for p in pairs)
            checked += 1
    assert checked == 689


@pytest.mark.parametrize("groups,values,gs,ps", [
    ([["x"], ["x"]], ["x"], ["ambiguous"] * 2, ["definitely_matched"]),
    ([["x", "y"]], ["x", "y"], ["definitely_matched"], ["ambiguous"] * 2),
    ([["x", "y"], ["x", "y"]], ["x", "y"], ["definitely_matched"] * 2, ["definitely_matched"] * 2),
    ([["x", "y"], ["y"]], ["x", "y"], ["definitely_matched"] * 2, ["definitely_matched"] * 2),
    ([["x"], ["z"]], ["x", "wrong"], ["definitely_matched", "definitely_unmatched"], ["definitely_matched", "definitely_unmatched"]),
    ([["Québec", "QC"], ["O’Brien"], ["---"]], ["quebec", "OBrien", ""], ["definitely_matched"] * 3, ["definitely_matched"] * 3),
])
def test_string_status_examples(groups, values, gs, ps):
    r = diag.string_attribution(groups, values, official)
    assert r["gold_statuses"] == gs and r["prediction_statuses"] == ps


def test_high_cardinality_and_long_augmenting_path():
    n = 1600
    adj = [[0, 1], [0], *[[i - 1, i] for i in range(2, n)]]
    gm, pm = diag.maximum_matching(adj, n)
    assert len(set(gm)) == n and -1 not in gm and -1 not in pm
    assert all(p in adj[g] and pm[p] == g for g, p in enumerate(gm))
    assert diag.maximum_matching([list(reversed(x)) + x for x in adj], n) == (gm, pm)


def test_hash_seed_and_insertion_order_determinism():
    script = """
import json
from llm_kbc.rag_object_diagnostics import maximum_matching
print(json.dumps(maximum_matching([list(set(['2','0','1'])) for _ in range(3)], 3)))
""".replace("list(set(['2','0','1']))", "[int(x) for x in set(['2','0','1'])]")
    results = []
    for seed in ("1", "7", "99"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONDONTWRITEBYTECODE": "1"}
        results.append(subprocess.check_output([sys.executable, "-B", "-c", script], env=env))
    assert len(set(results)) == 1


def retained(values):
    result, seen = [], set()
    for value in values:
        key = official.normalize_string(value)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


@pytest.mark.parametrize("groups,values", [
    ([], []), ([], ["1"]), ([["100"]], []), ([["100"], ["108"]], ["104", "100"]),
    ([["100"], ["108"]], ["100", "104"]), ([["100", "999"]], ["999"]),
    ([["0"]], ["0"]), ([["-0"]], ["0"]), ([["-100"]], ["999"]),
    ([["-100"]], ["Infinity"]), ([["100"]], ["NaN", "Infinity", "-Infinity"]),
    ([["NaN"], ["Infinity"], ["-Infinity"]], ["100"]),
    ([["not numeric"], ["100"]], ["100 km2", "100"]),
    ([["1000"]], ["1,000"]), ([["100"]], ["-100", "100"]),
    ([["100"]], ["95"]), ([["100"]], ["105"]), ([["100"]], ["105.00000000000001"]),
    ([["100"]], ["94.99999999999999"]), ([["1e308"]], ["-1e308"]),
])
def test_direct_official_numerical_parity(groups, values):
    values = retained(values)
    r = diag.numerical_diagnostics(groups, values, "hasArea", official)
    pred = {"SubjectEntity": "synthetic", "Relation": "hasArea", "ObjectEntities": values}
    gold = {**pred, "ObjectEntities": groups}
    score = official.evaluate_per_sr_pair([pred], [gold], official.RELATION_TYPE, .05)[0]
    assert r["tp"] == score["tp"]
    assert r["gold_statuses"].count("official_greedy_unmatched") == score["total_gt"] - score["tp"]
    assert r["prediction_statuses"].count("official_greedy_unmatched") == score["total_pred"] - score["tp"]
    encoded(r)  # No nonstandard NaN/Infinity JSON values.


def test_trace_stopping_points_and_skip_reasons():
    groups = [["unparseable"], ["0"], ["100"], ["200"]]
    r = diag.numerical_diagnostics(groups, ["bad", "100", "200"], "hasCapacity", official)
    assert r["trace"][0]["examined_gold"] == []
    assert r["trace"][0]["skip_reason"] == "unparseable_prediction"
    assert [x["gold_group_index"] for x in r["trace"][1]["examined_gold"]] == [0, 1, 2]
    assert [x["skip_reason"] for x in r["trace"][1]["examined_gold"]] == ["unparseable_first_alias", "zero_gold", None]
    assert r["trace"][2]["examined_gold"][2]["skip_reason"] == "already_credited"
    assert r["trace"][2]["credited_gold_group_index"] == 3


@pytest.mark.parametrize("text,kind", [("-0", "negative_zero"), ("0", "positive_zero"), ("NaN", "nan"),
    ("inf", "positive_infinity"), ("-inf", "negative_infinity"), ("1e9999", "positive_infinity"),
    ("x", "unparseable"), ("1_000", "finite")])
def test_numerical_classification(text, kind):
    _, d = diag._parsed(text, official)
    assert d["classification"] == kind
    encoded(d)


def test_distance_domains_and_surprising_official_credit():
    d = diag._distance_values(0., 10.)
    assert d["signed_deviation"] == d["absolute_error"] == 10
    assert d["absolute_relative_error"] == "zero_gold" and d["gold_to_prediction_ratio"] == 0
    assert diag._distance_values(10., 0.)["gold_to_prediction_ratio"] == "zero_prediction"
    assert diag._distance_values(-100., 100.)["absolute_relative_error"] == 2
    r = diag.numerical_diagnostics([["-100"]], ["Infinity"], "hasArea", official)
    assert r["tp"] == 1
    assert r["trace"][0]["examined_gold"][0]["official_comparison"]["nonfinite"] == "negative_infinity"
    assert r["populations"]["official_pairs"][0]["metrics"]["absolute_error"]["reason"] == "nonfinite_input"


def test_overflow_safe_nearest_and_metric_underflow():
    r = diag.numerical_diagnostics([["1e308"]], ["-1e308", "-1.1e308"], "hasArea", official)
    anchor = r["populations"]["unmatched_gold_proximity"][0]
    assert anchor["candidate_count"] == 1
    assert anchor["candidates"][0]["prediction_index"] == 0
    assert anchor["metrics"]["absolute_error"] == {"value": None, "reason": "arithmetic_overflow"}
    assert diag._metric(Fraction(1, 10**1000))["reason"] == "arithmetic_underflow"
    d = diag._distance_values(1e-300, 1e300)
    assert diag._metric(d["prediction_to_gold_ratio"])["reason"] == "arithmetic_overflow"
    assert d["log_magnitude_difference"] == 600


def test_directional_nearest_ties_are_not_assignments():
    r = diag.numerical_diagnostics([["100"]], ["90", "110"], "hasArea", official)
    assert r["tp"] == 0
    a = r["populations"]["unmatched_gold_proximity"][0]
    assert [c["prediction_index"] for c in a["candidates"]] == [0, 1]
    assert a["metrics"]["absolute_error"]["value"] == 10
    assert a["metrics"]["absolute_relative_error"]["value"] == .1
    assert a["metrics"]["signed_deviation"]["reason"] == "tie_disagreement"
    r = diag.numerical_diagnostics([["90"], ["110"]], ["100"], "hasArea", official)
    a = r["populations"]["unmatched_prediction_proximity"][0]
    assert a["candidate_count"] == 2
    assert a["metrics"]["absolute_relative_error"]["reason"] == "tie_disagreement"


def test_nearest_may_already_be_credited_and_absence_states():
    r = diag.numerical_diagnostics([["100"], ["101"]], ["100"], "hasArea", official)
    assert r["populations"]["unmatched_gold_proximity"][0]["candidates"][0]["prediction_officially_matched"] is True
    for values, reason in [([], "no_counterparts"), (["bad", "Infinity"], "no_finite_counterparts")]:
        r = diag.numerical_diagnostics([["100"]], values, "hasCapacity", official)
        assert r["populations"]["unmatched_gold_proximity"][0]["metrics"]["absolute_error"]["reason"] == reason


@pytest.mark.parametrize("p,flag", [(990., True), (1010., True), (989., False), (1011., False)])
def test_exact_scale_window_boundaries(p, flag):
    r = diag._scale(100., p, "hasCapacity")
    assert ("power10_1" in r["factors"]) is flag


def test_scale_reference_relation_limits_and_exclusions():
    value = float(Fraction("2.589988110336"))
    assert "square_mile_to_square_kilometre" in diag._scale(1., value, "hasArea")["factors"]
    assert "square_mile_to_square_kilometre" not in diag._scale(1., value, "hasCapacity")["factors"]
    assert "square_kilometre_to_square_mile" in diag._scale(value, 1., "hasArea")["factors"]
    for g, p, reason in [(0., 10., "nonpositive_input"), (-1., 10., "nonpositive_input"),
                         (math.inf, 1., "nonfinite_input"), (None, 1., "unparseable_input")]:
        assert diag._scale(g, p, "hasArea") == {"eligible": False, "reason": reason, "factors": []}


def test_scale_tied_candidate_any_all_and_summary_denominators():
    # Equal distance to zero is outside scale eligibility; never force a choice.
    r = diag.numerical_diagnostics([["0"]], ["100", "-1e2"], "hasArea", official)
    a = r["populations"]["unmatched_gold_proximity"][0]
    assert a["candidate_count"] == 2 and not a["scale"]["any_eligible"]
    result = diag._population_summary([a], 'hasArea')
    assert result["population_size"] == 1
    assert result["metrics"]["absolute_relative_error"]["excluded_by_reason"] == {"tie_undefined": 1}
    assert result["scale"]["any"]["eligible"] == result["scale"]["all"]["eligible"] == 0


def test_type7_quantiles_safe_interpolation_and_empty():
    assert diag._quantile([0., 10., 20., 30.], Fraction(1, 4)) == 7.5
    assert diag._quantile([0., 10., 20., 30.], Fraction(19, 20)) == 28.5
    assert diag._quantile([1e308, 1e308], Fraction(1, 2)) == 1e308
    assert diag._quantile([-1e308, 1e308], Fraction(1, 2)) == 0
    s = diag._population_summary([], 'hasArea')
    assert all(m["median"] is None and m["eligible"] == m["total"] == 0 for m in s["metrics"].values())
    assert diag._quantile_metric([0., 5e-324], Fraction(1, 4)) == {'value': None, 'reason': 'arithmetic_underflow'}
    assert s['metrics']['absolute_error']['statistic_reasons']['median'] == 'empty_eligible_population'


def test_logarithmic_cancellation_does_not_establish_equal_magnitudes():
    # Approved binary64 log subtraction can lose a very small magnitude change.
    gold = 1e308
    prediction = math.nextafter(gold, 0)
    metrics = diag._distance_values(gold, prediction)
    assert prediction != gold
    assert metrics['log_magnitude_difference'] == 0.0
    assert diag._metric(metrics['log_magnitude_difference']) == {'value': 0.0, 'reason': None}
    assert metrics['signed_deviation'] == Fraction(prediction) - Fraction(gold) < 0
    assert metrics['absolute_error'] > 0
    assert metrics['prediction_to_gold_ratio'] != 1
    assert diag.POLICY['distance'] == 'exact-rational-arithmetic-on-parsed-binary64; log10-binary64-v1'


def test_limitations_scope_parent_witness_statement_without_changing_parent():
    original = tuple(parent.LIMITATIONS)
    statement = 'Counts do not uniquely attribute individual objects; no assignment witnesses are produced.'
    assert statement in original
    assert statement not in diag.LIMITATIONS
    assert 'RAG-06.2: ' + statement in diag.LIMITATIONS
    assert all(item in diag.LIMITATIONS for item in original if item != statement)
    assert any('RAG-06.3' in item and 'deterministic, non-authoritative maximum-matching witnesses' in item
               and 'separate from invariant matched-status attribution' in item for item in diag.LIMITATIONS)
    assert tuple(parent.LIMITATIONS) == original


def test_tied_scale_flags_preserve_per_candidate_and_any_all():
    # A proximity tie has one factor-like candidate and one that is not.
    candidates = []
    for prediction in (10., 190.):
        v = diag._distance_values(100., prediction)
        candidates.append({'_values': v, 'metrics': {k: diag._metric(x) for k, x in v.items()},
                           'scale': diag._scale(100., prediction, 'hasArea')})
    a = diag._population_row({'gold_group_index': 0}, candidates)
    assert 'power10_-1' in a['scale']['any_factors'] and not a['scale']['all_factors']
    assert a['candidates'][0]['scale']['factors'] == ['power10_-1']
    assert not a['candidates'][1]['scale']['factors']
    s = diag._population_summary([a], 'hasArea')
    assert s['scale']['any']['factors']['power10_-1'] == {'count': 1, 'denominator': 1}
    assert s['scale']['all']['factors']['power10_-1'] == {'count': 0, 'denominator': 1}
    capacity = diag._population_summary([a], 'hasCapacity')
    assert all(not name.startswith('square_') for name in capacity['scale']['any']['factors'])


def test_stable_ids_and_occurrence_mapping():
    expected = sha(encoded({"identity_schema": "lm-kbc-gold-group-v1", "domain": "gold_group", "benchmark": "lm-kbc-2026",
        "split": "val", "gold_sha256": "a" * 64, "SubjectEntity": " Ω ", "Relation": "r", "gold_group_index": 0}))
    assert diag.gold_identity("a" * 64, " Ω ", "r", 0) == expected
    assert diag.gold_identity("a" * 64, "Ω", "r", 0) != expected
    assert diag.gold_identity("a" * 64, " Ω ", "r", 1) != expected
    assert diag.gold_identity("b" * 64, " Ω ", "r", 0) != expected
    values = ["Québec", "quebec", "Québec", "---", ""]
    before = copy.deepcopy(values)
    nodes = diag._prediction_nodes(values, official, "q", "model", "run", "f" * 64)
    assert [n["value"] for n in nodes] == ["Québec", "---"]
    assert [[v["occurrence_index"] for v in n["occurrences"]] for n in nodes] == [[0, 1, 2], [3, 4]]
    assert values == before
    assert nodes != diag._prediction_nodes(values, official, "q", "other", "run", "f" * 64)


@pytest.fixture
def inputs(legacy_prepared, tmp_path):
    args = legacy_prepared.build()
    parent.analyze(**args)
    analysis = args['output_dir']
    files = {'analysis/' + n: (analysis / n).read_bytes() for n in ('queries.jsonl', 'summary.json', 'manifest.json')}
    root = Path(__file__).resolve().parents[1]
    for n in ('src/llm_kbc/rag_error_analysis.py', 'tests/test_rag_error_analysis.py', 'docs/rag_error_analysis.md'):
        files['source_snapshot/' + n] = (root / n).read_bytes()
    m = json.loads(files['analysis/manifest.json'])
    files['SOURCE_GIT_REVISION.txt'] = (m['analysis_code']['git_head'] + '\n').encode()
    files['provenance.json'] = encoded({'source_git_revision': m['analysis_code']['git_head'], 'analysis_source_uncommitted_at_execution': True})
    files['verification.json'] = encoded({'fixture': True})
    files['SHA256SUMS'] = ''.join(f'{sha(b)}  {n}\n' for n, b in sorted(files.items())).encode()
    archive = tmp_path / 'parent.tar.gz'
    archive.write_bytes(tar_bytes(files))
    return {'bundle': args['bundle_path'], 'checksum': args['checksum_path'], 'gold': args['gold_path'],
            'parent_analysis': analysis, 'parent_archive': archive, 'output': tmp_path / 'objects',
            'expected': diag.Expectations(bundle_sha256=args['expected_bundle_sha256'], gold_sha256=args['expected_gold_sha256'],
                archive_sha256=sha(archive.read_bytes()), parent_queries_sha256=sha(files['analysis/queries.jsonl']),
                parent_summary_sha256=sha(files['analysis/summary.json']), records_per_model=args['expected_records'])}


def read_output(args, name):
    return [json.loads(x) for x in (args['output'] / name).read_bytes().splitlines()]


def test_complete_synthetic_analysis_parent_parity_and_replay(inputs, tmp_path):
    before = {p: p.read_bytes() for p in (inputs['bundle'], inputs['gold'], inputs['parent_archive'])}
    m = diag.analyze(**inputs)
    assert m['record_counts'] == {'objects': 48, 'numerical': 12}
    rows = read_output(inputs, 'objects.jsonl')
    prior = [json.loads(x) for x in (inputs['parent_analysis'] / 'queries.jsonl').read_bytes().splitlines()]
    assert [r['score'] for r in rows] == [r['score'] for r in prior]
    assert [r['parsing_status'] for r in rows] == [r['parsing_status'] for r in prior]
    assert len({g['gold_id'] for r in rows for g in r['gold']}) == sum(len(r['gold']) for r in rows[:12])
    assert rows[0]['gold'][0]['gold_id'] == rows[12]['gold'][0]['gold_id']
    assert rows[0]['predictions'][0]['prediction_id'] != rows[12]['predictions'][0]['prediction_id']
    assert rows[0]['gold'][0]['gold_group_index'] == 0 and rows[0]['gold'][0]['evidence_object_index'] == 1
    assert 'candidate_audit.py' in m['analysis_code']['files_sha256']
    assert m['analysis_code']['files_sha256']['bm25_retrieval.py'] == sha(
        (Path(diag.__file__).parent / 'bm25_retrieval.py').read_bytes())
    assert m['limitations'] == diag.LIMITATIONS
    assert set(m['experiments']) == set(m['model_order'])
    for model in m['model_order']:
        cap = json.loads((inputs['output'] / 'summary.json').read_bytes())['per_model'][model]['numerical_relations']['hasCapacity']
        assert all(not name.startswith('square_') for name in cap['official_pairs']['scale']['all']['factors'])
        assert len(m['experiments'][model]['prediction_file']['sha256']) == 64
    assert diag.verify(**inputs)['verification'] == 'original-input-semantic-reconstruction'
    second = {**inputs, 'output': tmp_path / 'replay'}
    diag.analyze(**second)
    assert {p.name: p.read_bytes() for p in inputs['output'].iterdir()} == {p.name: p.read_bytes() for p in second['output'].iterdir()}
    assert all(p.read_bytes() == b for p, b in before.items())
    assert str(tmp_path).encode() not in b''.join(p.read_bytes() for p in inputs['output'].iterdir())


def test_executed_repository_helpers_are_individually_fingerprinted(inputs):
    package = Path(diag.__file__).resolve().parent
    executed = set()
    previous_profile = sys.getprofile()

    def profile(frame, event, argument):
        if event == 'call':
            path = Path(frame.f_code.co_filename)
            if path.is_relative_to(package):
                executed.add(path.relative_to(package).as_posix())

    sys.setprofile(profile)
    try:
        manifest = diag.analyze(**inputs)
    finally:
        sys.setprofile(previous_profile)
    fingerprints = manifest['analysis_code']['files_sha256']
    assert {'bm25_retrieval.py', 'candidate_audit.py', 'rag_context.py'} <= executed
    assert executed <= fingerprints.keys(), sorted(executed - fingerprints.keys())
    assert all(digest == sha((package / name).read_bytes()) for name, digest in fingerprints.items())


@pytest.mark.parametrize('mutation', ['missing', 'incorrect'])
def test_strict_verification_rejects_missing_or_incorrect_bm25_fingerprint(inputs, mutation):
    diag.analyze(**inputs)
    path = inputs['output'] / 'manifest.json'
    manifest = json.loads(path.read_bytes())
    fingerprints = manifest['analysis_code']['files_sha256']
    if mutation == 'missing':
        del fingerprints['bm25_retrieval.py']
    else:
        fingerprints['bm25_retrieval.py'] = '0' * 64
    path.write_bytes(encoded(manifest))
    with pytest.raises(diag.DiagnosticError, match='Completion/provenance'):
        diag.verify(**inputs)


@pytest.mark.parametrize('kind', ['objects_id', 'status', 'witness', 'edge', 'occurrence', 'trace', 'distance', 'summary', 'policy', 'missing_manifest', 'extra_file', 'malformed_outputs'])
def test_rehashed_semantic_output_tampering(inputs, kind):
    diag.analyze(**inputs)
    output = inputs['output']
    m = json.loads((output / 'manifest.json').read_bytes())
    if kind == 'missing_manifest':
        (output / 'manifest.json').unlink()
    elif kind == 'extra_file':
        (output / 'unexpected.txt').write_bytes(b'extra')
    elif kind == 'malformed_outputs':
        m['outputs'] = list(m['outputs'])
        (output / 'manifest.json').write_bytes(encoded(m))
    elif kind == 'policy':
        m['policy']['scale_window'] = '1/10'
        (output / 'manifest.json').write_bytes(encoded(m))
    else:
        filename = 'numerical.jsonl' if kind in ('trace', 'distance') else 'summary.json' if kind == 'summary' else 'objects.jsonl'
        rows = read_output(inputs, filename)
        if kind == 'objects_id': rows[0]['gold'][0]['gold_id'] = '0' * 64
        if kind == 'status': rows[0]['gold'][0]['status'] = 'ambiguous'
        if kind == 'witness': rows[0]['witness']['pairs'] = []
        if kind == 'edge': rows[0]['compatibility_edges'] = []
        if kind == 'occurrence': rows[0]['predictions'][0]['occurrences'] = []
        if kind == 'trace': rows[0]['trace'][0]['credited_gold_group_index'] = None
        if kind == 'distance': rows[0]['populations']['official_pairs'][0]['metrics']['absolute_error']['value'] = 999
        if kind == 'summary': rows[0]['attribution']['tp'] += 1
        content = b''.join(encoded(r) for r in rows)
        (output / filename).write_bytes(content)
        m['outputs'][filename] = {'sha256': sha(content), 'bytes': len(content)}
        (output / 'manifest.json').write_bytes(encoded(m))
    with pytest.raises(diag.DiagnosticError): diag.verify(**inputs)


@pytest.mark.parametrize('kind', ['archive', 'parent_queries', 'parent_summary', 'parent_manifest', 'bundle', 'gold', 'expected_hash', 'expected_count'])
def test_input_tampering_and_expectations_fail_before_output(inputs, kind):
    if kind in ('archive', 'bundle', 'gold'):
        p = inputs[{'archive': 'parent_archive'}.get(kind, kind)]
        p.write_bytes(p.read_bytes() + b'changed')
    elif kind.startswith('parent_'):
        p = inputs['parent_analysis'] / {'parent_queries': 'queries.jsonl', 'parent_summary': 'summary.json', 'parent_manifest': 'manifest.json'}[kind]
        p.write_bytes(p.read_bytes() + b' ')
    elif kind == 'expected_hash': inputs['expected'] = replace(inputs['expected'], archive_sha256='bad')
    else: inputs['expected'] = replace(inputs['expected'], records_per_model=True)
    with pytest.raises(diag.DiagnosticError): diag.analyze(**inputs)
    assert not inputs['output'].exists()


def test_parent_manifest_rehash_cannot_override_archived_original(inputs):
    p = inputs['parent_analysis'] / 'queries.jsonl'
    p.write_bytes(p.read_bytes().replace(b'complete_nonempty_answer', b'entirely_unmatched_answer', 1))
    m = inputs['parent_analysis'] / 'manifest.json'
    v = json.loads(m.read_bytes());v['outputs']['queries.jsonl'] = {'sha256': sha(p.read_bytes()), 'bytes': p.stat().st_size}
    m.write_bytes(encoded(v))
    inputs['expected'] = replace(inputs['expected'], parent_queries_sha256=sha(p.read_bytes()))
    with pytest.raises(diag.DiagnosticError, match='pinned archive'): diag.analyze(**inputs)
    assert not inputs['output'].exists()


@pytest.mark.parametrize('failure_at', [1, 2, 3, 4])
def test_interrupted_publication_no_completion(inputs, monkeypatch, failure_at):
    original = diag.corpus._publish;counter = []
    def fail(path, content):
        counter.append(path.name)
        if len(counter) == failure_at: raise KeyboardInterrupt()
        original(path, content)
    monkeypatch.setattr(diag.corpus, '_publish', fail)
    with pytest.raises(KeyboardInterrupt): diag.analyze(**inputs)
    assert not (inputs['output'] / 'manifest.json').exists()
    with pytest.raises(diag.DiagnosticError): diag.verify(**inputs)


def test_overwrite_refusal_and_hardlink_failure(inputs, monkeypatch):
    def unavailable(*a, **k): raise OSError('synthetic hard-link failure')
    monkeypatch.setattr(os, 'link', unavailable)
    with pytest.raises(diag.DiagnosticError): diag.analyze(**inputs)
    assert not (inputs['output'] / 'manifest.json').exists()
    with pytest.raises(diag.DiagnosticError, match='overwrite'): diag.analyze(**inputs)


def test_concurrent_publication(inputs, monkeypatch):
    original = diag._build;barrier = threading.Barrier(2);results = []
    def synchronized(**kw):
        built = original(**kw);barrier.wait(timeout=60);return built
    monkeypatch.setattr(diag, '_build', synchronized)
    def worker():
        try: diag.analyze(**inputs);results.append('complete')
        except diag.DiagnosticError: results.append('refused')
    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:t.start()
    for t in threads:t.join(timeout=90)
    assert sorted(results) == ['complete', 'refused']
    monkeypatch.setattr(diag, '_build', original)
    diag.verify(**inputs)


@pytest.mark.parametrize('error', [RecursionError('PAX chain'), AttributeError('malformed field')])
def test_frozen_helper_exceptions_contained(inputs, monkeypatch, error):
    def bad(*a, **k):raise error
    monkeypatch.setattr(parent, '_archive', bad)
    with pytest.raises(diag.DiagnosticError): diag.analyze(**inputs)
    assert not inputs['output'].exists()


def test_cli_help_no_gpu_imports_and_production_pin_refusal(inputs, capsys):
    with pytest.raises(SystemExit) as e: diag.main(['--help'])
    assert e.value.code == 0
    argv = [v for k in ('bundle', 'checksum', 'gold', 'parent_analysis', 'parent_archive', 'output')
            for v in ('--' + k.replace('_', '-'), str(inputs[k]))]
    with pytest.raises(SystemExit) as e: diag.main(argv)
    assert e.value.code == 2 and 'Traceback' not in capsys.readouterr().err
    assert not inputs['output'].exists()
    script = "from llm_kbc import rag_object_diagnostics; import sys; assert not {'torch','transformers','pandas'} & sys.modules.keys()"
    subprocess.run([sys.executable, '-B', '-c', script], check=True)
