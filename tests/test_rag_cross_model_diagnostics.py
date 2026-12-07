"""Synthetic contracts and independent exhaustive cross-model expectations."""

import copy
import gzip
import hashlib
import io
import itertools
import json
import os
import subprocess
import sys
import tarfile
import threading
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from llm_kbc import rag_cross_model_diagnostics as diag
from test_rag_retrieval_generation_diagnostics import Cohort, packed

MODELS = ["synthetic/A", "synthetic/B", "synthetic/C", "synthetic/D"]
GOLD = "a" * 64


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def fp(data):
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def records(pattern_queries, *, relation="personHasCityOfDeath", statuses=None):
    """Independent compact RAG-06.5 record producer, not a scoring oracle.

    Each input list is one query's gold groups. For A, TP is assigned a feasible
    count locally; no arbitrary object is promoted to definite credit.
    """
    queries, objects = [], []
    for mi, model in enumerate(MODELS):
        for index, patterns in enumerate(pattern_queries, 1):
            subject = f"Synthetic Éntity {index}"
            qid = diag.upstream._query_id(GOLD, {"SubjectEntity": subject, "Relation": relation})
            ids = [diag.upstream.attribution.gold_identity(GOLD, subject, relation, g) for g in range(len(patterns))]
            outcomes = [p[mi] for p in patterns]
            tp = outcomes.count("M") + int("A" in outcomes)
            predicted = tp
            parsing = statuses[mi] if statuses else "parsed_nonempty" if predicted else "parsed_empty"
            if parsing != "parsed_nonempty":
                assert tp == 0
            score = {"SubjectEntity": subject, "Relation": relation, "tp": tp, "total_gt": len(patterns),
                     "total_pred": predicted, "p": 1 if predicted else 0, "r": tp / len(patterns) if patterns else 0, "f1": 0}
            availability = dict.fromkeys(diag.STAGES, "verified_nonempty")
            numeric = relation in ("hasArea", "hasCapacity")
            q = {"schema_version": diag.upstream.VERSION, "model_id": model, "input_index": index,
                 "SubjectEntity": subject, "Relation": relation, "query_id": qid, "gold_cardinality": len(patterns), "gold_ids": ids,
                 "source_availability": {"status": "full_candidate_availability", "candidate_page_ids": [index]}, "availability": availability,
                 "coverage_query_sha256": "b" * 64, "parent_record_sha256": "c" * 64,
                 "object_record_sha256": "d" * 64, "raw_response_sha256": "e" * 64,
                 "score": score, "false_positives": predicted - tp, "false_negatives": len(patterns) - tp,
                 "parsing_status": parsing, "parse_error": "malformed JSON" if parsing == "parse_failure_abstention" else None,
                 "attribution_counts": dict(Counter({"M": "matched", "U": "unmatched", "A": "ambiguous"}[v] for v in outcomes)),
                 "prediction_attribution_references": [{"prediction_index": i, "prediction_id": hashlib.sha256(f"{mi}/{index}/{i}".encode()).hexdigest(),
                      "status": "official_greedy_matched" if numeric else "definitely_matched"} for i in range(predicted)]}
            local = []
            for gi, (gid, letter) in enumerate(zip(ids, outcomes, strict=True)):
                aliases = [f"Original 名称 {index}/{gi}", f"Alias {index}/{gi}"]
                if numeric:
                    aliases = [str(100 + gi)]
                outcome = {"M": "matched", "U": "unmatched", "A": "ambiguous"}[letter]
                policies = {}
                for name in diag.POLICIES:
                    applies = name.startswith("numeric") == (relation in diag.upstream.coverage.lexical.NUMERIC_RELATIONS)
                    state = "covered" if applies else "not_applicable"
                    p = {"applicable": applies, "eligible": applies, "pattern": "11111" if applies else None,
                         "stages": {s: {"covered": applies, "eligible": applies, "excluded_observation": False, "status": state}
                                    for s in (*diag.STAGES, "heading_title_observations")}}
                    p["flags"] = diag.upstream.diagnostic_flags(outcome, p)
                    policies[name] = p
                local.append({"schema_version": diag.upstream.VERSION, "model_id": model, "input_index": index,
                    "SubjectEntity": subject, "Relation": relation, "query_id": qid, "gold_id": gid, "gold_group_index": gi,
                    "evidence_object_index": gi + 1, "aliases": aliases, "aliases_sha256": fp(encoded(aliases))["sha256"],
                    "attribution_status": ({"M": "official_greedy_matched", "U": "official_greedy_unmatched"} if numeric else
                                           {"M": "definitely_matched", "U": "definitely_unmatched", "A": "ambiguous"})[letter],
                    "outcome": outcome, "parsing_status": parsing, "availability": availability,
                    "source_availability": q["source_availability"]["status"], "coverage_record_sha256": "f" * 64,
                    "object_record_sha256": q["object_record_sha256"], "policies": policies})
            q["diagnostic_counts"] = {p: {f: sum(o["policies"][p]["flags"][f] is True for o in local)
                                         for f in diag.upstream.FLAGS} for p in diag.POLICIES}
            queries.append(q)
            objects.extend(local)
    return queries, objects


def align(pattern_queries, **kwargs):
    return diag.align(*records(pattern_queries, **kwargs), MODELS, GOLD)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    """Build a real upstream schema using its synthetic native join fixtures."""
    root = tmp_path_factory.mktemp("cross-model-archive")
    c = Cohort(root)
    original = list(c.models)
    c.models = original + ["synthetic/model-C", "synthetic/model-D"]
    for field in ("pr", "ob", "nr"):
        rows = getattr(c, field)
        old = copy.deepcopy(rows)
        for new, old_model in zip(c.models[2:], original, strict=True):
            for row in old:
                if row["model_id"] == old_model:
                    row["model_id"] = new
                    rows.append(copy.deepcopy(row))
    for row in c.ob + c.nr:
        p = next(p for p in c.pr if (p["model_id"], p["input_index"]) == (row["model_id"], row["input_index"]))
        row["parent_record_sha256"] = diag.upstream._digest(p)
    for new, old in zip(c.models[2:], original, strict=True):
        c.pm["experiments"][new] = copy.deepcopy(c.pm["experiments"][old])
        c.pm["experiments"][new]["model_profile"]["model"] = new
    c.pm.update(model_order=c.models, model_query_instances=len(c.pr))
    c.om.update(model_order=c.models, record_counts={"objects": len(c.ob), "numerical": len(c.nr)},
                historical_working_tree_dirty=dict.fromkeys(c.models, True))
    c.pr.sort(key=lambda r: (c.models.index(r["model_id"]), r["input_index"]))
    c.ob.sort(key=lambda r: (c.models.index(r["model_id"]), r["input_index"]))
    c.nr.sort(key=lambda r: (c.models.index(r["model_id"]), r["input_index"]))
    c.save()
    out = root / "upstream"
    diag.upstream.analyze(c.inputs, out, pins=c.pins)
    files = {"diagnostics/" + p.name: p.read_bytes() for p in out.iterdir()}
    source = Path(diag.upstream.__file__).read_bytes()
    files["src/llm_kbc/rag_retrieval_generation_diagnostics.py"] = source
    path = root / "input.tar.gz"
    path.write_bytes(packed(files))
    return path, files, c.models


@pytest.fixture
def input_archive(bundle, tmp_path):
    path = tmp_path / "input.tar.gz"
    path.write_bytes(bundle[0].read_bytes())
    return path


def execute(path, output):
    return diag.analyze(path, output, expected_sha256=fp(path.read_bytes())["sha256"])


def load_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_exhaustive_binary_patterns_pairs_and_oracles():
    patterns = ["".join(p) for p in itertools.product("MU", repeat=4)]
    groups, queries = align([patterns])
    s = diag._cohort(groups, queries, MODELS, evidence=False)
    assert len(groups) == 16 and len(queries) == 1
    assert {p: r["numerator"] for p, r in s["binary_patterns"].items()} == dict.fromkeys(patterns, 1)
    assert [s["matched_model_counts"][str(k)]["numerator"] for k in range(5)] == [1, 4, 6, 4, 1]
    assert s["shared_failure"]["numerator"] == s["shared_success"]["numerator"] == 1
    for i, pair in enumerate(itertools.combinations(range(4), 2)):
        p = s["pairwise"][i]
        assert p["models"] == [MODELS[j] for j in pair]
        assert p["pair_resolved"]["counts"] == dict.fromkeys(("MM", "MU", "UM", "UU"), 4)
        assert p["common_resolved"]["failure_jaccard"]["value"] == 1 / 3
    subsets = s["oracle"]["subsets"]
    assert len(subsets) == 15
    for subset in subsets:
        selected = [MODELS.index(m) for m in subset["models"]]
        expected = sum(any(p[i] == "M" for i in selected) for p in patterns)
        assert subset["common_resolved"]["numerator"] == expected == 16 - 2 ** (4 - len(selected))
        assert subset["common_resolved"]["micro"] == expected / 16
        for item in subset["marginal_additions"]:
            j = MODELS.index(item["added_model"])
            gain = sum(p[j] == "M" and all(p[i] == "U" for i in selected) for p in patterns)
            assert item["count"] == gain
    assert s["oracle"]["all_model_gain_over_best_individual"]["count"] == 7
    assert all(v["count"] == 1 for v in s["oracle"]["exclusive_contributions"].values())


def test_exhaustive_ternary_bounds_and_pair_cohorts():
    # Two ambiguous groups per query avoid pretending one A is credit-resolved.
    patterns = ["".join(p) for p in itertools.product("MUA", repeat=4)]
    groups, queries = align([[p, p] for p in patterns])
    s = diag._cohort(groups, queries, MODELS, evidence=False)
    assert s["fully_resolved_groups"] == 32 and s["unresolved_groups"] == 130
    assert sum(s["unresolved_ternary_patterns"].values()) == 130
    for subset in s["oracle"]["subsets"]:
        selected = [MODELS.index(m) for m in subset["models"]]
        bounds = subset["ambiguity_bounds_full_cohort"]
        assert bounds["lower"]["numerator"] == 2 * sum(any(p[i] == "M" for i in selected) for p in patterns)
        assert bounds["upper"]["numerator"] == 2 * sum(any(p[i] != "U" for i in selected) for p in patterns)
        assert bounds["upper"]["denominator"] == 162
    for pair in s["pairwise"]:
        assert pair["pair_resolved"]["denominator"] == 72
        assert pair["pair_resolved"]["excluded_ambiguous"] == 90
        assert pair["common_resolved"]["denominator"] == 32
    ambiguous = next(g for g in groups if g["correctness_pattern"] == "AAUU")
    assert ambiguous["possible_matched_models"] == [0, 2]
    assert ambiguous["shared_failure"] is None and ambiguous["exclusive_success"] is None


def test_directional_complementarity():
    g, q = align([["MUUU", "MUUU", "UMUU", "UUUU"]])
    p = diag._cohort(g, q, MODELS, evidence=False)["pairwise"][0]["pair_resolved"]
    assert p["counts"] == {"MM": 0, "MU": 2, "UM": 1, "UU": 1}
    assert p["left_only_success"]["micro"] == .5
    assert p["right_only_success"]["micro"] == .25
    assert p["failure_jaccard"] == {"numerator": 1, "denominator": 4, "value": .25,
                                    "micro": .25, "query_macro": .25, "contributing_queries": 1}


def test_micro_macro_and_query_accounting():
    g, q = align([["MMMM"], ["UUUU"] * 3, []])
    s = diag._cohort(g, q, MODELS, evidence=False)
    single = s["oracle"]["subsets"][0]["common_resolved"]
    assert single == {"numerator": 1, "denominator": 4, "micro": .25, "query_macro": .5, "contributing_queries": 2}
    assert s["query_level"]["queries"] == 3 and s["query_level"]["empty_gold_queries"] == 1
    assert q[-1]["gold_outcome_agreement"] is None and not q[-1]["group_pattern_counts"]
    assert s["query_level"]["shared_incorrect_abstention"]["denominator"] == 2


@pytest.mark.parametrize("patterns", [[[]], [["MMMM"]], [["AAAA", "AAAA"]]])
def test_zero_denominators(patterns):
    g, q = align(patterns)
    s = diag._cohort(g, q, MODELS, evidence=False)
    if not g or "A" in g[0]["correctness_pattern"]:
        assert s["oracle"]["subsets"][0]["common_resolved"]["micro"] is None
    if not g or g[0]["correctness_pattern"] == "MMMM":
        assert s["pairwise"][0]["pair_resolved"]["failure_jaccard"]["value"] is None


def test_parsing_and_empty_gold_are_orthogonal():
    g, q = align([[], ["UUUU"]], statuses=["parse_failure_abstention", "parsed_empty", "parse_failure_abstention", "parsed_empty"])
    assert not g[0]["shared_success"]
    assert q[0]["category_agreement"] and not q[0]["parsing_agreement"]
    assert q[0]["category_profile"] == ["correct_scoring_abstention"] * 4
    assert q[1]["category_profile"] == ["incorrect_scoring_abstention"] * 4
    assert q[0]["empty_gold_scoring_abstentions"] == MODELS
    assert q[1]["shared_incorrect_abstention"]
    assert q[1]["parse_failure_models"] == [MODELS[0], MODELS[2]]


def test_equal_categories_do_not_imply_equal_gold_outcomes():
    _, q = align([["MUMU", "UMUM"]])
    assert q[0]["category_agreement"]
    assert q[0]["category_profile"] == ["partially_correct_answer"] * 4
    assert q[0]["gold_outcome_agreement"] is False


def update_policies(queries, objects, updates):
    for o in objects:
        updates(o)
        for p in o["policies"].values():
            p["pattern"] = "".join(str(int(p["stages"][s]["covered"])) for s in diag.STAGES) if p["eligible"] else None
            p["flags"] = diag.upstream.diagnostic_flags(o["outcome"], p)
    for q in queries:
        local = [o for o in objects if (o["model_id"], o["query_id"]) == (q["model_id"], q["query_id"])]
        q["diagnostic_counts"] = {p: {f: sum(o["policies"][p]["flags"][f] is True for o in local)
                                      for f in diag.upstream.FLAGS} for p in diag.POLICIES}


def test_evidence_counted_once_all_states_and_available_denominators():
    qs, os_ = records([["UUUU"] * 4])
    states = ["covered", "ambiguous_only", "absent", "unsupported"]
    def change(o):
        state = states[o["gold_group_index"]]
        if state == "unsupported":
            o["aliases"] = ["!!!"]
            o["aliases_sha256"] = fp(encoded(o["aliases"]))["sha256"]
        for name in ("string_primary", "string_aliases"):
            p = o["policies"][name]
            p["eligible"] = state != "unsupported"
            for obs in p["stages"].values():
                obs.update(status=state, covered=state == "covered", eligible=p["eligible"])
    update_policies(qs, os_, change)
    g, q = diag.align(qs, os_, MODELS, GOLD)
    e = diag._evidence(g, MODELS)["string_aliases"]["stages"][diag.STAGES[-1]]["cohort"]
    assert e["accounting"] == {"covered": 1, "ambiguous_only": 1, "absent": 1, "unsupported": 1, "not_applicable": 0}
    assert e["coverage"]["denominator"] == 3 and e["coverage"]["numerator"] == 1
    assert e["outcomes_given_coverage"]["no_unambiguous"]["shared_failure"]["denominator"] == 2
    assert e["outcomes_given_coverage"]["covered"]["shared_failure"]["micro"] == 1
    assert diag._evidence(g, MODELS)["numeric_exact_primary"]["stages"][diag.STAGES[-1]]["cohort"]["accounting"]["not_applicable"] == 4
    # Verified empty belongs in cohort denominator, never available conditional.
    for record in qs + os_:
        record["availability"] = dict.fromkeys(diag.STAGES, "verified_empty")
    def absent(o):
        o["aliases"] = ["Supported original label"]
        o["aliases_sha256"] = fp(encoded(o["aliases"]))["sha256"]
        for name in ("string_primary", "string_aliases"):
            p = o["policies"][name]
            p["eligible"] = True
            for obs in p["stages"].values():
                obs.update(status="absent", covered=False, eligible=True)
    update_policies(qs, os_, absent)
    g, q = diag.align(qs, os_, MODELS, GOLD)
    e = diag._evidence(g, MODELS)["string_aliases"]["stages"][diag.STAGES[-1]]
    assert e["cohort"]["coverage"]["denominator"] == 4
    assert e["evidence_available"]["coverage"]["denominator"] == 0


@pytest.mark.parametrize("mutation", [
    lambda q, o: q.pop(), lambda q, o: q.append(copy.deepcopy(q[0])),
    lambda q, o: o.pop(), lambda q, o: o.append(copy.deepcopy(o[0])),
    lambda q, o: q[0].update(model_id="unexpected"),
    lambda q, o: o[0].update(gold_id="0" * 64),
    lambda q, o: o[0].update(aliases=["Changed"], aliases_sha256=fp(encoded(["Changed"]))["sha256"]),
    lambda q, o: o[0].update(aliases_sha256="0" * 64),
    lambda q, o: o[0].update(gold_group_index=True),
    lambda q, o: o[0].update(evidence_object_index=True),
    lambda q, o: q[0].update(input_index=True),
    lambda q, o: q[0]["score"].update(tp=True),
    lambda q, o: q[0]["score"].update(total_gt=1.0),
    lambda q, o: q[0]["score"].update(total_pred=-1),
    lambda q, o: q[0]["score"].update(tp=2),
    lambda q, o: q[0]["score"].update(p=True),
    lambda q, o: q[0]["score"].update(f1=float("nan")),
    lambda q, o: q[0].update(false_negatives=True),
    lambda q, o: q[0].update(parsing_status="parsed_empty"),
    lambda q, o: q[0].update(parse_error="unexpected"),
    lambda q, o: o[0].update(outcome="unmatched"),
    lambda q, o: o[0].update(coverage_record_sha256="0" * 64),
    lambda q, o: q[0]["attribution_counts"].update(matched=True),
    lambda q, o: q[0]["prediction_attribution_references"][0].update(prediction_index=True),
    lambda q, o: o[0]["policies"]["string_aliases"].update(eligible=1),
    lambda q, o: o[0]["policies"]["string_aliases"].update(pattern="00000"),
    lambda q, o: o[0]["policies"]["string_aliases"]["stages"][diag.STAGES[0]].update(covered=1),
    lambda q, o: o[0]["policies"]["string_aliases"]["stages"][diag.STAGES[0]].update(status="absent"),
    lambda q, o: o[0]["policies"]["string_aliases"]["flags"].update(matched_with_packed=False),
    lambda q, o: q[0]["availability"].update({diag.STAGES[0]: "unverifiable"}),
])
def test_malformed_alignment_rejected(mutation):
    queries, objects = records([["MMMM"]])
    mutation(queries, objects)
    with pytest.raises((diag.DiagnosticError, KeyError, TypeError)):
        diag.align(queries, objects, MODELS, GOLD)


def test_conflicting_shared_evidence_even_with_consistent_flags():
    qs, os_ = records([["MMMM"]])
    def change(o):
        if o["model_id"] == MODELS[1]:
            for name in ("string_primary", "string_aliases"):
                for obs in o["policies"][name]["stages"].values():
                    obs.update(covered=False, status="absent")
    update_policies(qs, os_, change)
    with pytest.raises(diag.DiagnosticError, match="Conflicting shared"):
        diag.align(qs, os_, MODELS, GOLD)


def test_original_indices_alias_order_and_no_input_mutation():
    qs, os_ = records([["MUMU", "UMUM"], []])
    before = copy.deepcopy((qs, os_))
    g, q = diag.align(qs, os_, MODELS, GOLD)
    assert (qs, os_) == before
    assert [r["gold_group_index"] for r in g] == [0, 1]
    assert [r["evidence_object_index"] for r in g] == [1, 2]
    assert g[0]["aliases"] == ["Original 名称 1/0", "Alias 1/0"]


def test_complete_native_archive_and_strict_replay(input_archive, bundle, tmp_path):
    output = tmp_path / "result"
    manifest = execute(input_archive, output)
    assert manifest["model_order"] == bundle[2]
    s = json.loads((output / "summary.json").read_bytes())
    assert (s["unique_queries"], s["unique_gold_groups"], s["model_query_instances"], s["model_gold_instances"]) == (4, 4, 16, 16)
    assert {p.name for p in output.iterdir()} == {*diag.FILES, "manifest.json"}
    groups = load_rows(output / "groups.jsonl")
    assert [g["correctness_pattern"] for g in groups] == ["MUMU", "UUUU", "UMUM", "MUMU"]
    assert diag.verify(input_archive, output, expected_sha256=fp(input_archive.read_bytes())["sha256"])["verification"] == diag.POLICY["verification"]
    other = tmp_path / "replay"
    execute(input_archive, other)
    assert all((output / n).read_bytes() == (other / n).read_bytes() for n in (*diag.FILES, "manifest.json"))


@pytest.mark.parametrize("mutation", [
    lambda m: m.update(status="incomplete"),
    lambda m: m.update(schema_version="unsupported"),
    lambda m: m.update(analysis_code={}),
    lambda m: m.update(native_tokenizers_replayed=True),
    lambda m: m["inputs"]["prediction_archive"].update(sha256="0" * 64),
    lambda m: m["upstream"][0]["completion"].update(model_order=["wrong"]),
    lambda m: m["upstream"][1]["completion"].update(official_tolerance=.1),
    lambda m: m["upstream"][2]["completion"].update(selected_query_ids=[]),
    lambda m: m["outputs"]["objects.jsonl"].update(bytes=True),
    lambda m: m["trusted_archive_sha256"].update(coverage="0" * 64),
])
def test_resealed_malformed_upstream_manifests(bundle, tmp_path, mutation):
    files = copy.deepcopy(bundle[1])
    m = json.loads(files["diagnostics/manifest.json"])
    mutation(m)
    files["diagnostics/manifest.json"] = encoded(m)
    path = tmp_path / "mutated.tar.gz"
    path.write_bytes(packed(files))
    with pytest.raises(diag.DiagnosticError):
        execute(path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:/drive", "CON", "x\\backslash"])
def test_hostile_archive_names(bundle, tmp_path, name):
    files = copy.deepcopy(bundle[1])
    files[name] = b"unsafe"
    path = tmp_path / "bad.tar.gz"
    path.write_bytes(packed(files))
    with pytest.raises(diag.DiagnosticError):
        execute(path, tmp_path / "output")


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.CHRTYPE])
def test_unsupported_archive_members(bundle, tmp_path, kind):
    member = tarfile.TarInfo("unsafe")
    member.type, member.linkname = kind, "elsewhere"
    path = tmp_path / "bad.tar.gz"
    path.write_bytes(packed(bundle[1], special=member))
    with pytest.raises(diag.DiagnosticError):
        execute(path, tmp_path / "output")


def test_checksum_pin_and_bounds(input_archive, tmp_path):
    with pytest.raises(diag.DiagnosticError, match="Malformed"):
        diag.analyze(input_archive, tmp_path / "bad", expected_sha256="not-a-hash")
    with pytest.raises(diag.DiagnosticError, match="fingerprint"):
        diag.analyze(input_archive, tmp_path / "bad", expected_sha256="0" * 64)
    with pytest.raises(diag.DiagnosticError, match="resource limit"):
        diag.analyze(input_archive, tmp_path / "bad", expected_sha256=fp(input_archive.read_bytes())["sha256"], limits=replace(diag.Limits(), expanded=100))


@pytest.mark.parametrize("name", ["groups.jsonl", "queries.jsonl", "summary.json", "manifest.json"])
def test_rehashed_semantic_tampering(input_archive, tmp_path, name):
    output = tmp_path / "output"
    execute(input_archive, output)
    if name.endswith("jsonl"):
        rows = load_rows(output / name)
        if name == "groups.jsonl":
            rows[0]["model_outcomes"] = ["U"] * 4
            rows[0]["correctness_pattern"] = "UUUU"
        else:
            rows[0]["models"][0]["score"]["tp"] = 0
            rows[0]["category_profile"][0] = "incorrect_scoring_abstention"
        data = b"".join(encoded(r) for r in rows)
    else:
        row = json.loads((output / name).read_bytes())
        if name == "summary.json":
            row["overall"]["oracle"]["subsets"][0]["common_resolved"]["numerator"] += 1
        else:
            row["policy"]["oracle"] = "false-ensemble-performance-claim"
        data = encoded(row)
    (output / name).write_bytes(data)
    manifest = json.loads((output / "manifest.json").read_bytes())
    if name != "manifest.json":
        manifest["outputs"][name] = fp(data)
        (output / "manifest.json").write_bytes(encoded(manifest))
    with pytest.raises(diag.DiagnosticError, match="Semantic reconstruction"):
        diag.verify(input_archive, output, expected_sha256=fp(input_archive.read_bytes())["sha256"])


def test_interrupt_and_no_clobber(input_archive, tmp_path, monkeypatch):
    output = tmp_path / "output"
    original = diag.upstream.corpus._publish
    def interrupt(path, data):
        if path.name == "queries.jsonl":
            raise KeyboardInterrupt()
        return original(path, data)
    monkeypatch.setattr(diag.upstream.corpus, "_publish", interrupt)
    with pytest.raises(KeyboardInterrupt):
        execute(input_archive, output)
    assert (output / "groups.jsonl").exists() and not (output / "manifest.json").exists()
    with pytest.raises(diag.DiagnosticError, match="Incomplete"):
        diag.verify(input_archive, output, expected_sha256=fp(input_archive.read_bytes())["sha256"])
    with pytest.raises(diag.DiagnosticError, match="fresh"):
        execute(input_archive, output)


def test_concurrent_publication(input_archive, tmp_path, monkeypatch):
    output = tmp_path / "output"
    contents, manifest = diag._build(input_archive, fp(input_archive.read_bytes())["sha256"], diag.Limits())
    barrier = threading.Barrier(2)
    def build(*args):
        barrier.wait(timeout=30)
        return contents, manifest
    monkeypatch.setattr(diag, "_build", build)
    outcomes = []
    def publish():
        try:
            execute(input_archive, output)
            outcomes.append("complete")
        except diag.DiagnosticError:
            outcomes.append("rejected")
    threads = [threading.Thread(target=publish) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert sorted(outcomes) == ["complete", "rejected"]


def test_hash_seed_replay_and_cli(input_archive, tmp_path):
    roots = [tmp_path / "seed1", tmp_path / "seed2"]
    for seed, output in zip(("1", "9173"), roots, strict=True):
        process = subprocess.run([sys.executable, "-B", "-m", "llm_kbc.rag_cross_model_diagnostics", "--archive", str(input_archive),
            "--expected-sha256", fp(input_archive.read_bytes())["sha256"], "--output", str(output)],
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True, timeout=120)
        assert process.returncode == 0, process.stderr
    assert all((roots[0] / n).read_bytes() == (roots[1] / n).read_bytes() for n in (*diag.FILES, "manifest.json"))
    bad = subprocess.run([sys.executable, "-B", "-m", "llm_kbc.rag_cross_model_diagnostics", "--archive", str(input_archive),
        "--expected-sha256", "bad", "--output", str(tmp_path / "bad")], capture_output=True, text=True)
    assert bad.returncode == 2 and "Traceback" not in bad.stderr


def test_executed_helper_fingerprints(input_archive, tmp_path):
    executed = set()
    root = Path(diag.__file__).parent
    def profile(frame, event, arg):
        if event == "call":
            path = Path(frame.f_code.co_filename)
            if path.is_absolute() and path.is_relative_to(root):
                executed.add(path.relative_to(root).as_posix())
    sys.setprofile(profile)
    try:
        manifest = execute(input_archive, tmp_path / "output")
    finally:
        sys.setprofile(None)
    assert executed <= manifest["analysis_code"].keys()
    assert "rag_cross_model_diagnostics.py" in executed
    assert "rag_retrieval_generation_diagnostics.py" in executed
    for name in executed:
        assert manifest["analysis_code"][name] == fp((root / name).read_bytes())["sha256"]
    assert "not-Git-blobs" in manifest["source_hash_semantics"]


def test_strata_supplement_and_input_preservation(input_archive, tmp_path):
    before = input_archive.read_bytes()
    output = tmp_path / "output"
    execute(input_archive, output)
    s = json.loads((output / "summary.json").read_bytes())
    assert set(s["strata"]) == {"relation", "cardinality", "relation_cardinality", "source_availability", "evidence_availability_profile", "parsing_profile"}
    assert s["supplementary_string_excluding_awardWonBy"]["unique_gold_groups"] == 3
    assert input_archive.read_bytes() == before


@pytest.mark.parametrize("relation", ["countryLandBordersCountry", "personHasCityOfDeath", "hasCapacity", "awardWonBy", "companyTradesAtStockExchange", "hasArea"])
def test_six_relations_preserve_frozen_policies(relation):
    groups, queries = align([["MMMM", "UUUU"]], relation=relation)
    numeric = relation in ("hasCapacity", "hasArea")
    for g in groups:
        for name, p in g["policies"].items():
            assert p["applicable"] == p["eligible"] == (name.startswith("numeric") == numeric)
            assert p["pattern"] == ("11111" if p["eligible"] else None)
    assert queries[0]["gold_cardinality_bin"] == "2-5"


def test_ambiguous_evidence_is_not_ambiguous_attribution():
    qs, os_ = records([["AAAA", "AAAA"]])
    def change(o):
        for name in ("string_primary", "string_aliases"):
            for obs in o["policies"][name]["stages"].values():
                obs.update(status="ambiguous_only", covered=False)
    update_policies(qs, os_, change)
    g, q = diag.align(qs, os_, MODELS, GOLD)
    view = diag._evidence(g, MODELS)["string_aliases"]["stages"][diag.STAGES[-1]]["cohort"]
    assert view["coverage"]["denominator"] == 2
    assert view["accounting"]["ambiguous_only"] == 2
    conditioned = view["outcomes_given_coverage"]["ambiguous_only"]
    assert conditioned["shared_failure"]["denominator"] == 0
    assert conditioned["excluded_ambiguous_attribution"] == 2
    assert q[0]["gold_outcome_agreement"] is None


@pytest.mark.parametrize("mutation", [
    lambda q, o: q[0].update(extra=True),
    lambda q, o: o[0].update(extra=True),
    lambda q, o: q[0]["score"].update(extra=True),
    lambda q, o: q[0]["prediction_attribution_references"][0].update(status="definitely_unmatched"),
    lambda q, o: q[0].update(gold_ids=list(reversed(q[0]["gold_ids"]))),
    lambda q, o: q[0].update(diagnostic_counts={}),
    lambda q, o: o[0].update(evidence_object_index=0),
    lambda q, o: o[0].update(aliases=[""]),
    lambda q, o: q[0]["source_availability"].update(status=""),
])
def test_additional_contract_failures(mutation):
    qs, os_ = records([["MMMM", "MMMM"]])
    mutation(qs, os_)
    with pytest.raises(diag.DiagnosticError):
        diag.align(qs, os_, MODELS, GOLD)


def test_primary_and_subset_coverage_gains_rejected():
    for kind in ("primary", "subset"):
        qs, os_ = records([["MMMM"]])
        def change(o):
            if kind == "primary":
                for obs in o["policies"]["string_aliases"]["stages"].values():
                    obs.update(covered=False, status="absent")
            else:
                for name in ("string_primary", "string_aliases"):
                    o["policies"][name]["stages"][diag.STAGES[2]].update(covered=False, status="absent")
        update_policies(qs, os_, change)
        with pytest.raises(diag.DiagnosticError, match="contradiction|gain"):
            diag.align(qs, os_, MODELS, GOLD)


@pytest.mark.parametrize("kind", ["checksum", "json", "blank", "missing-source", "duplicate-key", "summary"])
def test_corrupt_archive_payloads(bundle, tmp_path, kind):
    files = copy.deepcopy(bundle[1])
    if kind == "checksum":
        # Inventory remains truthful, but the upstream manifest is not resealed.
        files["diagnostics/queries.jsonl"] += b"{}\n"
    elif kind == "json":
        files["diagnostics/queries.jsonl"] = b"not JSON\n"
    elif kind == "blank":
        files["diagnostics/queries.jsonl"] += b"\n"
    elif kind == "missing-source":
        del files["src/llm_kbc/rag_retrieval_generation_diagnostics.py"]
    elif kind == "duplicate-key":
        files["diagnostics/manifest.json"] = b'{"status":"complete","status":"complete"}\n'
    else:
        summary = json.loads(files["diagnostics/summary.json"])
        summary["unique_queries"] += 1
        files["diagnostics/summary.json"] = encoded(summary)
    if kind not in ("duplicate-key", "missing-source", "checksum"):
        m = json.loads(files["diagnostics/manifest.json"])
        for name in diag.upstream.FILES:
            m["outputs"][name] = fp(files["diagnostics/" + name])
        files["diagnostics/manifest.json"] = encoded(m)
    path = tmp_path / "bad.tar.gz"
    path.write_bytes(packed(files))
    with pytest.raises(diag.DiagnosticError):
        execute(path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_internal_checksum_mismatch(bundle, tmp_path):
    # Create valid tar headers containing an intentionally stale SHA256SUMS.
    files = {**bundle[1], "SHA256SUMS": b"0" * 64 + b"  diagnostics/manifest.json\n"}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    path = tmp_path / "bad.tar.gz"
    path.write_bytes(gzip.compress(buffer.getvalue(), mtime=0))
    with pytest.raises(diag.DiagnosticError, match="checksum inventory"):
        execute(path, tmp_path / "output")


def test_source_and_input_changes_block_completion(input_archive, tmp_path, monkeypatch):
    original = diag.upstream.corpus._publish
    initial = input_archive.read_bytes()
    def change(path, data):
        result = original(path, data)
        if path.name == "summary.json":
            input_archive.write_bytes(initial + b"corruption")
        return result
    monkeypatch.setattr(diag.upstream.corpus, "_publish", change)
    with pytest.raises(diag.DiagnosticError):
        diag.analyze(input_archive, tmp_path / "output", expected_sha256=fp(initial)["sha256"])
    assert not (tmp_path / "output/manifest.json").exists()


def test_exact_source_bytes_not_newline_normalized(input_archive, tmp_path, monkeypatch):
    manifest = execute(input_archive, tmp_path / "output")
    code = diag.upstream._code
    def changed():
        result = code()
        result["rag_cross_model_diagnostics.py"] = "0" * 64
        return result
    monkeypatch.setattr(diag.upstream, "_code", changed)
    with pytest.raises(diag.DiagnosticError, match="Semantic reconstruction"):
        diag.verify(input_archive, tmp_path / "output", expected_sha256=fp(input_archive.read_bytes())["sha256"])
    assert manifest["analysis_code"]["rag_cross_model_diagnostics.py"] != "0" * 64


def resealed_input(bundle, tmp_path, mutate):
    """Reseal all outer bindings; parent-completion contradictions must survive."""
    files = copy.deepcopy(bundle[1])
    mutate(files)
    queries = [json.loads(v) for v in files["diagnostics/queries.jsonl"].splitlines()]
    objects = [json.loads(v) for v in files["diagnostics/objects.jsonl"].splitlines()]
    manifest = json.loads(files["diagnostics/manifest.json"])
    files["diagnostics/summary.json"] = encoded(diag.upstream.summarize(queries, objects, bundle[2]))
    manifest["outputs"] = {n: fp(files["diagnostics/" + n]) for n in diag.upstream.FILES}
    files["diagnostics/manifest.json"] = encoded(manifest)
    path = tmp_path / "resealed.tar.gz"
    path.write_bytes(packed(files))
    return path


@pytest.mark.parametrize("parent", range(3))
@pytest.mark.parametrize("mutation", ["bytes", "sha256", "missing", "malformed", "completion"])
def test_parent_completion_independently_bound(bundle, tmp_path, parent, mutation):
    def mutate(files):
        m = json.loads(files["diagnostics/manifest.json"])
        entry = m["upstream"][parent]
        key = ("analysis/" if parent < 2 else "coverage/") + "manifest.json"
        if mutation == "completion":
            entry["completion"]["analysis_code"]["git_head"] = "9" * 40
            if parent == 0:
                m["upstream"][1]["completion"]["parent_execution_git_head"] = "9" * 40
        elif mutation == "missing":
            del entry["payloads"][key]
        elif mutation == "malformed":
            entry["payloads"][key] = {"sha256": "0" * 64, "bytes": True}
        elif mutation == "bytes":
            entry["payloads"][key]["bytes"] += 1
        else:
            entry["payloads"][key]["sha256"] = "0" * 64
        files["diagnostics/manifest.json"] = encoded(m)
    path = resealed_input(bundle, tmp_path, mutate)
    with pytest.raises(diag.DiagnosticError):
        execute(path, tmp_path / "out")
    assert not (tmp_path / "out/manifest.json").exists()


@pytest.mark.parametrize("field,value", [
    ("limitations", None), ("limitations", []), ("limitations", [False]), ("limitations", [" "]),
    ("environment", []), ("environment", {"python": "3.11", "extra": True}),
    ("environment", {"python": ""}), ("native_tokenizers_replayed", 0),
    ("native_evidence_reconstructed", 0), ("inputs", []), ("outputs", []),
    ("policy", []), ("limits", []), ("upstream", {}), ("trusted_archive_sha256", []),
])
def test_manifest_field_types(bundle, tmp_path, field, value):
    def mutate(files):
        m = json.loads(files["diagnostics/manifest.json"])
        m[field] = value
        files["diagnostics/manifest.json"] = encoded(m)
    # Do not let the resealing helper replace an intentionally invalid outputs field.
    files = copy.deepcopy(bundle[1])
    mutate(files)
    path = tmp_path / "bad.tar.gz"
    path.write_bytes(packed(files))
    with pytest.raises(diag.DiagnosticError):
        execute(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("action", ["missing", "extra"])
def test_manifest_exact_root_schema(bundle, tmp_path, action):
    def mutate(files):
        m = json.loads(files["diagnostics/manifest.json"])
        if action == "missing":
            del m["limitations"]
        else:
            m["unrecognized_required_semantics"] = {"split": "test"}
        files["diagnostics/manifest.json"] = encoded(m)
    path = resealed_input(bundle, tmp_path, mutate)
    with pytest.raises(diag.DiagnosticError):
        execute(path, tmp_path / "out")


def alias_contract(queries, objects, aliases, primary, any_alias):
    """Explicit expected eligibility, independent of production eligibility code."""
    def change(o):
        o["aliases"] = list(aliases)
        o["aliases_sha256"] = fp(encoded(aliases))["sha256"]
        for name, p in o["policies"].items():
            eligible = p["applicable"] and (primary if name.endswith("primary") else any_alias)
            p["eligible"] = eligible
            for state in p["stages"].values():
                state.update(eligible=eligible, covered=False, status="absent" if eligible else
                             "unsupported" if p["applicable"] else "not_applicable")
    update_policies(queries, objects, change)


@pytest.mark.parametrize("relation,aliases,primary,any_alias", [
    ("personHasCityOfDeath", ["!!!"], False, False),
    ("personHasCityOfDeath", ["!!!", "Long Unicode 名称"], False, True),
    ("personHasCityOfDeath", ["É", "!!!"], True, True),
    ("personHasCityOfDeath", ["１２３"], True, True),
    ("hasArea", ["1e3", "1000.00"], False, True),
    ("hasArea", ["−1", "12,34"], False, False),
    ("hasArea", ["-0.00", "+1,234.50"], True, True),
    ("hasCapacity", ["１２３"], True, True),
])
def test_alias_eligibility_all_policies(relation, aliases, primary, any_alias):
    queries, objects = records([["UUUU"]], relation=relation)
    alias_contract(queries, objects, aliases, primary, any_alias)
    groups, _ = diag.align(queries, objects, MODELS, GOLD)
    assert groups[0]["aliases"] == aliases
    # Both false support and false exclusion must fail even with coherent states/flags.
    for name in diag.POLICIES:
        qs, os_ = copy.deepcopy((queries, objects))
        def flip(o):
            p = o["policies"][name]
            p["eligible"] = not p["eligible"]
            for state in p["stages"].values():
                state.update(eligible=p["eligible"], covered=False,
                             status="absent" if p["eligible"] else "unsupported" if p["applicable"] else "not_applicable")
        update_policies(qs, os_, flip)
        with pytest.raises(diag.DiagnosticError, match="eligibility"):
            diag.align(qs, os_, MODELS, GOLD)


@pytest.mark.parametrize("policy", diag.POLICIES)
def test_policy_applicability_cannot_be_relabelled(policy):
    qs, os_ = records([["UUUU"]])
    os_[0]["policies"][policy]["applicable"] = not os_[0]["policies"][policy]["applicable"]
    with pytest.raises(diag.DiagnosticError, match="applicability"):
        diag.align(qs, os_, MODELS, GOLD)


@pytest.mark.parametrize("states", list(itertools.product(("covered", "ambiguous_only", "absent"), repeat=3)))
def test_subset_observation_state_enumeration(states):
    qs, os_ = records([["UUUU"]])
    def change(o):
        for name in ("string_primary", "string_aliases"):
            p = o["policies"][name]
            # Raw and cleaned need not have an observation; no false monotonicity.
            for stage in diag.STAGES[:2]:
                p["stages"][stage].update(status="absent", covered=False)
            for stage, status in zip(diag.STAGES[2:], states, strict=True):
                p["stages"][stage].update(status=status, covered=status == "covered")
    update_policies(qs, os_, change)
    # Independent allowed successors: C -> C/A/N; A -> A/N; N -> N.
    allowed = {"covered": {"covered", "ambiguous_only", "absent"},
               "ambiguous_only": {"ambiguous_only", "absent"}, "absent": {"absent"}}
    valid = all(b in allowed[a] for a, b in zip(states, states[1:]))
    if valid:
        diag.align(qs, os_, MODELS, GOLD)
    else:
        with pytest.raises(diag.DiagnosticError, match="subset"):
            diag.align(qs, os_, MODELS, GOLD)


@pytest.mark.parametrize("relation", ["personHasCityOfDeath", "hasArea"])
def test_conditional_distributions_conserve_all_populations(relation):
    ambiguous = "AAAA" if relation == "personHasCityOfDeath" else "UMUM"
    qs, os_ = records([["MMMM"], ["UUUU", ambiguous, ambiguous], ["MUMU"], ["UUUU"]], relation=relation)
    for row in qs + os_:
        if row["input_index"] == 4:
            row["availability"] = dict.fromkeys(diag.STAGES, "verified_empty")
    def change(o):
        unsupported = o["input_index"] == 2 and o["gold_group_index"] == 0
        if unsupported:
            o["aliases"] = ["!!!"]
            o["aliases_sha256"] = fp(encoded(o["aliases"]))["sha256"]
        for p in o["policies"].values():
            if p["applicable"]:
                p["eligible"] = not unsupported
                status = "unsupported" if unsupported else "covered" if o["input_index"] == 1 else (
                    "ambiguous_only" if o["input_index"] == 2 else "absent")
                for state in p["stages"].values():
                    state.update(eligible=p["eligible"], covered=status == "covered", status=status)
    update_policies(qs, os_, change)
    groups, queries = diag.align(qs, os_, MODELS, GOLD)
    summary = diag.summarize(groups, queries, MODELS)
    def verify(evidence, selected):
        for policy in diag.POLICIES:
            for stage in diag.STAGES:
                for view in ("cohort", "evidence_available"):
                    rows = [g for g in selected if view == "cohort" or g["availability"][stage] == "verified_nonempty"]
                    table = evidence[policy]["stages"][stage][view]
                    for status, distribution in table["pattern_given_status"].items():
                        local = [g for g in rows if g["policies"][policy]["stages"][stage]["status"] == status]
                        expected = Counter(g["correctness_pattern"] for g in local)
                        assert set(distribution) == set(expected)
                        assert sum(r["numerator"] for r in distribution.values()) == len(local)
                        if local:
                            assert sum(r["micro"] for r in distribution.values()) == pytest.approx(1, abs=1e-12)
                            assert sum(r["query_macro"] for r in distribution.values()) == pytest.approx(1, abs=1e-12)
                        for pattern, row in distribution.items():
                            assert row["numerator"] == expected[pattern] and row["denominator"] == len(local)
                            ids = {g["query_id"] for g in local}
                            fractions = [sum(g["correctness_pattern"] == pattern for g in local if g["query_id"] == qid) /
                                         sum(g["query_id"] == qid for g in local) for qid in ids]
                            assert row["query_macro"] == pytest.approx(sum(fractions) / len(ids))
    verify(summary["overall"]["evidence"], groups)
    # Independently identify each occupied stratum's population from its query count.
    for strata in summary["strata"].values():
        for cohort in strata.values():
            if cohort["unique_gold_groups"] == len(groups):
                verify(cohort["evidence"], groups)
    # Every conditioned table in every occupied stratum conserves its own accounting.
    def walk(value):
        if isinstance(value, dict):
            if "pattern_given_status" in value:
                for status, distribution in value["pattern_given_status"].items():
                    assert sum(row["numerator"] for row in distribution.values()) == value["accounting"][status]
                    if value["accounting"][status]:
                        assert sum(row["micro"] for row in distribution.values()) == pytest.approx(1, abs=1e-12)
                        assert sum(row["query_macro"] for row in distribution.values()) == pytest.approx(1, abs=1e-12)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(summary)


def observation_profiles(queries, objects, profiles, exclusions=None):
    """Independent compact observations; no production validation as an oracle."""
    def change(o):
        for name, p in o["policies"].items():
            if not p["eligible"]:
                continue
            for i, stage in enumerate((*diag.STAGES, "heading_title_observations")):
                status = profiles.get(name, ["absent"] * 6)[i]
                p["stages"][stage].update(status=status, covered=status == "covered",
                    excluded_observation=(exclusions or {}).get(name, [False] * 6)[i])
    update_policies(queries, objects, change)


CROSS_PAIRS = (("string_primary", "string_aliases"),
               ("numeric_exact_primary", "numeric_exact_aliases"),
               ("numeric_tolerance_primary", "numeric_tolerance_aliases"),
               ("numeric_exact_primary", "numeric_tolerance_primary"),
               ("numeric_exact_aliases", "numeric_tolerance_aliases"))


@pytest.mark.parametrize("pair", CROSS_PAIRS)
@pytest.mark.parametrize("stage_index", range(6))
@pytest.mark.parametrize("states", list(itertools.product(("absent", "ambiguous_only", "covered"), repeat=2)))
def test_cross_policy_state_matrix(pair, stage_index, states):
    numeric = pair[0].startswith("numeric")
    qs, os_ = records([["UUUU"]], relation="hasArea" if numeric else "personHasCityOfDeath")
    alias_contract(qs, os_, ["100", "200"] if numeric else ["First name", "Different name"], True, True)
    profiles = {}
    # Keep other edges neutral while exercising exactly one containment edge.
    if numeric:
        for name in diag.POLICIES:
            if name.startswith("numeric"):
                profiles[name] = ["covered" if name.endswith("aliases") or "tolerance" in name else "absent"] * 6
        if pair == ("numeric_tolerance_primary", "numeric_tolerance_aliases"):
            profiles["numeric_exact_primary"] = profiles["numeric_exact_aliases"] = ["absent"] * 6
        if pair == ("numeric_exact_aliases", "numeric_tolerance_aliases"):
            profiles["numeric_exact_primary"] = profiles["numeric_tolerance_primary"] = ["absent"] * 6
    for name, status in zip(pair, states, strict=True):
        # C predecessors and absent successors preserve all within-policy subsets.
        profiles[name] = ["covered" if i < stage_index else status if i == stage_index else "absent" for i in range(6)]
    observation_profiles(qs, os_, profiles)
    allowed = {"absent": {"absent", "ambiguous_only", "covered"},
               "ambiguous_only": {"ambiguous_only", "covered"}, "covered": {"covered"}}
    if states[1] in allowed[states[0]]:
        diag.align(qs, os_, MODELS, GOLD)
    else:
        with pytest.raises(diag.DiagnosticError, match="Cross-policy"):
            diag.align(qs, os_, MODELS, GOLD)


@pytest.mark.parametrize("numeric", [False, True])
@pytest.mark.parametrize("states", list(itertools.product(("absent", "ambiguous_only", "covered"), repeat=2)))
@pytest.mark.parametrize("excluded", list(itertools.product((False, True), repeat=2)))
def test_singleton_semantic_equivalence(numeric, states, excluded):
    qs, os_ = records([["UUUU"]], relation="hasCapacity" if numeric else "personHasCityOfDeath")
    alias_contract(qs, os_, ["100"] if numeric else ["Only name"], True, True)
    profiles, exclusions = {}, {}
    for name in diag.POLICIES:
        if name.startswith("numeric") == numeric:
            side = int(name.endswith("aliases"))
            profiles[name] = [states[side]] * 6
            exclusions[name] = [excluded[side]] * 6
    observation_profiles(qs, os_, profiles, exclusions)
    if states[0] == states[1] and excluded[0] == excluded[1]:
        diag.align(qs, os_, MODELS, GOLD)
    else:
        with pytest.raises(diag.DiagnosticError, match="Equivalent alias"):
            diag.align(qs, os_, MODELS, GOLD)


@pytest.mark.parametrize("relation,aliases", [
    ("personHasCityOfDeath", ["Only name", "!!!"]),
    ("personHasCityOfDeath", ["\uff2b", "K"]),
    ("hasArea", ["100", "not numeric"]),
    ("hasArea", ["100", "100.00"]),
    ("hasArea", ["1,000", "1000"]),
    ("hasCapacity", ["0", "-0.00"]),
    ("hasCapacity", ["-100", "-100.000"]),
])
def test_equivalent_effective_alias_selections(relation, aliases):
    qs, os_ = records([["UUUU"]], relation=relation)
    alias_contract(qs, os_, aliases, True, True)
    profiles = {name: ["covered"] * 6 for name in diag.POLICIES if name.endswith("aliases")}
    observation_profiles(qs, os_, profiles)
    with pytest.raises(diag.DiagnosticError, match="Equivalent alias"):
        diag.align(qs, os_, MODELS, GOLD)


@pytest.mark.parametrize("pair", CROSS_PAIRS)
@pytest.mark.parametrize("excluded", list(itertools.product((False, True), repeat=2)))
def test_cross_policy_exclusion_containment(pair, excluded):
    numeric = pair[0].startswith("numeric")
    qs, os_ = records([["UUUU"]], relation="hasArea" if numeric else "personHasCityOfDeath")
    alias_contract(qs, os_, ["100", "200"] if numeric else ["First name", "Second name"], True, True)
    exclusions = {name: [True] * 6 for name in diag.POLICIES}
    for name, flag in zip(pair, excluded, strict=True):
        exclusions[name] = [flag] * 6
    if pair == ("numeric_tolerance_primary", "numeric_tolerance_aliases"):
        exclusions["numeric_exact_primary"] = exclusions["numeric_exact_aliases"] = [False] * 6
    if pair == ("numeric_exact_aliases", "numeric_tolerance_aliases"):
        exclusions["numeric_exact_primary"] = exclusions["numeric_tolerance_primary"] = [False] * 6
    observation_profiles(qs, os_, {}, exclusions)
    if not excluded[0] or excluded[1]:
        diag.align(qs, os_, MODELS, GOLD)
    else:
        with pytest.raises(diag.DiagnosticError, match="Cross-policy exclusion"):
            diag.align(qs, os_, MODELS, GOLD)


@pytest.mark.parametrize("numeric", [False, True])
@pytest.mark.parametrize("stage", (*diag.STAGES, "heading_title_observations"))
def test_ineligible_policies_cannot_report_exclusions(numeric, stage):
    qs, os_ = records([["UUUU"]], relation="hasArea" if numeric else "personHasCityOfDeath")
    alias_contract(qs, os_, ["???"], False, False)
    diag.align(qs, os_, MODELS, GOLD)
    os_[0]["policies"]["numeric_exact_primary" if numeric else "string_primary"]["stages"][stage]["excluded_observation"] = True
    with pytest.raises(diag.DiagnosticError, match="Ineligible"):
        diag.align(qs, os_, MODELS, GOLD)


@pytest.mark.parametrize("stage", diag.STAGES[3:])
def test_excluded_observations_cannot_appear_in_passage_subsets(stage):
    qs, os_ = records([["UUUU"]])
    observation_profiles(qs, os_, {}, {name: [s == stage for s in (*diag.STAGES, "heading_title_observations")]
                                      for name in ("string_primary", "string_aliases")})
    with pytest.raises(diag.DiagnosticError, match="Excluded observation subset gain"):
        diag.align(qs, os_, MODELS, GOLD)


@pytest.mark.parametrize("kind", ["primary_observation", "singleton", "numeric_containment"])
def test_resealed_cross_policy_failures_block_generate_and_verify(bundle, tmp_path, kind):
    baseline = tmp_path / "baseline"
    execute(bundle[0], baseline)
    def mutate(files):
        qs = [json.loads(v) for v in files["diagnostics/queries.jsonl"].splitlines()]
        os_ = [json.loads(v) for v in files["diagnostics/objects.jsonl"].splitlines()]
        def change(o):
            if kind == "numeric_containment" and o["Relation"] == "hasArea":
                for name, p in o["policies"].items():
                    if name.startswith("numeric"):
                        for state in p["stages"].values():
                            state.update(covered="exact" in name, status="covered" if "exact" in name else "absent")
            if kind != "numeric_containment" and o["Relation"] == "countryLandBordersCountry" and o["gold_group_index"] == 0:
                for state in o["policies"]["string_primary"]["stages"].values():
                    state.update(covered=False, status="ambiguous_only" if kind == "primary_observation" else "absent")
                if kind == "primary_observation":
                    for state in o["policies"]["string_aliases"]["stages"].values():
                        state.update(covered=False, status="absent")
        update_policies(qs, os_, change)
        files["diagnostics/queries.jsonl"] = b"".join(encoded(q) for q in qs)
        files["diagnostics/objects.jsonl"] = b"".join(encoded(o) for o in os_)
    path = resealed_input(bundle, tmp_path, mutate)
    with pytest.raises(diag.DiagnosticError):
        execute(path, tmp_path / "bad")
    with pytest.raises(diag.DiagnosticError):
        diag.verify(path, baseline, expected_sha256=fp(path.read_bytes())["sha256"])
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("policy", diag.POLICIES)
@pytest.mark.parametrize("stage", (*diag.STAGES, "heading_title_observations"))
def test_not_applicable_policies_have_no_exclusions(policy, stage):
    qs, os_ = records([["UUUU"]], relation="personHasCityOfDeath" if policy.startswith("numeric") else "hasArea")
    os_[0]["policies"][policy]["stages"][stage]["excluded_observation"] = True
    with pytest.raises(diag.DiagnosticError, match="Ineligible"):
        diag.align(qs, os_, MODELS, GOLD)


@pytest.mark.parametrize("aliases", [["0"], ["-0.00", "0"], ["0", "invalid"]])
def test_zero_target_exact_and_tolerance_are_equivalent(aliases):
    qs, os_ = records([["UUUU"]], relation="hasArea")
    alias_contract(qs, os_, aliases, True, True)
    profiles = {name: ["covered"] * 6 for name in ("numeric_tolerance_primary", "numeric_tolerance_aliases")}
    observation_profiles(qs, os_, profiles)
    with pytest.raises(diag.DiagnosticError, match="Zero-target"):
        diag.align(qs, os_, MODELS, GOLD)


@pytest.mark.parametrize("aliases,primary", [(["100"], True), (["-100"], True), (["invalid", "100"], False), (["0", "100"], True)])
def test_valid_tolerance_only_observations(aliases, primary):
    qs, os_ = records([["UUUU"]], relation="hasCapacity")
    alias_contract(qs, os_, aliases, primary, True)
    profiles = {"numeric_tolerance_aliases": ["covered"] * 6}
    if primary and aliases[0] != "0":
        profiles["numeric_tolerance_primary"] = ["covered"] * 6
    observation_profiles(qs, os_, profiles)
    diag.align(qs, os_, MODELS, GOLD)


def test_native_numeric_keys_preserve_normalization_expansion_limits():
    # 2,200 valid input characters expand to 4,400 ASCII digits under NFKC.
    # The upstream Decimal parser accepts this within its 4,096-character
    # original-alias bound; integer-string conversion must not add a new limit.
    aliases = ["\u2469" * 2200]
    qs, os_ = records([["UUUU"]], relation="hasArea")
    alias_contract(qs, os_, aliases, True, True)
    groups, _ = diag.align(qs, os_, MODELS, GOLD)
    assert groups[0]["aliases"] == aliases


@pytest.mark.parametrize("numeric", [False, True])
@pytest.mark.parametrize("stage_index", range(5))
def test_verified_empty_body_cannot_have_excluded_observations(numeric, stage_index):
    qs, os_ = records([["UUUU"]], relation="hasArea" if numeric else "personHasCityOfDeath")
    for row in qs + os_:
        row["availability"] = {s: "verified_empty" if i >= stage_index else "verified_nonempty"
                               for i, s in enumerate(diag.STAGES)}
    observation_profiles(qs, os_, {}, {p: [True] * 5 + [False] for p in diag.POLICIES})
    with pytest.raises(diag.DiagnosticError, match="verified-empty"):
        diag.align(qs, os_, MODELS, GOLD)
