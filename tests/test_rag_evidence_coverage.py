"""Synthetic offline diagnostics; no HPC artifacts, network, or held-out labels."""

import copy
import json
from dataclasses import replace

import pytest

from llm_kbc import evidence_corpus as corpus
from llm_kbc import rag_corpus_assembly as assembly
from llm_kbc import rag_evidence_coverage as coverage
from llm_kbc import rag_retrieval as retrieval
from llm_kbc import wikipedia_collect as collection
from test_rag_corpus_assembly import arguments, change_cached_pages, environment


def evidence(raw="", processed="", retrieved=""):
    return {stage: [{"doc_id": "doc-1", "text": text, "revision_id": "101",
        **({"passage_id": stage, "rank": 1} if stage != "raw" else {})}]
        for stage, text in zip(coverage.STAGES, (raw, processed, retrieved))}


def matches(aliases, text, *, relation="awardWonBy", view="aliases"):
    obj = coverage.match_objects([aliases], relation, evidence(text, text, text))[0]
    return obj["views"][view]["stages"]["raw"]


@pytest.mark.parametrize("text,alias", [
    ("CAFÉ\n  Société", "café société"), ("Cafe\u0301", "Café"),
    ("Straße", "STRASSE"), ("東京大学", "東京大学"), ("Ａｌｐｈａ", "Alpha"),
    ("[New York]", "New York"), ("Côte-d’Ivoire", "Côte-d’Ivoire"),
])
def test_unicode_case_whitespace_and_punctuation(text, alias):
    assert matches([alias], text)["covered"]


@pytest.mark.parametrize("text,alias", [
    ("Parisian", "Paris"), ("New_York", "York"), ("XParis", "Paris"),
    ("Paris2", "Paris"), ("Café", "Cafe"), ("東京大学校", "東京大学"),
    ("Paris\u0301", "Paris"), ("Cote d'Ivoire", "Côte-d’Ivoire"),
])
def test_no_substrings_accent_removal_or_punctuation_repair(text, alias):
    assert not matches([alias], text)["covered"]


def test_alias_object_count_and_primary_proxy_are_separate():
    obj = coverage.match_objects([["Long Original", "New York", "New York"]], "awardWonBy",
        evidence("New York New York", "New York", "New York"))[0]
    assert not obj["views"]["primary"]["stages"]["raw"]["covered"]
    assert obj["views"]["aliases"]["stages"]["raw"]["covered"]
    assert len(obj["views"]["aliases"]["stages"]["raw"]["witnesses"]) == 2
    assert obj["primary_label_proxy"] == "Long Original"


@pytest.mark.parametrize("alias,reason", [("May", "common_word"), ("NYSE", "short_uppercase_code"),
    ("UK", "short_alias"), ("reading", "common_word")])
def test_ambiguous_candidate_observations_are_retained_not_counted(alias, reason):
    state = matches([alias], alias)
    assert state["ambiguous_observation"] and not state["covered"]
    assert reason in state["witnesses"][0]["ambiguity_reasons"]


def test_shared_aliases_across_objects_and_numeric_equivalence():
    objects = coverage.match_objects([["Alpha", "Shared Name"], ["Beta", "shared name"]],
        "awardWonBy", evidence("Shared Name"))
    assert all(not o["views"]["aliases"]["stages"]["raw"]["covered"] for o in objects)
    assert all(o["views"]["aliases"]["stages"]["raw"]["witnesses"][0]["ambiguity_reasons"]
        == ["shared_by_gold_objects"] for o in objects)
    numeric = coverage.match_objects([["15.4"], ["15.40"]], "hasArea", evidence("15.4"))
    assert all(not o["views"]["primary"]["stages"]["raw"]["covered"] for o in numeric)


@pytest.mark.parametrize("target,text", [("5556", "5,556"), ("7500", "7,500"), ("15.4", "15.40"),
    ("0", "0.00"), ("-15.4", "-15.40"), ("+418", "418"), ("15.40", "15.4."),
    ("5556", "Capacity: 5556, followed by words."), ("12", "12 spectators")])
def test_exact_numeric_equality(target, text):
    state = matches([target], text, relation="hasArea")
    assert state["covered"] and state["witnesses"][0]["numeric_value"] is not None


@pytest.mark.parametrize("target,text", [("5556", "15556"), ("5556", "55560"), ("15", "15.4"),
    ("4", "15.4"), ("12", "12,34"), ("34", "12,34"), ("418", "ID418"), ("418", "418abc"),
    ("418", "ID_418"), ("15.4", "15.5"), ("500", "5e500"), ("1", "2026-1-1"),
    ("5", ".5"), ("418", "−418"), ("12", "12/34"), ("12", "12.3.4"), ("0", "NaN"),
    ("5556", "5 556"), ("12", "12–34"), ("1", "1⁄2"), ("2", "½"),
    ("1", "1×10³"), ("3", "10^3"), ("12", "12:34"), ("5", "5÷2"),
    ("12", "12 345"), ("345", "12 345"), ("5", "5 556"), ("556", "5 556")])
def test_numeric_partial_identifiers_approximation_and_malformed_rejected(target, text):
    assert not matches([target], text, relation="hasCapacity")["covered"]


@pytest.mark.parametrize("target", ["1e3", "NaN", "Infinity", "1,23", "15 km2"])
def test_unsupported_numeric_gold_alias_does_not_fall_back_to_text(target):
    assert not matches([target], target, relation="hasArea")["covered"]


def query(groups, source, relation="awardWonBy", index=1):
    objects = coverage.match_objects(groups, relation, source)
    return {"input_index": index, "SubjectEntity": "Synthetic", "Relation": relation,
        "gold_object_count": len(groups), "objects": objects}


def test_independent_transitions_macro_micro_empty_and_relations():
    rows = [query([["Alpha"], ["Bravo"], ["Charlie"]], evidence("Alpha Bravo", "Alpha Charlie", "Charlie")),
        query([["Delta"]], evidence("Delta", "Delta", "Delta"), relation="personHasCityOfDeath", index=2),
        query([], evidence(), index=3)]
    summary = coverage.summarize(rows)
    metrics = summary["overall"]["primary"]
    assert metrics["query_count"] == 3 and metrics["excluded_empty_gold_queries"] == 1
    assert metrics["stages"]["retrieved"]["micro_mention_coverage"] == 2 / 4
    assert metrics["stages"]["retrieved"]["macro_mention_coverage"] == (1 / 3 + 1) / 2
    assert metrics["stages"]["retrieved"]["queries_with_complete_coverage"] == 1
    assert metrics["transitions"]["raw_to_processed"] == {"matched_to_matched": 2,
        "matched_to_unmatched": 1, "unmatched_to_matched": 1, "unmatched_to_unmatched": 0,
        "conditional_retention": 2 / 3}
    assert metrics["patterns"]["non_monotonic"] == 1
    assert metrics["patterns"]["raw_not_processed"] == 1
    assert metrics["patterns"]["processed_not_retrieved"] == 1
    assert summary["per_relation"]["awardWonBy"]["primary"]["stages"]["retrieved"]["micro_mention_coverage"] == 1 / 3
    empty = coverage.summarize([rows[-1]])["overall"]["aliases"]
    assert empty["stages"]["raw"]["micro_mention_coverage"] is None
    assert empty["stages"]["raw"]["macro_mention_coverage"] is None
    assert empty["transitions"]["raw_to_processed"]["conditional_retention"] is None


def test_no_cross_passage_matches_and_no_numerator_inflation():
    source = evidence("New York", "", "New York")
    source["processed"] = [{"doc_id": "1", "text": "New"}, {"doc_id": "2", "text": "York"}]
    row = query([["New York"]], source)
    assert not row["objects"][0]["views"]["primary"]["stages"]["processed"]["covered"]
    source["retrieved"] *= 3
    metrics = coverage.summarize([query([["New York"]], source)])["overall"]["primary"]
    assert metrics["stages"]["retrieved"]["covered_gold_objects"] == 1


def test_witness_offsets_context_and_input_immutability():
    source = evidence("x " * 100 + "CAFÉ\nParis" + " y" * 100)
    before = copy.deepcopy(source)
    witness = matches(["Café Paris"], source["raw"][0]["text"])["witnesses"][0]
    normalized = coverage.normalize(source["raw"][0]["text"])
    assert normalized[witness["start"]:witness["end"]] == "café paris"
    assert len(witness["excerpt"]) <= 160 + len("café paris")
    assert witness["normalized_text_sha256"] == corpus._sha256(normalized.encode())
    assert source == before


def write_train(root, rows):
    directory = root / "training"
    directory.mkdir(exist_ok=True)
    path = directory / "train.jsonl"
    data = b"".join(corpus._json_bytes(r) for r in rows)
    path.write_bytes(data)
    return path, corpus._sha256(data)


@pytest.fixture
def prepared(environment, monkeypatch):
    args = arguments(environment, environment["discover"]("v1", ("Alpha", "Beta", "Missing")))
    environment["seed"]((1, 2))
    assembly.assemble(**args)
    options = {"assembly_dir": args["output_dir"], **{k: v for k, v in args.items() if k != "output_dir"}}
    path = environment["root"] / "retrieval.jsonl"
    retrieval.retrieve(**options, output_path=path)
    train, sha = write_train(environment["root"], [
        {"SubjectEntity": "Alpha", "Relation": "hasArea", "ObjectEntities": [["1"]]},
        {"SubjectEntity": "Beta", "Relation": "hasCapacity", "ObjectEntities": []},
        {"SubjectEntity": "Missing", "Relation": "awardWonBy", "ObjectEntities": [["Some Name"]]}])
    monkeypatch.setattr(collection, "_fetch", lambda *a, **k: pytest.fail("Network forbidden"))
    return {**options, "train_path": train, "expected_train_sha256": sha,
        "retrieval_path": path, "output_dir": environment["root"] / "diagnostic"}


def test_complete_real_readers_replay_and_source_integrity(prepared):
    paths = [p for p in prepared["assembly_dir"].rglob("*") if p.is_file()]
    before = {p: p.read_bytes() for p in paths}
    manifest = coverage.diagnose(**prepared)
    rows, checked = coverage.load_diagnostics(prepared["output_dir"])
    assert checked == manifest and len(rows) == 3
    assert rows[1]["gold_object_count"] == 0 and rows[1]["mention_coverage"]["primary"]["stages"]["raw"]["micro_mention_coverage"] is None
    assert rows[2]["retrieval_status"] == "unresolved_discovery" and rows[2]["raw_document_ids"] == []
    # Alpha's raw source contains '1' only in its own historical document.
    for row in rows:
        for obj in row["objects"]:
            for view in coverage.VIEWS:
                for stage in coverage.STAGES:
                    for witness in obj["views"][view]["stages"][stage]["witnesses"]:
                        assert witness["doc_id"] in row["raw_document_ids"]
                        assert witness["revision_id"] in {"101", "102"}
    other = {**prepared, "output_dir": prepared["output_dir"].with_name("replay")}
    assert coverage.diagnose(**other) == manifest
    for name in (*coverage.FILES, "manifest.json"):
        assert (prepared["output_dir"] / name).read_bytes() == (other["output_dir"] / name).read_bytes()
    assert all(p.read_bytes() == data for p, data in before.items())


def test_raw_query_locality_and_zero_passage_document_visibility():
    from types import SimpleNamespace
    pool = SimpleNamespace(availability={"candidate_page_ids": [1]})
    documents = {"own": SimpleNamespace(text="Alpha", title="Own", source_url="url", revision_id="1", content_sha256="x", retrieved_at="time", language="en"),
        "foreign": SimpleNamespace(text="Foreign", title="Other", source_url="url", revision_id="2", content_sha256="y", retrieved_at="time", language="en")}
    metadata = {key: {"page_id": page, "revision_timestamp": "time", "license": {}, "attribution_history_url": "url"}
        for key, page in (("own", 1), ("foreign", 2))}
    source = coverage._evidence(replace(retrieval.EvidencePool(1, {}, pool.availability, (), (), "x")), [], documents, metadata)
    assert [r["doc_id"] for r in source["raw"]] == ["own"]
    assert source["processed"] == []
    assert not coverage.match_objects([["Foreign"]], "awardWonBy", source)[0]["views"]["primary"]["stages"]["raw"]["covered"]


@pytest.mark.parametrize("damage", ["duplicate", "normalized_duplicate", "missing", "alias_group", "malformed", "namespace", "pool", "retrieval", "manifest"])
def test_alignment_and_integrity_fail_before_publication(prepared, monkeypatch, damage):
    if damage in {"duplicate", "normalized_duplicate", "missing", "alias_group", "malformed"}:
        data = prepared["train_path"].read_bytes()
        rows = coverage.bm25._rows(data, "test")
        if damage in {"duplicate", "normalized_duplicate"}:
            rows.append({**rows[0], "SubjectEntity": " alpha " if damage == "normalized_duplicate" else "Alpha"})
        elif damage == "missing": rows[0]["SubjectEntity"] = "Different"
        elif damage == "alias_group": rows[0]["ObjectEntities"] = [[]]
        data = b"broken\n" if damage == "malformed" else b"".join(corpus._json_bytes(r) for r in rows)
        prepared["train_path"].write_bytes(data)
        prepared["expected_train_sha256"] = corpus._sha256(data)
    elif damage in {"namespace", "pool"}:
        original = retrieval.load_evidence_pools
        def changed(**options):
            pools, provenance = original(**options)
            if damage == "namespace": pools[0].query_provenance["relation_namespace"] = "foreign"
            else: pools[0] = replace(pools[0], evidence_pool_sha256="0" * 64)
            return pools, provenance
        monkeypatch.setattr(retrieval, "load_evidence_pools", changed)
    elif damage == "retrieval": prepared["retrieval_path"].write_bytes(b"{}\n")
    else: (prepared["assembly_dir"] / "manifest.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        coverage.diagnose(**prepared)
    assert not prepared["output_dir"].exists()


@pytest.mark.parametrize("sha", ["0" * 64, "xyz", "A" * 64, None])
def test_training_pin_mismatch_and_malformed(prepared, sha):
    with pytest.raises(ValueError, match="SHA256"):
        coverage.diagnose(**{**prepared, "expected_train_sha256": sha})
    assert not prepared["output_dir"].exists()


def test_reject_nontraining_filename_and_pilot_expectation(prepared):
    other = prepared["train_path"].with_name("validation_copy.jsonl")
    other.write_bytes(prepared["train_path"].read_bytes())
    with pytest.raises(ValueError, match="train.jsonl"):
        coverage.diagnose(**{**prepared, "train_path": other})
    with pytest.raises(ValueError, match="production training SHA256"):
        coverage.diagnose(**prepared, verify_pilot=True)
    assert not prepared["output_dir"].exists()


def test_no_clobber_and_tampered_diagnostic_rejected(prepared):
    coverage.diagnose(**prepared)
    before = (prepared["output_dir"] / "queries.jsonl").read_bytes()
    with pytest.raises(ValueError, match="new"):
        coverage.diagnose(**prepared)
    assert (prepared["output_dir"] / "queries.jsonl").read_bytes() == before
    (prepared["output_dir"] / "summary.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="fingerprint"):
        coverage.load_diagnostics(prepared["output_dir"])


def test_interrupt_no_completion_marker(prepared, monkeypatch):
    original = corpus._publish
    def fail(path, content):
        if path.name == "summary.json": raise KeyboardInterrupt()
        original(path, content)
    monkeypatch.setattr(corpus, "_publish", fail)
    with pytest.raises(KeyboardInterrupt): coverage.diagnose(**prepared)
    assert not (prepared["output_dir"] / "manifest.json").exists()
    with pytest.raises(OSError): coverage.load_diagnostics(prepared["output_dir"])


def test_cli_help_and_controlled_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as result: coverage.main(["--help"])
    assert result.value.code == 0
    args = [part for key in ("train", "retrieval", "assembly", "discovery", "discovery-cache-dir", "output-dir")
        for part in ("--" + key, str(tmp_path / key))]
    with pytest.raises(SystemExit) as result: coverage.main(args)
    assert result.value.code == 2 and "Evidence coverage failed" in capsys.readouterr().err


@pytest.mark.parametrize("relation", sorted(coverage.bm25.QUERIES))
def test_all_relations_choose_the_documented_matching_policy(relation):
    numeric = relation in coverage.NUMERIC_RELATIONS
    assert matches(["5556"] if numeric else ["Synthetic Name"],
        "5,556 Synthetic Name", relation=relation)["covered"]


@pytest.mark.parametrize("objects", [[[]], ["flat"], [[None]], [[4]], [[""]], {}, None])
def test_strict_alias_structure(tmp_path, objects):
    train, sha = write_train(tmp_path, [{"SubjectEntity": "Subject", "Relation": "hasArea", "ObjectEntities": objects}])
    with pytest.raises(ValueError): coverage._gold(train, sha)


def test_primary_alias_metrics_and_ambiguity_inventory_without_occurrences():
    row = query([["Primary Name", "Other Name"], ["May"]], evidence("Other Name", "Other Name", "Other Name"))
    result = coverage.summarize([row])["overall"]
    assert result["primary"]["stages"]["raw"]["micro_mention_coverage"] == 0
    assert result["aliases"]["stages"]["raw"]["micro_mention_coverage"] == 0.5
    assert "common_word" in row["objects"][1]["alias_inventory"][0]["ambiguity_reasons"]
    numeric = coverage.match_objects([["invalid units", "5556"]], "hasArea", evidence("5,556"))[0]
    assert numeric["alias_inventory"][0]["unsupported_numeric_alias"]
    assert numeric["views"]["aliases"]["stages"]["raw"]["covered"]
    assert not numeric["views"]["primary"]["stages"]["raw"]["covered"]


def test_real_zero_passage_collection_preserves_raw_loss(environment):
    args = arguments(environment, environment["discover"]("v1", ("Alpha",)))
    environment["seed"]((1,))
    change_cached_pages(environment, lambda p: p["revisions"][0]["slots"]["main"].update(content="<ref>5556</ref>"), page_ids=(1,))
    assembly.assemble(**args)
    options = {"assembly_dir": args["output_dir"], **{k: v for k, v in args.items() if k != "output_dir"}}
    path = environment["root"] / "zero_retrieval.jsonl"
    retrieval.retrieve(**options, output_path=path)
    train, sha = write_train(environment["root"], [{"SubjectEntity": "Alpha", "Relation": "hasArea", "ObjectEntities": [["5556"]]}])
    output = environment["root"] / "zero_diagnostic"
    coverage.diagnose(**options, train_path=train, expected_train_sha256=sha, retrieval_path=path, output_dir=output)
    rows, _ = coverage.load_diagnostics(output)
    row = rows[0]
    assert row["raw_document_ids"] and row["availability"]["eligible_document_ids"] == []
    assert row["retrieval_status"] == "no_usable_evidence"
    states = row["objects"][0]["views"]["primary"]
    assert states["stages"]["raw"]["covered"] and not states["stages"]["processed"]["covered"]
    assert "raw_not_processed" in states["candidate_diagnostic_patterns"]
    assert row["preprocessing_diagnostics"][0]["events"][0]["kind"] == "reference"


def test_source_directory_cannot_be_output(prepared):
    with pytest.raises(ValueError, match="separate"):
        coverage.diagnose(**{**prepared, "output_dir": prepared["assembly_dir"] / "new_diagnostic"})
    assert not (prepared["assembly_dir"] / "new_diagnostic").exists()


def test_inputs_changing_before_publication_fail_closed(prepared, monkeypatch):
    original = retrieval.load_retrieval
    calls = 0
    def changed(*a, **kw):
        nonlocal calls
        rows, manifest = original(*a, **kw)
        calls += 1
        if calls == 2: prepared["train_path"].write_bytes(b"changed")
        return rows, manifest
    monkeypatch.setattr(retrieval, "load_retrieval", changed)
    with pytest.raises(ValueError, match="Inputs changed"):
        coverage.diagnose(**prepared)
    assert not prepared["output_dir"].exists()


def test_explicit_pilot_assertions_reject_synthetic_counts():
    with pytest.raises(ValueError, match="Pilot verification mismatch"):
        coverage._verify_pilot([], {}, [], [], 0, 0, "0" * 64)


def test_rehashed_wrong_summary_cannot_be_consumed(prepared):
    coverage.diagnose(**prepared)
    root = prepared["output_dir"]
    manifest = coverage._json_object((root / "manifest.json").read_bytes(), "test")
    data = b"{}\n"
    (root / "summary.json").write_bytes(data)
    manifest["outputs"]["summary.json"] = {"sha256": corpus._sha256(data), "bytes": len(data)}
    (root / "manifest.json").write_bytes(corpus._json_bytes(manifest))
    with pytest.raises(ValueError, match="summary"):
        coverage.load_diagnostics(root)


@pytest.mark.parametrize("target,text,reason", [
    ("15.4", "15.4 + 5", "numeric_expression_component"),
    ("5", "15.4 + 5", "numeric_expression_component"),
    ("5", "15.4 / 5", "numeric_expression_component"),
    ("5", "5 - 10", "numeric_expression_component"),
    ("15", "2026 - 15 - 01", "numeric_expression_component"),
    ("5", "5 e3", "numeric_expression_component"),
    ("5", "5 e - 3", "numeric_expression_component"),
    ("5", "5 x 10^3", "numeric_expression_component"),
    ("5", "5 × 10 ** 3", "numeric_expression_component"),
    ("15.4", "15.4 : 2", "numeric_expression_component"),
    ("5556", "https://example.org/?capacity=5556", "url_component"),
    ("15.4", "https://example.org/#15.4", "url_component"),
    ("5556", "//example.org/?capacity=5556", "url_component"),
    ("5556", "www.example.org/#5556", "url_component"),
    ("556", "5 556", "ambiguous_space_grouping"),
    ("5556", "ID5556", "embedded_numeric_token"),
])
def test_excluded_numeric_observations_are_preserved(target, text, reason):
    state = matches([target], text, relation="hasArea")
    assert not state["covered"] and state["excluded_observation"]
    assert state["witnesses"] and all(reason in w["exclusion_reasons"] for w in state["witnesses"])
    assert all(coverage.number(w["matched_text"]) == coverage.number(target) for w in state["witnesses"])


@pytest.mark.parametrize("target,text", [
    ("5556", "5,556, 7,500"), ("7500", "5,556, 7,500"), ("7500", "7,500, 35,000"),
    ("15.4", "15.4, 7500"), ("5556", "5,556. 7500 spectators were later recorded."),
    ("7500", "5,556. 7500 spectators were later recorded."),
    ("15.4", "Area:15.4 km²"), ("5556", "A 5,556-seat stadium."),
    ("15.4", "The area is 15.4 km² (5 towns)."), ("5556", "{{convert|5556|km2}}"),
    ("5556", "(5,556.)"), ("5556", "5556. Next is 5 / 10."),
    ("7500", "https://example.org/?bad=5556 7500 spectators"),
])
def test_valid_numeric_delimiters_and_prose_are_not_overexcluded(target, text):
    state = matches([target], text, relation="hasCapacity")
    assert state["covered"]
    assert any(not w["exclusion_reasons"] for w in state["witnesses"])


def test_numeric_excluded_metrics_and_full_context_provenance():
    source = evidence("15.4 + 5", "15.40 km²", "15.40 km²")
    row = query([["15.4"]], source, relation="hasArea")
    states = row["objects"][0]["views"]["primary"]["stages"]
    assert not states["raw"]["covered"] and states["raw"]["excluded_observation"]
    assert states["processed"]["covered"] and states["retrieved"]["covered"]
    metrics = coverage.summarize([row])["overall"]["primary"]
    assert metrics["stages"]["raw"]["excluded_witness_count"] == 1
    assert metrics["stages"]["raw"]["excluded_only_objects"] == 1
    witness = states["raw"]["witnesses"][0]
    assert witness["evidence_stage"] == "raw" and witness["revision_id"] == "101"
    assert witness["excerpt"][witness["start"]:witness["end"]] == "15.4"


@pytest.mark.parametrize("aliases", [["NYSE", "nyse"], ["NYSE", "Nyse"], ["nyse", "NYSE"],
    ["ＮＹＳＥ", "nyse"], ["ABCDE", "abcde"], ["LSE", "lse"]])
def test_ambiguity_is_unioned_by_normalized_alias_identity(aliases):
    obj = coverage.match_objects([aliases], "companyTradesAtStockExchange", evidence(aliases[0], aliases[0], aliases[0]))[0]
    assert obj["aliases"] == aliases and obj["primary_label_proxy"] == aliases[0]
    assert all("short_uppercase_code" in item["ambiguity_reasons"] for item in obj["alias_inventory"])
    for view in coverage.VIEWS:
        assert not obj["views"][view]["stages"]["raw"]["covered"]
        assert obj["views"][view]["stages"]["raw"]["ambiguous_observation"]


def test_full_name_remains_independent_of_ambiguous_equivalence_class():
    groups = [["NYSE", "nyse", "New York Stock Exchange"], ["Other Exchange", "Nyse"]]
    obj, other = coverage.match_objects(groups, "companyTradesAtStockExchange",
        evidence("NYSE and New York Stock Exchange"))
    assert obj["views"]["aliases"]["stages"]["raw"]["covered"]
    assert not obj["views"]["primary"]["stages"]["raw"]["covered"]
    assert "shared_by_gold_objects" in obj["alias_inventory"][0]["ambiguity_reasons"]
    assert not other["views"]["aliases"]["stages"]["raw"]["covered"]


@pytest.mark.parametrize("alias,text,starts", [("Bora Bora", "XBora Bora Bora", [6]),
    ("Alpha Alpha", "XAlpha Alpha Alpha Alpha", [7, 13]),
    ("Bora Bora", "Bora Bora Bora", [0, 5])])
def test_overlapping_lexical_occurrences_preserve_boundaries_and_offsets(alias, text, starts):
    state = matches([alias], text)
    assert state["covered"] and [w["start"] for w in state["witnesses"]] == starts
    assert len({(w["start"], w["end"]) for w in state["witnesses"]}) == len(starts)
    assert all(coverage.normalize(text)[w["start"]:w["end"]] == coverage.normalize(alias) for w in state["witnesses"])


@pytest.fixture
def remediated_artifact(environment, monkeypatch, request):
    args = arguments(environment, environment["discover"]("v1", ("Alpha", "Beta", "Missing")))
    environment["seed"]((1, 2))
    settings = getattr(request, "param", "Alpha area 5556 square kilometres and 15.4 km². Alpha 5556.\n== History ==\nAlpha area 5556.")
    content = settings["text"] if isinstance(settings, dict) else settings
    labels = settings.get("labels", [["5556"], ["15.4"]]) if isinstance(settings, dict) else [["5556"], ["15.4"]]
    change_cached_pages(environment, lambda p: p["revisions"][0]["slots"]["main"].update(
        content=content), page_ids=(1,))
    assembly.assemble(**args)
    options = {"assembly_dir": args["output_dir"], **{k: v for k, v in args.items() if k != "output_dir"}}
    path = environment["root"] / "retrieval.jsonl"
    retrieval.retrieve(**options, output_path=path)
    train, sha = write_train(environment["root"], [
        {"SubjectEntity": "Alpha", "Relation": "hasArea", "ObjectEntities": labels},
        {"SubjectEntity": "Beta", "Relation": "hasCapacity", "ObjectEntities": []},
        {"SubjectEntity": "Missing", "Relation": "awardWonBy", "ObjectEntities": []}])
    monkeypatch.setattr(collection, "_fetch", lambda *a, **k: pytest.fail("No network"))
    output = environment["root"] / "diagnostic"
    coverage.diagnose(**options, train_path=train, expected_train_sha256=sha, retrieval_path=path, output_dir=output)
    rows, manifest = coverage.load_diagnostics(output)
    return output, rows, manifest


@pytest.mark.parametrize("remediated_artifact", [
    "Alpha area 5556 + 2 and 15.4 / 5.",
    "Alpha area https://example.org/?area=5556 and 15.4 km².",
    "Alpha area https://example.org/" + "path/" * 30 + "?area=5556 . 15.4 km².",
], indirect=True)
def test_excluded_observations_survive_validated_artifact_roundtrip(remediated_artifact):
    root, rows, manifest = remediated_artifact
    state = rows[0]["objects"][0]["views"]["primary"]["stages"]["raw"]
    assert state["excluded_observation"] and not state["covered"]
    assert state["witnesses"] and all(w["exclusion_reasons"] for w in state["witnesses"])
    assert coverage.load_diagnostics(root) == (rows, manifest)


def rewrite_diagnostic(root, rows, manifest):
    """Rehash every dependent output, so rejection must go beyond checksums."""
    summary = coverage.summarize(rows)
    contents = {"queries.jsonl": b"".join(corpus._json_bytes(r) for r in rows),
        "summary.json": corpus._json_bytes(summary), "report.md": coverage._report(summary)}
    for name, data in contents.items():
        (root / name).write_bytes(data)
    manifest["outputs"] = {name: {"sha256": corpus._sha256(data), "bytes": len(data)} for name, data in contents.items()}
    (root / "manifest.json").write_bytes(corpus._json_bytes(manifest))


@pytest.mark.parametrize("damage", ["per_query_42", "object_count", "duplicate_identity", "covered_integer",
    "retrieved_no_witness", "retrieved_without_processed", "train_hash", "retrieval_manifest_hash",
    "input_bytes_bool", "input_bytes_negative", "input_bytes_float", "input_sha", "missing_input",
    "upstream_file", "upstream_policy", "cutoff", "unknown_manifest_field", "schema", "status",
    "implementation", "query_count_bool", "input_index_bool", "query_provenance", "object_index_bool",
    "empty_alias_group", "primary_proxy", "inventory", "missing_view", "missing_stage", "ambiguous_integer",
    "excluded_string", "witness_stage", "witness_alias", "witness_doc", "revision", "source_url", "page",
    "content_hash", "normalized_hash", "start_bool", "end", "excerpt_start", "excerpt", "numeric_value",
    "exclusion", "duplicate_witness", "witness_order", "score_bool", "score_zero", "rank_bool", "rank_large",
    "source_span", "section", "parent_hash", "raw_documents", "raw_status", "primary_without_alias_coverage",
    "visible_context", "availability_count", "missing_diagnostics"])
def test_reader_rejects_rehashed_contradictions(remediated_artifact, damage):
    root, rows, manifest = remediated_artifact
    row = rows[0]
    obj = row["objects"][0]
    states = obj["views"]["primary"]["stages"]
    w = states["retrieved"]["witnesses"][0]
    if damage == "per_query_42": row["mention_coverage"]["primary"]["stages"]["raw"]["micro_mention_coverage"] = 42
    elif damage == "object_count": row["gold_object_count"] += 1
    elif damage == "duplicate_identity": rows[1].update({k: row[k] for k in ("SubjectEntity", "Relation", "query_provenance")})
    elif damage == "covered_integer": states["raw"]["covered"] = 2
    elif damage == "retrieved_no_witness": states["retrieved"]["witnesses"] = []
    elif damage == "retrieved_without_processed": states["processed"] = coverage._stage_state([])
    elif damage == "train_hash": manifest["inputs"]["train_sha256"] = "not-a-hash"
    elif damage == "retrieval_manifest_hash": manifest["inputs"]["retrieval_manifest_sha256"] = "not-a-hash"
    elif damage.startswith("input_bytes_"): manifest["inputs"]["retrieval"]["bytes"] = {"input_bytes_bool": True, "input_bytes_negative": -1, "input_bytes_float": 1.0}[damage]
    elif damage == "input_sha": manifest["inputs"]["retrieval"]["sha256"] = "X" * 64
    elif damage == "missing_input": manifest["inputs"].pop("upstream")
    elif damage == "upstream_file": manifest["inputs"]["upstream"]["files"].pop("assembly/corpus.jsonl")
    elif damage == "upstream_policy": manifest["inputs"]["upstream"]["assembly_policy"] = "unknown"
    elif damage == "cutoff": manifest["inputs"]["upstream"]["historical_cutoff"] = None
    elif damage == "unknown_manifest_field": manifest["extra"] = 1
    elif damage == "schema": manifest["schema_version"] = "rag-evidence-coverage-v1"
    elif damage == "status": manifest["status"] = "incomplete"
    elif damage == "implementation": manifest["implementation_sha256"]["rag_evidence_coverage.py"] = "broken"
    elif damage == "query_count_bool": manifest["query_count"] = True
    elif damage == "input_index_bool": row["input_index"] = True
    elif damage == "query_provenance": row["query_provenance"]["query_sha256"] = "0" * 64
    elif damage == "object_index_bool": obj["object_index"] = True
    elif damage == "empty_alias_group": obj["aliases"] = []
    elif damage == "primary_proxy": obj["primary_label_proxy"] = "Other"
    elif damage == "inventory": obj["alias_inventory"][0]["numeric_value"] = "9999"
    elif damage == "missing_view": obj["views"].pop("aliases")
    elif damage == "missing_stage": states.pop("raw")
    elif damage == "ambiguous_integer": states["raw"]["ambiguous_observation"] = 0
    elif damage == "excluded_string": states["raw"]["excluded_observation"] = "false"
    elif damage == "witness_stage": w["evidence_stage"] = "raw"
    elif damage == "witness_alias": w["alias"] = "Wrong"
    elif damage == "witness_doc": w["doc_id"] = "doc-" + "0" * 64
    elif damage == "revision": w["revision_id"] = "999"
    elif damage == "source_url": w["source_url"] += "broken"
    elif damage == "page": w["page_id"] = 99
    elif damage == "content_hash": w["content_sha256"] = "0" * 64
    elif damage == "normalized_hash": w["normalized_text_sha256"] = "invalid"
    elif damage == "start_bool": w["start"] = True
    elif damage == "end": w["end"] += 1
    elif damage == "excerpt_start": w["excerpt_start"] += 1
    elif damage == "excerpt": w["excerpt"] = "unrelated"
    elif damage == "numeric_value": w["numeric_value"] = "5556.1"
    elif damage == "exclusion": w["exclusion_reasons"] = ["unknown"]
    elif damage == "duplicate_witness": states["retrieved"]["witnesses"].append(copy.deepcopy(w))
    elif damage == "witness_order": states["retrieved"]["witnesses"].reverse()
    elif damage == "score_bool": w["score"] = True
    elif damage == "score_zero": w["score"] = 0
    elif damage == "rank_bool": w["rank"] = True
    elif damage == "rank_large": w["rank"] = 999
    elif damage == "source_span": w["source_spans"][0]["start"] = True
    elif damage == "section": w["section_path"] = ["Fabricated heading"]
    elif damage == "parent_hash": w["parent_content_sha256"] = "0" * 64
    elif damage == "raw_documents": row["raw_document_ids"] = []
    elif damage == "raw_status": row["retrieval_status"] = "no_hits"
    elif damage == "primary_without_alias_coverage": obj["views"]["aliases"]["stages"]["retrieved"] = coverage._stage_state([])
    elif damage == "visible_context":
        # Same valid token, but clearly an identifier in the supplied context.
        w["excerpt"] = w["excerpt"][:w["start"]] + "X" + w["excerpt"][w["start"]:]
        w["start"] += 1
        w["end"] += 1
    elif damage == "availability_count": row["availability"]["eligible_passage_count"] = False
    else: row["preprocessing_diagnostics"] = []
    # Malformed structure cannot necessarily be summarized; retain the previous
    # summary in those cases, but still recompute its and the query file's hashes.
    try:
        rewrite_diagnostic(root, rows, manifest)
    except (KeyError, TypeError, IndexError):
        data = b"".join(corpus._json_bytes(r) for r in rows)
        (root / "queries.jsonl").write_bytes(data)
        manifest["outputs"]["queries.jsonl"] = {"sha256": corpus._sha256(data), "bytes": len(data)}
        (root / "manifest.json").write_bytes(corpus._json_bytes(manifest))
    with pytest.raises(ValueError):
        coverage.load_diagnostics(root)


@pytest.mark.parametrize("value", [42, -0.1, True, float("inf"), float("nan")])
def test_invalid_rehashed_summary_rates_are_rejected(remediated_artifact, value):
    root, rows, manifest = remediated_artifact
    summary = coverage.summarize(rows)
    summary["overall"]["primary"]["stages"]["raw"]["micro_mention_coverage"] = value
    data = (json.dumps(summary, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    (root / "summary.json").write_bytes(data)
    manifest["outputs"]["summary.json"] = {"sha256": corpus._sha256(data), "bytes": len(data)}
    (root / "manifest.json").write_bytes(corpus._json_bytes(manifest))
    with pytest.raises(ValueError): coverage.load_diagnostics(root)


def test_reader_consumes_each_verified_output_snapshot_once(remediated_artifact, monkeypatch):
    root, _, _ = remediated_artifact
    from pathlib import Path
    original = Path.read_bytes
    seen = []
    def read(path):
        if path.parent == root: seen.append(path.name)
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", read)
    coverage.load_diagnostics(root)
    assert sorted(seen) == sorted((*coverage.FILES, "manifest.json"))


@pytest.mark.parametrize("target,text,covered", [
    ("5556", "5,556, -7,500", True), ("-7500", "5,556, -7,500", True),
    ("5556", "5,556, +7,500", True), ("7500", "5,556, +7,500", True),
    ("5556", "5,556. -7500 was recorded.", True), ("-7500", "5,556. -7500 was recorded.", True),
    ("-15.4", "Area: -15.40 km²", True), ("15.4", "Area: +15.40 km²", True),
    ("5556", "5,556 - 7,500", False), ("-7500", "5,556 -7,500", False),
    ("5556", "5,556 + 7,500", False), ("7500", "5,556 +7,500", False),
    ("5556", "5,556 / 7,500", False), ("5556", "5,556 e3", False),
    ("5", "5. e3", False), ("5", "5. E + 3", False),
    ("5556", "55,56, -7,500", False), ("556", "5 556", False),
])
def test_signed_list_items_and_expression_atoms(target, text, covered):
    result = matches([target], text, relation="hasArea")
    assert result["covered"] is covered
    assert all(coverage.number(w["matched_text"]) == coverage.number(target) for w in result["witnesses"])


@pytest.mark.parametrize("remediated_artifact", [
    {"text": "Alpha https://example.org/" + "segment/" * 30 + "5556 7500 square kilometres.", "labels": [["7500"]]},
    {"text": "Alpha " + "1" * 160 + " / 5556 square kilometres.", "labels": [["5556"]]},
    {"text": "Alpha 5556 + " + "1" * 160 + " square kilometres.", "labels": [["5556"]]},
    {"text": "Alpha https://example.org/" + "segment/" * 30 + "?area=5556 end", "labels": [["5556"]]},
    {"text": "Alpha https://example.org/?area=5556&other=" + "x" * 150, "labels": [["5556"]]},
    {"text": "<ref>5556</ref>", "labels": [["5556"]]},
    {"text": "Alpha area 5556 km².", "labels": [["5556"]]},
], indirect=True)
def test_context_boundaries_publish_roundtrip_and_replay(remediated_artifact, environment):
    root, rows, manifest = remediated_artifact
    state = rows[0]["objects"][0]["views"]["primary"]["stages"]["raw"]
    w = state["witnesses"][0]
    assert (root / "manifest.json").exists()
    assert w["normalized_text_length"] >= w["excerpt_start"] + len(w["excerpt"])
    if w["alias"] == "7500":  # M5: full-source URL context must remain authoritative.
        assert state["covered"] and w["excerpt_start"] > 0 and not w["exclusion_reasons"]
    replay = root.with_name("context-replay")
    archive = dict(train_path=environment["root"] / "training" / "train.jsonl",
        expected_train_sha256=manifest["inputs"]["train_sha256"], retrieval_path=environment["root"] / "retrieval.jsonl",
        assembly_dir=environment["root"] / "assembled", discovery_path=environment["root"] / "discovery.jsonl",
        discovery_cache_dir=environment["discovery_cache"], store_dir=environment["root"] / "store",
        revision_cache_dir=environment["revision_cache"])
    coverage.diagnose(**archive, output_dir=replay)
    for name in (*coverage.FILES, "manifest.json"):
        assert (root / name).read_bytes() == (replay / name).read_bytes()
    assert coverage.load_diagnostics(replay) == (rows, manifest)


@pytest.mark.parametrize("text,left_complete,right_complete,required,optional", [
    ("<ref>7500</ref>", True, True, set(), set()),
    ("known words 7500 units known words", False, False, set(), set()),
    ("path/5556 7500 units", False, True, set(), {"ambiguous_space_grouping"}),
    ("path/?n=7500", False, True, set(), {"url_component"}),
    ("https://example.org/?n=7500", True, False, {"url_component"}, {"numeric_expression_component"}),
    ("5 + 7500 units", True, False, {"numeric_expression_component", "separated_sign"}, set()),
    ("5 + 7500", False, True, {"separated_sign"}, {"numeric_expression_component"}),
    ("7500 + 5", True, False, set(), {"numeric_expression_component"}),
    ("prefix 5 7500 units", False, False, {"ambiguous_space_grouping"}, set()),
    ("id7500 units", False, False, {"embedded_numeric_token"}, {"url_component"}),
])
def test_partial_context_proof_bounds(text, left_complete, right_complete, required, optional):
    start = text.index("7500")
    actual, possible = coverage._numeric_reason_bounds(text, start, start + 4,
        left_complete=left_complete, right_complete=right_complete)
    assert actual == required
    assert possible == required | optional


@pytest.mark.parametrize("reason", sorted(coverage.EXCLUSIONS))
@pytest.mark.parametrize("remediated_artifact", [
    {"text": "<ref>7500</ref>", "labels": [["7500"]]},
    {"text": "Alpha area 5556 square kilometres. " + "plain words " * 40, "labels": [["5556"]]},
], indirect=True)
def test_decisive_context_rejects_fabricated_exclusion_after_rehash(remediated_artifact, reason):
    root, rows, manifest = remediated_artifact
    row = rows[0]
    for view in coverage.VIEWS:
        data = row["objects"][0]["views"][view]
        state = data["stages"]["raw"]
        assert state["covered"] and not state["witnesses"][0]["exclusion_reasons"]
        state["witnesses"][0]["exclusion_reasons"] = [reason]
        data["stages"]["raw"] = coverage._stage_state(state["witnesses"])
        data["candidate_diagnostic_patterns"] = coverage._patterns(data["stages"])
    row["mention_coverage"] = {v: coverage._metrics([row], v) for v in coverage.VIEWS}
    rewrite_diagnostic(root, rows, manifest)
    with pytest.raises(ValueError, match="Numeric witness contradicts visible context"):
        coverage.load_diagnostics(root)


@pytest.mark.parametrize("remediated_artifact", [{
    "text": "Alpha https://example.org/" + "segment/" * 30 + "?area=5556 end", "labels": [["5556"]]
}], indirect=True)
def test_valid_exclusion_outside_excerpt_survives_rehashed_control(remediated_artifact):
    root, rows, manifest = remediated_artifact
    state = rows[0]["objects"][0]["views"]["primary"]["stages"]["raw"]
    w = state["witnesses"][0]
    assert not state["covered"] and w["exclusion_reasons"] == ["url_component"]
    assert w["excerpt_start"] > 0 and "https://" not in w["excerpt"]
    rewrite_diagnostic(root, rows, manifest)
    assert coverage.load_diagnostics(root) == (rows, manifest)


@pytest.mark.parametrize("reason", sorted(coverage.EXCLUSIONS))
def test_partial_but_decisive_context_rejects_fabricated_exclusions(reason):
    required, possible = coverage._numeric_reason_bounds("word barrier 7500 units barrier", 13, 17,
        left_complete=False, right_complete=False)
    assert not required and reason not in possible


@pytest.mark.parametrize("damage", ["overlap", "case", "length_bool", "length_short", "length_conflict", "v2"])
@pytest.mark.parametrize("remediated_artifact", [
    "Alpha area 5556 square kilometres. " + "plain words " * 50 + "15.4 km² and 5556."
], indirect=True)
def test_partial_excerpt_metadata_tampering_after_rehash(remediated_artifact, damage):
    root, rows, manifest = remediated_artifact
    w = rows[0]["objects"][0]["views"]["primary"]["stages"]["raw"]["witnesses"][0]
    assert w["excerpt_start"] == 0 and len(w["excerpt"]) < w["normalized_text_length"]
    if damage == "overlap": w["excerpt"] = "zlpha" + w["excerpt"][5:]
    elif damage == "case": w["excerpt"] = "ALPHA" + w["excerpt"][5:]
    elif damage == "length_bool": w["normalized_text_length"] = True
    elif damage == "length_short": w["normalized_text_length"] = w["end"] - 1
    elif damage == "length_conflict": w["normalized_text_length"] += 1
    else: manifest["schema_version"] = "rag-evidence-coverage-v2"
    rewrite_diagnostic(root, rows, manifest)
    with pytest.raises(ValueError):
        coverage.load_diagnostics(root)


@pytest.mark.parametrize("intervals,valid", [
    ([(0, "abcdef"), (2, "cdefgh"), (4, "ef")], True),
    ([(0, "abcdef"), (2, "zzefgh")], False),
    ([(0, "abc"), (3, "def"), (9, "xyz")], True),
    ([(0, "abcdefghij"), (1, "bc"), (4, "efghi")], True),
    ([(0, "abcdefghij"), (1, "bc"), (4, "wrong")], False),
    ([(2, "cdef"), (2, "cdef"), (2, "cdefgh")], True),
])
def test_overlap_intervals_without_all_pairs(intervals, valid):
    data = {("raw", "D"): set(intervals)}
    if valid:
        coverage._check_overlaps(data)
    else:
        with pytest.raises(ValueError, match="overlapping"):
            coverage._check_overlaps(data)


def test_excerpt_coordinates_separate_documents_and_raw_from_passages():
    coverage._check_overlaps({("raw", "D1"): {(0, "raw text")}, ("raw", "D2"): {(0, "other text")},
        ("passage", "P1"): {(0, "cleaned text")}, ("passage", "P2"): {(0, "other cleaned text")}})


@pytest.mark.parametrize("text", ["Café Straße", "İ  ΐ and ẖ", "가 fullwidth ａｌｐｈａ", "東京　مرحبا", "a\u0315\u0300 b"])
def test_normalized_unicode_substrings_allow_clipped_clusters(text):
    normalized = coverage.normalize(text)
    for low in range(len(normalized)):
        for high in range(low + 1, len(normalized) + 1):
            coverage._normalized_excerpt(normalized[low:high], left_complete=low == 0, right_complete=high == len(normalized))


@pytest.mark.parametrize("text", ["BETA", "ｂｅｔａ", "beta\u00a0area", "beta  area", "beta\narea"])
def test_observable_normalization_contradictions_are_rejected_even_when_clipped(text):
    with pytest.raises(ValueError, match="normalization"):
        coverage._normalized_excerpt(text, left_complete=False, right_complete=False)


def test_excerpt_reason_bounds_preserve_full_source_classifications():
    blocks = ["5556, -7500", "5556. +7500", "5556 + 7500", "5556 / 7500", "5556 e + 7500",
        "5556 7500", "1,23,456 + 7500", "https://example.org/" + "part/" * 30 + "5556 7500 units",
        "https://example.org/?n=5556&x=" + "a" * 150, "1" * 160 + " / 5556", "5556 + " + "1" * 160]
    for prefix in ("", "ordinary prose " * 20):
        for suffix in ("", " ordinary prose" * 20):
            for block in blocks:
                text = coverage.normalize(prefix + block + suffix)
                for start, end, _, reasons in coverage._numeric_observations(text):
                    low, high = max(0, start - 80), min(len(text), end + 80)
                    required, possible = coverage._numeric_reason_bounds(text[low:high], start - low, end - low,
                        left_complete=low == 0, right_complete=high == len(text))
                    assert required <= set(reasons) <= possible, (text, start, reasons, required, possible)
