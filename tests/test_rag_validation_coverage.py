"""Independent synthetic expectations; no real validation evidence or network."""

import copy
import io
import json
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import pytest

from llm_kbc import rag_validation_coverage as coverage
from llm_kbc import evidence_corpus as corpus, rag_context as context
from llm_kbc import rag_corpus_assembly as assembly, rag_retrieval as retrieval
from llm_kbc import wikipedia_collect as collection, wikipedia_preprocess as preprocessing
from test_rag_corpus_assembly import environment, arguments, change_cached_pages, write
from test_rag_context import configuration, loaded


SHA = "a" * 64


def unit(text, name="p1", kind="passage_body"):
    return coverage._unit(kind, text, {"doc_id": "doc-1", "page_id": 1, "revision_id": "101",
        "passage_id": name, "source_url": "https://example.org/1", "preprocessing_event_kinds": []})


def sources(*texts):
    if not texts:
        texts = ("",) * 5
    return {stage: [unit(text, stage)] for stage, text in zip(coverage.STAGES, texts, strict=True)}


def match(aliases, text, relation="awardWonBy", *, evidence=None, headings=()):
    return coverage.match_query({"SubjectEntity": "Synthetic", "Relation": relation, "ObjectEntities": aliases},
        SHA, evidence or sources(*([text] * 5)), headings)


@pytest.mark.parametrize("alias,text", [
    ("Caf\u00e9 Paris", "CAFE\u0301\n Paris"), ("Stra\u00dfe", "STRASSE"),
    ("Alpha", "\uff21\uff4c\uff50\uff48\uff41"), ("\u6771\u4eac\u5927\u5b66", "[\u6771\u4eac\u5927\u5b66]"),
    ("New York", "(New York)"), ("C\u00f4te-d\u2019Ivoire", "C\u00f4te-d\u2019Ivoire"),
])
def test_normalization_and_boundaries(alias, text):
    objects, witnesses = match([[alias]], text)
    assert objects[0]["policies"]["string_primary"]["pattern"] == "11111"
    witness = witnesses[0]
    normalized = coverage.lexical.normalize(text)
    assert normalized[witness["start"]:witness["end"]] == coverage.lexical.normalize(alias)
    assert witness["normalized_text_sha256"] == corpus._sha256(normalized.encode())


@pytest.mark.parametrize("alias,text", [("Paris", "Parisian"), ("Paris", "_Paris"), ("Paris", "Paris2"),
    ("Cafe", "Caf\u00e9"), ("Paris", "Paris\u0301"), ("New York", "New_York"),
    ("O'Brien", "OBrien"), ("\u6771\u4eac\u5927\u5b66", "\u6771\u4eac\u5927\u5b66\u6821")])
def test_no_fuzzy_or_substring_matching(alias, text):
    assert match([[alias]], text)[0][0]["policies"]["string_primary"]["pattern"] == "00000"


@pytest.mark.parametrize("aliases", [["May"], ["NYSE", "nyse"], ["UK"], ["reading"], ["nyse", "NYSE"]])
def test_ambiguous_normalized_equivalence_cannot_bypass(aliases):
    objects, witnesses = match([aliases], "May NYSE UK reading")
    state = objects[0]["policies"]["string_aliases"]["stages"][coverage.STAGES[0]]
    assert state["eligible"] and state["status"] == "ambiguous_only"
    assert all(w["ambiguity_reasons"] for w in witnesses)


def test_shared_aliases_original_indices_primary_and_duplicate_aliases():
    aliases = [["Original Name", "Shared Name", "Shared Name"], ["Other Name", "shared name"]]
    objects, witnesses = match(aliases, "Shared Name Original Name")
    assert objects[0]["policies"]["string_primary"]["pattern"] == "11111"
    assert objects[1]["policies"]["string_aliases"]["pattern"] == "00000"
    assert {w["alias_index"] for w in witnesses if w["gold_id"] == objects[0]["gold_id"]} == {0, 1, 2}
    assert objects[0]["aliases"] == aliases[0]
    assert objects[0]["evidence_object_index"] == 1 and objects[1]["gold_group_index"] == 1


def test_overlapping_mentions_and_all_occurrences_no_cross_units():
    objects, witnesses = match([["Alpha Alpha"]], "Alpha Alpha Alpha")
    assert [w["start"] for w in witnesses if coverage.STAGES[0] in w["stages"]] == [0, 6]
    split = sources(*(["unrelated"] * 5))
    split[coverage.STAGES[0]] = [unit("New"), unit("York", "p2")]
    assert match([["New York"]], "", evidence=split)[0][0]["policies"]["string_primary"]["pattern"] == "00000"


def test_primary_vs_any_alias_and_unsupported():
    objects, _ = match([["Original Name", "Different Name"], ["!!!"]], "Different Name")
    assert objects[0]["policies"]["string_primary"]["pattern"] == "00000"
    assert objects[0]["policies"]["string_aliases"]["pattern"] == "11111"
    assert objects[1]["alias_inventory"][0]["ineligibility_reason"] == "punctuation_only"
    assert objects[1]["policies"]["string_primary"]["pattern"] is None


@pytest.mark.parametrize("groups", [[[]], [[""]], [["  "]], [[None]], ["Alpha"], None])
def test_malformed_gold_rejected(groups):
    with pytest.raises(ValueError):
        match(groups, "Alpha")


@pytest.mark.parametrize("gold,text", [("1234.50", "1,234.50"), ("-100", "-100.00"), ("0", "-0.00"),
    ("+418", "418"), ("15.4", "15.4."), ("5556", "5,556 spectators"), ("418", "\uff14\uff11\uff18")])
def test_exact_numeric(gold, text):
    obj = match([[gold]], text, "hasArea")[0][0]
    assert obj["policies"]["numeric_exact_primary"]["pattern"] == "11111"


@pytest.mark.parametrize("gold,mention,expected", [
    ("100", "105", True), ("100", "105.0000000000000000000000000001", False),
    ("100", "95", True), ("-100", "-105", True), ("-100", "100", False),
    ("0", "0", True), ("0", "0.00000000000000000000000001", False),
    ("0.00000000000000000001", "0.0000000000000000000105", True),
    ("999999999999999999999999999999999999", "1049999999999999999999999999999999998.95", True),
])
def test_tolerance_independent_reference_and_low_decimal_precision(gold, mention, expected):
    reference = abs(Fraction(mention) - Fraction(gold)) <= abs(Fraction(gold)) / 20
    assert reference == expected
    with localcontext() as ctx:
        ctx.prec = 2
        assert coverage.numeric_match(Decimal(mention), Decimal(gold), tolerance=True) == reference


def test_numeric_policies_aliases_exclusions_and_distance():
    objects, witnesses = match([["100", "101"]], "105.5", "hasCapacity")
    obj = objects[0]["policies"]
    assert obj["numeric_exact_aliases"]["pattern"] == "00000"
    assert obj["numeric_tolerance_primary"]["pattern"] == "00000"
    assert obj["numeric_tolerance_aliases"]["pattern"] == "11111"
    assert all(w["absolute_distance_fraction"] == "9/2" for w in witnesses)


@pytest.mark.parametrize("text", ["1e3", "1 e 3", "12,34", "ID12", "12abc", "12/34", "12\u201334",
    "12 345", ".12", "\u221212", "- 12", "https://example.org/12", "12.3.4", "12+34", "12\u00d734"])
def test_rejected_numeric_fragments_not_repaired(text):
    assert match([["12"]], text, "hasArea")[0][0]["policies"]["numeric_tolerance_primary"]["pattern"] == "00000"


@pytest.mark.parametrize("alias", ["NaN", "Infinity", "1e3", "1,23", "12 km2", ".5"])
def test_unsupported_numeric_gold(alias):
    obj = match([[alias]], alias, "hasArea")[0][0]
    assert not obj["policies"]["numeric_exact_primary"]["eligible"]
    assert obj["alias_inventory"][0]["ineligibility_reason"] == "unsupported_numeric_grammar"


def test_heading_channel_and_literal_passage_body():
    objects, witnesses = match([["Heading Name"]], "nothing", headings=[unit("Heading Name", kind="raw_heading")])
    states = objects[0]["policies"]["string_primary"]["stages"]
    assert states["heading_title_observations"]["covered"]
    assert not any(states[s]["covered"] for s in coverage.STAGES)
    assert witnesses[0]["stages"] == ["heading_title_observations"]
    assert match([["Heading Name"]], "Heading Name")[0][0]["policies"]["string_primary"]["pattern"] == "11111"


def test_placeholder_flags_and_no_false_exact_origin():
    objects, witnesses = match([["unprocessed template"]], "[UNPROCESSED template]")
    assert all("literal_placeholder_marker_overlap" in w["origin_flags"] for w in witnesses)
    assert objects[0]["policies"]["string_primary"]["pattern"] == "11111"
    assert all(w["placeholder_origin"]["classification"] == "unresolved" for w in witnesses)
    assert all("placeholder_origin_unresolved" in w["origin_flags"] for w in witnesses)


def marker_evidence(source, *, chunk_words=200, overlap_words=0):
    doc = corpus.validate_document(dict(title="Unrelated title", text=source, source="encyclopedia",
        source_url="https://example.org/?oldid=101", revision_id="101", retrieved_at="2026-07-02T00:00:00Z", language="en"))
    metadata = {"page_id": 1, "revision_timestamp": "2026-06-01T00:00:00Z", "license": {},
                "attribution_history_url": "https://example.org/history"}
    passages, diagnostic = preprocessing.make_passages(doc, metadata, chunk_words=chunk_words, overlap_words=overlap_words,
        preprocessing_version=preprocessing.VERSION_V2)
    document = coverage._document_units([doc], {doc.doc_id: metadata},
        {"configuration": {"chunk_words": chunk_words, "overlap_words": overlap_words},
         "preprocessing_policy": preprocessing.VERSION_V2}, passages, [diagnostic])[doc.doc_id]
    units = [coverage._passage_unit(p, document) for p in passages]
    return {coverage.STAGES[0]: document["raw"], coverage.STAGES[1]: document["cleaned"],
            **{s: units for s in coverage.STAGES[2:]}}, diagnostic


@pytest.mark.parametrize("prefix", ["", "{{unsupported unrelated template}} "])
def test_exact_acme_literal_source_with_or_without_unrelated_event(prefix):
    body, diagnostic = marker_evidence(prefix + "The quoted sign reads [UNPROCESSED Acme Corporation].")
    assert bool(diagnostic["events"]) == bool(prefix)
    objects, witnesses = match([["Acme Corporation"]], "", evidence=body)
    assert objects[0]["policies"]["string_primary"]["pattern"] == "11111"
    assert all(w["placeholder_origin"]["classification"] == "literal_historical" for w in witnesses)
    assert all(not w["exclusion_reasons"] for w in witnesses)


@pytest.mark.parametrize("chunk_words", [1, 200])
def test_proven_generated_block_excluded_even_when_marker_is_split_across_passages(chunk_words):
    body, diagnostic = marker_evidence("{{unsupported}}", chunk_words=chunk_words)
    objects, witnesses = match([["template"]], "", evidence=body)
    assert objects[0]["policies"]["string_primary"]["pattern"] == "00000"
    generated = [w for w in witnesses if w.get("placeholder_origin", {}).get("classification") == "generated_preprocessing"]
    assert generated
    assert any(coverage.STAGES[4] in w["stages"] for w in generated)
    for witness in generated:
        assert witness["exclusion_reasons"] == ["proven_generated_placeholder"]
        proof = witness["placeholder_origin"]["source_blocks"][0]
        assert proof["event_sha256"] == corpus._sha256(corpus._json_bytes(diagnostic["events"][0]))
        assert proof["source_block"] == diagnostic["events"][0]["source_block"]


def test_identical_markers_with_literal_and_generated_origins_remain_distinct():
    body, _ = marker_evidence("[UNPROCESSED template] {{unsupported}} [UNPROCESSED template]")
    objects, witnesses = match([["unprocessed template"]], "", evidence=body)
    assert objects[0]["policies"]["string_primary"]["pattern"] == "11111"
    for stage in coverage.STAGES[1:]:
        local = [w for w in witnesses if stage in w["stages"]]
        assert len(local) == 3
        assert sorted(w["placeholder_origin"]["classification"] for w in local) == [
            "generated_preprocessing", "literal_historical", "literal_historical"]
        assert sum(not w["exclusion_reasons"] for w in local) == 2
    for before, after in zip(coverage.STAGES[2:], coverage.STAGES[3:]):
        assert {w["witness_id"] for w in witnesses if after in w["stages"]} <= {
            w["witness_id"] for w in witnesses if before in w["stages"]}


def test_nested_generated_marker_without_exact_block_origin_is_retained_and_annotated():
    body, diagnostic = marker_evidence("{{Infobox example|name={{unsupported}}}}")
    assert diagnostic["events"]
    objects, witnesses = match([["unprocessed template"]], "", evidence=body)
    assert objects[0]["policies"]["string_primary"]["pattern"] == "01111"
    assert all(w["placeholder_origin"]["classification"] == "unresolved" for w in witnesses)
    assert all(not w["exclusion_reasons"] for w in witnesses)


def test_numeric_literal_marker_and_summary_accounting():
    body, _ = marker_evidence("The plaque reads [UNPROCESSED 100].")
    objects, witnesses = match([["100"]], "", "hasArea", evidence=body)
    assert objects[0]["policies"]["numeric_exact_primary"]["pattern"] == "11111"
    assert objects[0]["policies"]["numeric_tolerance_primary"]["pattern"] == "11111"
    assert all(w["numeric_value"] == "100" and not w["exclusion_reasons"] for w in witnesses)
    query = {"query_id": objects[0]["query_id"], "Relation": "hasArea", "gold_cardinality": 1,
        "source_availability": {"status": "synthetic"},
        "stages": {s: {"availability": "verified_nonempty"} for s in coverage.STAGES}}
    summary = coverage.summarize([query], objects)["groups"]["overall"]["numeric_exact_primary"]
    assert all(s["cohort"]["covered"] == s["cohort"]["eligible"] == 1 for s in summary["stages"].values())


@pytest.mark.parametrize("relation,alias,source,pattern", [
    ("awardWonBy", "template", "{{Infobox sample|name={{unhandled}}}}", "01111"),
    ("hasArea", "100", "{{Infobox sample|note=[UNPROCESSED 100]}}", "11111")])
@pytest.mark.parametrize("chunk_words", [1, 2, 200])
def test_unresolved_marker_fragment_keeps_origin_and_coverage(relation, alias, source, pattern, chunk_words):
    body, _ = marker_evidence(source, chunk_words=chunk_words)
    objects, witnesses = match([[alias]], "", relation, evidence=body)
    policy = "numeric_exact_primary" if relation == "hasArea" else "string_primary"
    assert objects[0]["policies"][policy]["pattern"] == pattern
    processed = [w for w in witnesses if set(w["stages"]) & set(coverage.STAGES[1:])]
    assert processed and all(w["placeholder_origin"]["classification"] == "unresolved" for w in processed)
    assert all("placeholder_origin_unresolved" in w["origin_flags"] and not w["exclusion_reasons"] for w in processed)
    assert all("source_block" not in o for w in processed for o in w["placeholder_origin"]["source_blocks"])
    if chunk_words == 1:
        assert any("[unprocessed" not in w["excerpt"] and coverage.STAGES[2] in w["stages"] for w in processed)
    for before, after in zip(coverage.STAGES[2:], coverage.STAGES[3:]):
        assert {w["witness_id"] for w in witnesses if before in w["stages"]} == {
            w["witness_id"] for w in witnesses if after in w["stages"]}


@pytest.mark.parametrize("source,components,excluded", [
    ("[UNPROCESSED template] {{Infobox sample|name={{unhandled}}}}",
     ["literal_historical", "unresolved"], False),
    ("{{Infobox sample|name={{unhandled}}|note={{other}}}}", ["unresolved", "unresolved"], False),
    ("{{unsupported}} {{Infobox sample|name={{unhandled}}}}",
     ["generated_preprocessing", "unresolved"], True)])
def test_spanning_observation_preserves_each_origin_component(source, components, excluded):
    body, _ = marker_evidence(source)
    # Independently specified normalized substring across both markers.
    alias = ("template] note: [unprocessed template" if components == ["unresolved", "unresolved"]
             else "unprocessed template] infobox sample name: [unprocessed template")
    objects, witnesses = match([[alias]], "", evidence=body)
    assert witnesses
    assert objects[0]["policies"]["string_primary"]["pattern"] == ("00000" if excluded else "01111")
    for witness in witnesses:
        assert witness["placeholder_origin"]["classification"] == "unresolved"
        assert [o["classification"] for o in witness["placeholder_origin"]["source_blocks"]] == components
        assert witness["exclusion_reasons"] == (["proven_generated_placeholder"] if excluded else [])


@pytest.mark.parametrize("chunk_words", [1, 2, 200])
def test_repeated_markers_do_not_exchange_literal_generated_and_unresolved_proofs(chunk_words):
    body, _ = marker_evidence("[UNPROCESSED template] {{Infobox sample|name={{unhandled}}}} {{unsupported}}",
        chunk_words=chunk_words)
    objects, witnesses = match([["template"]], "", evidence=body)
    assert objects[0]["policies"]["string_primary"]["pattern"] == "11111"
    for stage in coverage.STAGES[1:]:
        local = [w for w in witnesses if stage in w["stages"]]
        assert sorted(w["placeholder_origin"]["classification"] for w in local) == [
            "generated_preprocessing", "literal_historical", "unresolved"]
        assert sum(bool(w["exclusion_reasons"]) for w in local) == 1


@pytest.mark.parametrize("prefix,suffix,expected", [("", "", "literal_historical"),
    ("{{Infobox sample|note=", "}}", "unresolved")])
@pytest.mark.parametrize("marker", ["[UNPROCESSED\u00a0Cafe\u0301\tName]", "\uff3b\uff35\uff2e\uff30\uff32\uff2f\uff23\uff25\uff33\uff33\uff25\uff24\u3000\uff23\uff41\uff46\uff45\u0301\u3000\uff2e\uff41\uff4d\uff45\uff3d"])
def test_normalized_unicode_whitespace_marker_intervals_survive_partial_windows(prefix, suffix, expected, marker):
    body, _ = marker_evidence(prefix + marker + suffix, chunk_words=2, overlap_words=1)
    objects, witnesses = match([["Caf\u00e9"]], "", evidence=body)
    assert objects[0]["policies"]["string_primary"]["pattern"] == "11111"
    assert witnesses
    for witness in witnesses:
        assert witness["placeholder_origin"]["classification"] == (
            "literal_historical" if coverage.STAGES[0] in witness["stages"] else expected)
        assert not witness["exclusion_reasons"]
        for origin in witness["placeholder_origin"]["source_blocks"]:
            assert 0 <= origin["start"] < origin["end"] <= witness["normalized_text_length"]


def test_uncertain_cross_block_and_unaligned_projection_do_not_invent_source_mapping():
    source = "[UNPROCESSED template]"
    section = {"text": source, "parts": [(source[:10], {"start": 0, "end": 10}),
        (source[10:], {"start": 10, "end": len(source)})]}
    assert coverage._marker_origins(section, source, {}) == [
        {"start": 0, "end": len(source), "classification": "unresolved"}]
    body, _ = marker_evidence("{{Infobox sample|note=[UNPROCESSED 100]}}", chunk_words=1)
    cleaned = body[coverage.STAGES[1]][0]
    passage = {"section_index": 0, "word_start": 0, "word_end": 1, "text": "100]", "passage_id": "synthetic",
        "section_path": [], "source_spans": [], "alignment": "enclosing-source-blocks"}
    # Simulate unavailable normalized alignment explicitly, never a native text repair.
    document = {"base": {}, "cleaned": [cleaned], "preprocessing_event_kinds": [],
        "placeholder_sections": {0: {"normalized": "incompatible", "words": list(coverage.re.finditer(r"\S+", cleaned["text"]))}}}
    result = coverage._passage_unit(passage, document)
    assert result["text"] == "100]"
    assert result["placeholder_origins"] == [{"start": 0, "end": 4, "classification": "unresolved",
        "projection": "unverified-normalized-section-window"}]


def test_nonmonotonic_and_subset_invariant():
    assert match([["Visible Name"]], "", evidence=sources("[[target|Visible_Name]]", "Visible Name", "Visible Name", "Visible Name", ""))[
        0][0]["policies"]["string_primary"]["pattern"] == "01110"
    for texts in [("", "", "", "Visible Name", ""), ("", "", "Visible Name", "", "Visible Name")]:
        with pytest.raises(coverage.CoverageError, match="subset"):
            match([["Visible Name"]], "", evidence=sources(*texts))


def test_witness_deduplication_determinism_and_no_mutation():
    shared = unit("Alpha Alpha Alpha")
    evidence = {s: [shared] for s in coverage.STAGES}
    old = copy.deepcopy(evidence)
    first = match([["Alpha"]], "", evidence=evidence)
    assert first == match([["Alpha"]], "", evidence=evidence)
    assert len(first[1]) == 3
    assert all(w["stages"] == list(coverage.STAGES) for w in first[1])
    assert evidence == old


def _archive(path, gold, models, gold_sha):
    rows = []
    for model in models:
        for i, label in enumerate(gold, 1):
            # Outcomes are deliberately irrelevant and never inspected by coverage.
            rows.append({"model_id": model, "input_index": i, "query_id": coverage._query_id(gold_sha, label),
                "SubjectEntity": label["SubjectEntity"], "Relation": label["Relation"],
                "gold": coverage._groups(gold_sha, label), "predictions": "NOT A MATCHING INPUT"})
    objects = b"".join(corpus._json_bytes(r) for r in rows)
    payload = {"analysis/objects.jsonl": objects, "analysis/numerical.jsonl": b"", "analysis/summary.json": b"{}\n"}
    manifest = {"schema_version": coverage.identities.VERSION, "status": "complete", "scope": "retrospective_validation_only",
        "identity_schema": coverage.identities.IDENTITY_VERSION,
        "historical_inference_source_commit": coverage.parent._git("rev-parse", "HEAD").decode().strip(),
        "packing_identity_sha256": "synthetic placeholder set below", "inputs": {"gold": {"sha256": gold_sha}},
        "historical_working_tree_dirty": {model: True for model in models},
        "record_counts": {"objects": len(rows)}, "model_order": models,
        "outputs": {name: coverage.parent._fingerprint(payload["analysis/" + name]) for name in coverage.identities.FILES}}
    payload["analysis/manifest.json"] = corpus._json_bytes(manifest)
    for name in ("SOURCE_GIT_REVISION.txt", "analysis_code_fingerprints.json", "provenance.json", "verification.json"):
        payload[name] = b"synthetic snapshot\n"
    for name in ("src/llm_kbc/rag_object_diagnostics.py", "tests/test_rag_object_diagnostics.py", "docs/rag_object_diagnostics.md"):
        payload["source_snapshot/" + name] = (coverage.PACKAGE.parents[1] / name).read_bytes()
    _write_archive(path, payload)
    return corpus._sha256(objects)


def _write_archive(path, payload):
    payload = {k: v for k, v in payload.items() if k != "SHA256SUMS"}
    payload["SHA256SUMS"] = "".join(f"{corpus._sha256(b)}  {n}\n" for n, b in sorted(payload.items())).encode()
    with tarfile.open(path, "w:gz") as archive:
        for name, data in sorted(payload.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def _refresh_inventory(inputs):
    paths = []
    for directory in (inputs.assembly_dir, inputs.store_dir, inputs.revision_cache_dir):
        paths.extend(p for p in directory.rglob("*") if p.is_file())
    root = inputs.checksum_root
    inputs.frozen_checksums.write_text("".join(f"{corpus._sha256(p.read_bytes())}  {p.relative_to(root).as_posix()}\n"
        for p in sorted(paths)), encoding="utf-8", newline="\n")
    return len(paths)


def _profile(inputs, objects_sha):
    entries = _refresh_inventory(inputs)
    paths = coverage._paths(inputs)
    return coverage.Profile(pins=tuple(sorted((name, corpus._sha256(paths[name].read_bytes())) for name in coverage.PINS)),
        historical_commit=coverage.parent._git("rev-parse", "HEAD").decode().strip(),
        packing_identity=json.loads(Path(str(inputs.contexts) + ".manifest.json").read_bytes())["packing_identity_sha256"],
        objects_sha256=objects_sha, query_count=3, inventory_entries=entries)


@pytest.fixture
def chain(environment, configuration, loaded, monkeypatch, request):
    env = environment
    if getattr(request, "param", "v1") == "v2":
        identity_path = write(env["root"] / "v2-identities.jsonl", [dict(SubjectEntity=s, Relation=r)
            for s, r in zip(("Alpha", "Beta", "Missing"), ("hasArea", "hasCapacity", "awardWonBy"))])
        discovered = env["root"] / "discovery_v2.jsonl"
        assembly.discovery_v2.discover(identities_path=identity_path, output_path=discovered,
            cache_dir=env["discovery_cache"], input_format="lm-kbc-2026", allow_network=True,
            user_agent="SyntheticCoverage/1.0 (https://example.org/contact)")
    else:
        discovered = env["discover"]("v1", ("Alpha", "Beta", "Missing"))
    args = arguments(env, discovered)
    env["seed"]((1, 2))
    marker_window = getattr(request, "param", "v1") == "marker-window"
    source = ("Alpha total area " + "filler " * 153 + "{{Infobox sample|note=[UNPROCESSED 100]}} " + "tail " * 100
              if marker_window else "Alpha total area is 100.\n== Heading Name ==\nA [[Target|Visible Name]] is recorded.\n")
    change_cached_pages(env, lambda p: p["revisions"][0]["slots"]["main"].update(content=source), page_ids=(1,))
    # A successfully collected zero-passage historical document remains visible.
    change_cached_pages(env, lambda p: p["revisions"][0]["slots"]["main"].update(content="<ref>citation only</ref>"), page_ids=(2,))
    assembly.assemble(**args, preprocessing_version=preprocessing.VERSION_V2,
        **({"chunk_words": 200, "overlap_words": 40} if marker_window else {}))
    options = dict(assembly_dir=args["output_dir"], **{k: v for k, v in args.items() if k != "output_dir"})
    ranked = env["root"] / "retrieval.jsonl"
    retrieval.retrieve(**options, output_path=ranked)
    packed = env["root"] / "contexts.jsonl"
    context.pack_contexts(retrieval_path=ranked, output_path=packed, configuration=configuration, **options)
    gold_rows = [dict(SubjectEntity="Alpha", Relation="hasArea", ObjectEntities=[["100"]]),
        dict(SubjectEntity="Beta", Relation="hasCapacity", ObjectEntities=[]),
        dict(SubjectEntity="Missing", Relation="awardWonBy", ObjectEntities=[["Visible Name"], ["!!!"]])]
    gold = write(env["root"] / "val.jsonl", gold_rows)
    projection = write(env["root"] / "identities.jsonl", [{k: r[k] for k in ("SubjectEntity", "Relation")} for r in gold_rows])
    identity_manifest = env["root"] / "identities.manifest.json"
    identity_manifest.write_bytes(corpus._json_bytes({"record_count": 3, "sha256": corpus._sha256(projection.read_bytes())}))
    config = env["root"] / "config.json"
    config.write_bytes(corpus._json_bytes(configuration))
    archive = env["root"] / "objects.tar.gz"
    objects_sha = _archive(archive, gold_rows, [p["model"] for p in configuration["models"]], corpus._sha256(gold.read_bytes()))
    payload = coverage.parent._archive(archive.read_bytes(), "synthetic snapshot")
    object_manifest = json.loads(payload["analysis/manifest.json"])
    object_manifest["packing_identity_sha256"] = json.loads(Path(str(packed) + ".manifest.json").read_bytes())["packing_identity_sha256"]
    payload["analysis/manifest.json"] = corpus._json_bytes(object_manifest)
    _write_archive(archive, payload)
    checksum = env["root"] / "objects.tar.gz.sha256"
    checksum.write_text(f"{corpus._sha256(archive.read_bytes())}  {archive.name}\n", encoding="utf-8")
    inputs = coverage.Inputs(gold, projection, identity_manifest, args["discovery_path"], args["discovery_cache_dir"],
        args["output_dir"], args["store_dir"], args["revision_cache_dir"], env["root"] / "SHA256SUMS",
        ranked, packed, config, archive, checksum, checksum_root=env["root"])
    profile = _profile(inputs, objects_sha)
    monkeypatch.setattr(collection, "_fetch", lambda *a, **k: pytest.fail("Network forbidden"))
    monkeypatch.setattr(context, "load_tokenizers", lambda *a, **k: pytest.fail("Native tokenizer replay forbidden"))
    return inputs, profile, env["root"] / "diagnostic"


def read_output(output, name):
    return [json.loads(line) for line in (output / name).read_bytes().splitlines()]


@pytest.mark.parametrize("chain", ["marker-window"], indirect=True)
def test_native_200_40_origin_projection_semantic_verification_and_rehashed_tampering(chain):
    inputs, profile, output = chain
    manifest = coverage.analyze(inputs, output, profile=profile)
    assert coverage.verify(inputs, output, profile=profile) == manifest
    witnesses = read_output(output, "witnesses.jsonl")
    targets = [w for w in witnesses if w["matched_text"] == "100" and coverage.STAGES[2] in w["stages"]]
    assert len(targets) == 4  # Two windows, each with exact and tolerance observations.
    assert any("[unprocessed" not in w["excerpt"] for w in targets)
    assert any(coverage.STAGES[4] in w["stages"] for w in targets)
    for witness in targets:
        assert witness["placeholder_origin"]["classification"] == "unresolved"
        assert witness["placeholder_origin"]["source_blocks"]
        assert "placeholder_origin_unresolved" in witness["origin_flags"]
        assert not witness["exclusion_reasons"]
    for before, after in zip(coverage.STAGES[2:], coverage.STAGES[3:]):
        assert {w["witness_id"] for w in targets if after in w["stages"]} <= {
            w["witness_id"] for w in targets if before in w["stages"]}
    objects = read_output(output, "objects.jsonl")
    assert objects[0]["policies"]["numeric_exact_primary"]["pattern"] == "11111"
    assert objects[0]["policies"]["numeric_tolerance_primary"]["pattern"] == "11111"
    original = {name: (output / name).read_bytes() for name in (*coverage.FILES, "manifest.json")}
    replay = output.with_name("marker-replay")
    coverage.analyze(inputs, replay, profile=profile)
    assert {p.name: p.read_bytes() for p in replay.iterdir()} == original
    for mutation in ("drop_origin", "literal", "drop_flag", "invent_source", "shift_interval"):
        rows = copy.deepcopy(witnesses)
        witness = next(w for w in rows if w["witness_id"] == targets[0]["witness_id"])
        old_id = witness.pop("witness_id")
        if mutation == "drop_origin":
            witness.pop("placeholder_origin")
        elif mutation == "literal":
            witness["placeholder_origin"]["classification"] = "literal_historical"
        elif mutation == "drop_flag":
            witness["origin_flags"].remove("placeholder_origin_unresolved")
        elif mutation == "invent_source":
            witness["placeholder_origin"]["source_blocks"][0]["source_block"] = {"start": 0, "end": 1}
        else:
            witness["placeholder_origin"]["source_blocks"][0]["start"] += 1
        # Rehash the observation identity and every dependent reference/hash.
        identity = {k: v for k, v in witness.items() if k not in {"stages", "stage_positions"}}
        witness["witness_id"] = "witness-" + coverage._digest(identity)
        for name in coverage.FILES:
            content = (b"".join(corpus._json_bytes(r) for r in rows) if name == "witnesses.jsonl" else original[name])
            (output / name).write_bytes(content.replace(old_id.encode(), witness["witness_id"].encode()))
        changed = copy.deepcopy(manifest)
        changed["outputs"] = {name: coverage.parent._fingerprint((output / name).read_bytes()) for name in coverage.FILES}
        (output / "manifest.json").write_bytes(corpus._json_bytes(changed))
        with pytest.raises(coverage.CoverageError, match="contradiction"):
            coverage.verify(inputs, output, profile=profile)
    for name, data in original.items():
        (output / name).write_bytes(data)
    assert coverage.verify(inputs, output, profile=profile) == manifest


@pytest.mark.parametrize("chain", ["v1", "v2"], indirect=True)
def test_native_chain_complete_replay_zero_passages_and_no_gold_backflow(chain):
    inputs, profile, output = chain
    protected = {p: p.read_bytes() for p in inputs.checksum_root.rglob("*") if p.is_file()}
    manifest = coverage.analyze(inputs, output, profile=profile)
    assert coverage.verify(inputs, output, profile=profile) == manifest
    queries, objects = read_output(output, "queries.jsonl"), read_output(output, "objects.jsonl")
    assert len(queries) == 3 and len(objects) == 3  # NOT four-model replication.
    assert queries[1]["gold_cardinality"] == 0
    assert queries[1]["source_availability"]["article_outcomes"][0]["outcome"] == "zero_passages"
    assert queries[1]["stages"][coverage.STAGES[0]]["availability"] == "verified_nonempty"
    assert queries[1]["stages"][coverage.STAGES[1]]["availability"] == "verified_empty"
    assert queries[2]["source_availability"]["status"] == "unresolved_discovery"
    assert all(queries[2]["stages"][s]["availability"] == "verified_empty" for s in coverage.STAGES)
    assert objects[0]["policies"]["numeric_exact_primary"]["pattern"] == "11111"
    assert manifest["verification"]["native_tokenizers_replayed"] is False
    assert manifest["object_binding"]["verified_model_query_instances"] == 12
    replay = output.with_name("replay")
    assert coverage.analyze(inputs, replay, profile=profile) == manifest
    assert all((output / n).read_bytes() == (replay / n).read_bytes() for n in (*coverage.FILES, "manifest.json"))
    assert all(p.read_bytes() == data for p, data in protected.items())


def test_native_document_headings_reconstruction_and_cleaned_offsets(chain):
    inputs, profile, _ = chain
    contents, _ = coverage._build(inputs, profile)
    query = json.loads(contents["queries.jsonl"].splitlines()[0])
    raw = query["stages"][coverage.STAGES[0]]["units"]
    assert len(raw) == 2 and raw[0]["raw_span"]["end"] < raw[1]["raw_span"]["start"]
    assert any(h["kind"] == "raw_heading" for h in query["heading_title_units"])
    cleaned = query["stages"][coverage.STAGES[1]]["units"]
    assert all(u["alignment"].startswith("enclosing") and "raw_span" not in u for u in cleaned)


def test_independent_chunk_boundary_loss_and_markup_gain():
    doc = corpus.validate_document(dict(title="Unrelated title", text="intro New York end", source="encyclopedia",
        source_url="https://example.org/?oldid=101", revision_id="101", retrieved_at="2026-07-02T00:00:00Z", language="en"))
    metadata = {"page_id": 1, "revision_timestamp": "2026-06-01T00:00:00Z", "license": {}, "attribution_history_url": "https://example.org/history"}
    passages, diagnostic = preprocessing.make_passages(doc, metadata, chunk_words=2, overlap_words=0,
        preprocessing_version=preprocessing.VERSION_V2)
    assert [p["text"] for p in passages] == ["intro New", "York end"]
    document = coverage._document_units([doc], {doc.doc_id: metadata},
        {"configuration": {"chunk_words": 2, "overlap_words": 0}, "preprocessing_policy": preprocessing.VERSION_V2}, passages, [diagnostic])[doc.doc_id]
    evidence = {coverage.STAGES[0]: document["raw"], coverage.STAGES[1]: document["cleaned"],
        coverage.STAGES[2]: [coverage._passage_unit(p, document) for p in passages], coverage.STAGES[3]: [], coverage.STAGES[4]: []}
    assert match([["New York"]], "", evidence=evidence)[0][0]["policies"]["string_primary"]["pattern"] == "11000"


def test_native_retained_text_membership_and_rank_witnesses(chain):
    inputs, profile, _ = chain
    contents, _ = coverage._build(inputs, profile)
    observations = [json.loads(line) for line in contents["witnesses.jsonl"].splitlines()]
    assert any(w["stage_positions"].get(coverage.STAGES[3], {}).get("rank") == 1 for w in observations)
    assert any(w["stage_positions"].get(coverage.STAGES[4], {}).get("packed_position") == 1 for w in observations)


@pytest.mark.parametrize("field", ["historical_inference_source_commit", "packing_identity_sha256", "identity_schema"])
def test_rehashed_archived_provenance_contradictions(chain, field):
    inputs, profile, output = chain
    payload = coverage.parent._archive(inputs.object_archive.read_bytes(), "synthetic")
    manifest = json.loads(payload["analysis/manifest.json"])
    manifest[field] = "contradictory provenance"
    payload["analysis/manifest.json"] = corpus._json_bytes(manifest)
    _write_archive(inputs.object_archive, payload)
    inputs.object_checksum.write_text(f"{corpus._sha256(inputs.object_archive.read_bytes())}  {inputs.object_archive.name}\n", encoding="utf-8")
    updated = _profile(inputs, profile.objects_sha256)
    with pytest.raises(coverage.CoverageError, match="provenance contradiction"):
        coverage.analyze(inputs, output, profile=updated)
    assert not output.exists()


def test_inventory_omission_rehashed_is_not_file_presence_validation(chain):
    inputs, profile, output = chain
    lines = inputs.frozen_checksums.read_text(encoding="utf-8").splitlines()
    inputs.frozen_checksums.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    pins = dict(profile.pins)
    pins["frozen_checksums"] = corpus._sha256(inputs.frozen_checksums.read_bytes())
    changed = replace(profile, pins=tuple(sorted(pins.items())), inventory_entries=len(lines) - 1)
    with pytest.raises(coverage.CoverageError, match="missing from frozen"):
        coverage.analyze(inputs, output, profile=changed)


@pytest.mark.parametrize("line", ["malformed", "a" * 64 + "  ../outside", "a" * 64 + "  /absolute"])
def test_invalid_inventory_paths_and_syntax(chain, line):
    inputs, profile, _ = chain
    inputs.frozen_checksums.write_text(line + "\n", encoding="utf-8")
    with pytest.raises((ValueError, coverage.CoverageError)):
        coverage._inventory(inputs, replace(profile, inventory_entries=1))


def test_no_overwrite_unsafe_output_and_missing_files(chain, monkeypatch):
    inputs, profile, output = chain
    with pytest.raises(coverage.CoverageError, match="overlaps"):
        coverage.analyze(inputs, inputs.store_dir / "diagnostic", profile=profile)
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_bytes(b"keep")
    with pytest.raises(coverage.CoverageError, match="fresh"):
        coverage.analyze(inputs, output, profile=profile)
    assert marker.read_bytes() == b"keep"
    inputs.retrieval.unlink()
    with pytest.raises(coverage.CoverageError, match="Missing"):
        coverage.analyze(inputs, output.with_name("new"), profile=profile)


def test_publication_detects_corruption_before_completion(chain, monkeypatch):
    inputs, profile, output = chain
    original = corpus._publish
    def corrupted(path, data):
        original(path, b"corrupt" if path.name == "queries.jsonl" else data)
    monkeypatch.setattr(corpus, "_publish", corrupted)
    with pytest.raises(coverage.CoverageError, match="before completion"):
        coverage.analyze(inputs, output, profile=profile)
    assert not (output / "manifest.json").exists()


def consumed_cache(inputs):
    row = json.loads(inputs.discovery.read_bytes().splitlines()[0])
    return inputs.discovery_cache_dir / (row["api_responses"][0]["cache"]["key"] + ".json")


@pytest.mark.parametrize("phase", ["matching", "publication"])
@pytest.mark.parametrize("artifact", ["gold", "validation_identities", "identity_manifest", "discovery", "discovery_cache",
    "assembly", "article_store", "revision_cache", "frozen_checksums", "retrieval", "contexts", "context_config",
    "object_archive", "object_checksum"])
def test_persistent_upstream_mutations_block_completed_publication(chain, monkeypatch, phase, artifact):
    inputs, profile, output = chain
    extras = {"discovery_cache": consumed_cache(inputs), "assembly": inputs.assembly_dir / "articles.jsonl",
        "article_store": next(p for p in inputs.store_dir.rglob("*") if p.is_file()),
        "revision_cache": next(p for p in inputs.revision_cache_dir.rglob("*") if p.is_file())}
    path = extras[artifact] if artifact in extras else getattr(inputs, artifact)
    changed = False
    def mutate():
        nonlocal changed
        if not changed:
            path.write_bytes(path.read_bytes() + b"\n")
            changed = True
    if phase == "matching":
        original = coverage.match_query
        def matching(*args, **kwargs):
            mutate()
            return original(*args, **kwargs)
        monkeypatch.setattr(coverage, "match_query", matching)
    else:
        original = corpus._publish
        def publish(path, data):
            result = original(path, data)
            if path.name == "queries.jsonl":
                mutate()
            return result
        monkeypatch.setattr(corpus, "_publish", publish)
    with pytest.raises(coverage.CoverageError):
        coverage.analyze(inputs, output, profile=profile)
    assert changed and not (output / "manifest.json").exists()
    with pytest.raises(coverage.CoverageError):
        coverage.verify(inputs, output, profile=profile)


@pytest.mark.parametrize("phase", ["before", "matching", "publication"])
@pytest.mark.parametrize("damage", ["missing", "replaced", "rehashed_envelope"])
def test_consumed_cache_missing_replacement_and_rehash_cannot_bypass_binding(chain, monkeypatch, phase, damage):
    inputs, profile, output = chain
    path = consumed_cache(inputs)
    def mutate():
        if damage == "missing":
            path.unlink()
        elif damage == "replaced":
            replacement = path.with_suffix(".replacement")
            replacement.write_bytes(b"corrupt replacement")
            replacement.replace(path)
        else:
            envelope = json.loads(path.read_bytes())
            envelope["response_body"] += "\n"
            envelope["response_sha256"] = corpus._sha256(envelope["response_body"].encode())
            path.write_bytes(corpus._json_bytes(envelope))
    if phase == "before":
        mutate()
    elif phase == "matching":
        original = coverage.match_query
        def matching(*args, **kwargs):
            result = original(*args, **kwargs)
            if path.exists():
                mutate()
            return result
        monkeypatch.setattr(coverage, "match_query", matching)
    else:
        original = corpus._publish
        def publish(target, data):
            result = original(target, data)
            if target.name == "queries.jsonl":
                mutate()
            return result
        monkeypatch.setattr(corpus, "_publish", publish)
    with pytest.raises(coverage.CoverageError):
        coverage.analyze(inputs, output, profile=profile)
    assert not (output / "manifest.json").exists()


def test_rehashed_discovery_and_cache_cannot_replace_independently_pinned_discovery(chain):
    inputs, profile, output = chain
    path = consumed_cache(inputs)
    path.write_bytes(path.read_bytes() + b"\n")
    rows = [json.loads(line) for line in inputs.discovery.read_bytes().splitlines()]
    for row in rows:
        for reference in row["api_responses"]:
            if reference["cache"]["key"] == path.stem:
                reference["cache"]["sha256"] = corpus._sha256(path.read_bytes())
    inputs.discovery.write_bytes(b"".join(corpus._json_bytes(r) for r in rows))
    manifest_path = Path(str(inputs.discovery) + ".manifest.json")
    manifest = json.loads(manifest_path.read_bytes())
    manifest["output_sha256"] = corpus._sha256(inputs.discovery.read_bytes())
    manifest_path.write_bytes(corpus._json_bytes(manifest))
    with pytest.raises(coverage.CoverageError, match="Pinned fingerprint"):
        coverage.analyze(inputs, output, profile=profile)
    assert not output.exists()


def test_checkpoint_hashes_each_distinct_file_once_but_never_reuses_previous_checkpoint(chain, monkeypatch):
    inputs, profile, _ = chain
    counts = {}
    original = coverage._fingerprint
    def fingerprint(path):
        path = path.resolve()
        counts[path] = counts.get(path, 0) + 1
        return original(path)
    monkeypatch.setattr(coverage, "_fingerprint", fingerprint)
    first = coverage._snapshot(inputs, profile)
    assert counts and set(counts.values()) == {1}
    assert first["discovery_cache"] == {p.name: original(p) for p in inputs.discovery_cache_dir.glob("*.json")}
    assert coverage._snapshot(inputs, profile) == first
    assert set(counts.values()) == {2}


def test_source_fingerprint_change_during_publication_prevents_completion(chain, monkeypatch):
    inputs, profile, output = chain
    original_publish, original_code = corpus._publish, coverage._code
    changed = False
    def publish(path, data):
        nonlocal changed
        result = original_publish(path, data)
        changed |= path.name == "queries.jsonl"
        return result
    def code():
        result = original_code()
        if changed:
            result["rag_validation_coverage.py"] = "0" * 64
        return result
    monkeypatch.setattr(corpus, "_publish", publish)
    monkeypatch.setattr(coverage, "_code", code)
    with pytest.raises(coverage.CoverageError, match="bindings changed"):
        coverage.analyze(inputs, output, profile=profile)
    assert not (output / "manifest.json").exists()


def test_pilot_validates_complete_chain_and_keeps_original_order(chain):
    inputs, profile, output = chain
    selection = write(output.parent / "pilot.jsonl", [dict(SubjectEntity="Missing", Relation="awardWonBy"), dict(SubjectEntity="Alpha", Relation="hasArea")])
    pilot = replace(inputs, pilot_identities=selection)
    manifest = coverage.analyze(pilot, output, profile=profile)
    assert manifest["scope"] == "pilot"
    assert [r["input_index"] for r in read_output(output, "queries.jsonl")] == [1, 3]
    # Unselected source corruption must still block a pilot.
    (inputs.assembly_dir / "passages.jsonl").write_bytes(b"corrupt")
    with pytest.raises(coverage.CoverageError):
        coverage.analyze(pilot, output.with_name("bad_pilot"), profile=profile)


@pytest.mark.parametrize("selection", [[], [dict(SubjectEntity="Absent", Relation="hasArea")],
    [dict(SubjectEntity="Alpha", Relation="hasArea")] * 2,
    [dict(SubjectEntity="Alpha", Relation="hasArea", ObjectEntities=[])]])
def test_invalid_pilot_identity_selection(chain, selection):
    inputs, profile, output = chain
    pilot = write(output.parent / "pilot.jsonl", selection)
    with pytest.raises(coverage.CoverageError):
        coverage.analyze(replace(inputs, pilot_identities=pilot), output, profile=profile)
    assert not output.exists()


@pytest.mark.parametrize("field", ["gold", "validation_identities", "identity_manifest", "retrieval", "contexts", "object_archive", "frozen_checksums"])
def test_corrupt_pinned_artifact_fails_before_publication(chain, field):
    inputs, profile, output = chain
    getattr(inputs, field).write_bytes(b"corrupt")
    with pytest.raises(coverage.CoverageError, match="fingerprint"):
        coverage.analyze(inputs, output, profile=profile)
    assert not output.exists()


def test_inventory_checks_every_entry_and_requires_store_coverage(chain):
    inputs, profile, output = chain
    entry = next(inputs.revision_cache_dir.iterdir())
    entry.write_bytes(b"corrupted cache")
    with pytest.raises(coverage.CoverageError, match="inventory mismatch"):
        coverage.analyze(inputs, output, profile=profile)
    assert not output.exists()


def test_frozen_source_and_preprocessing_reconstruction_failures(chain, monkeypatch):
    inputs, profile, output = chain
    with pytest.raises(coverage.CoverageError, match="incompatibility"):
        coverage._historical_sources({"implementation_sha256": {"wikipedia_preprocess.py": "b" * 64}},
            profile.historical_commit, stage="assembly")
    original = preprocessing.make_passages
    def tamper(*args, **kwargs):
        rows, diagnostic = original(*args, **kwargs)
        if rows:
            rows[0]["text"] += " silently changed"
        return rows, diagnostic
    monkeypatch.setattr(preprocessing, "make_passages", tamper)
    with pytest.raises(coverage.CoverageError, match="reconstruction"):
        coverage.analyze(inputs, output, profile=profile)
    assert not output.exists()


OLD_COLLECTOR = "9d980c14fefc7d279987a43043a55dce5cb4418117b6009b6abc35e6d27fa872"
CURRENT_COLLECTOR = "ad3b0c87bbe7e6ce04f66214ec2298615582dd51a401c516c32bd28196052bac"
DISCOVERY_MANIFEST = "d963621d70245814bf631604f38ab6be7cb64788d12c6855832162f113f7d274"
INFERENCE_SOURCE = "f7db866d737a5ec8c96e4512fd274c2fb3f11836"
COLLECTOR_SOURCE = "9d2b8d11ac7ed25b32b72da307a79bd901546bcb"


@pytest.fixture
def historical_discovery(environment, monkeypatch):
    """Real synthetic native replay; emulate only the unavailable pinned bytes' hash.

    No synthetic artifact can have the production SHA256. The explicit test-only
    hash-boundary mock never changes PINS, Profile or the production CLI policy.
    All Git source bytes and native cache/selection reconstruction remain real.
    """
    env = environment
    path = env["discover"]("v2", ("Alpha",))
    manifest_path = Path(str(path) + ".manifest.json")
    manifest = json.loads(manifest_path.read_bytes())
    manifest["implementation_sha256"]["wikipedia_collect.py"] = OLD_COLLECTOR
    data = corpus._json_bytes(manifest)
    manifest_path.write_bytes(data)
    sha256 = corpus._sha256
    assert sha256(data) != DISCOVERY_MANIFEST
    def authorize():
        monkeypatch.setattr(corpus, "_sha256", lambda value: DISCOVERY_MANIFEST if value == data else sha256(value))
    monkeypatch.setattr(collection, "_fetch", lambda *a, **k: pytest.fail("Offline verification must not fetch"))
    return manifest, dict(stage="discovery", discovery_path=path, discovery_cache_dir=env["discovery_cache"]), authorize


def test_historical_mixed_stage_binding_and_native_offline_replay(historical_discovery):
    manifest, options, authorize = historical_discovery
    # Stage names, plausible metadata and an older Git blob alone cannot authorize.
    with pytest.raises(coverage.CoverageError, match="manifest fingerprint"):
        coverage._historical_sources(manifest, INFERENCE_SOURCE, **options)
    before = {p: p.read_bytes() for p in options["discovery_cache_dir"].iterdir()}
    authorize()
    first = coverage._historical_sources(manifest, INFERENCE_SOURCE, **options)
    assert first == coverage._historical_sources(manifest, INFERENCE_SOURCE, **options)
    collector = first["wikipedia_collect.py"]
    assert collector["stage"] == "discovery"
    assert collector["source_path"] == "src/llm_kbc/wikipedia_collect.py"
    assert collector["historical_source_revision"] == COLLECTOR_SOURCE
    assert collector["recorded_sha256"] == collector["git_blob_sha256"] == OLD_COLLECTOR
    assert collector["current_source_revision"] == INFERENCE_SOURCE
    assert collector["current_reference_sha256"] == CURRENT_COLLECTOR
    assert collector["compatibility_policy"] == "frozen-discovery-v2-collector-compatibility-v1"
    assert collector["compatibility_binding"]["manifest_sha256"] == DISCOVERY_MANIFEST
    assert collector["native_offline_discovery_verified"] is True
    assert "not the complete discovery execution commit" in collector["compatibility_binding"]["verification_scope"]
    assembly_source = coverage._historical_sources({"implementation_sha256": {"wikipedia_collect.py": CURRENT_COLLECTOR}},
        INFERENCE_SOURCE, stage="assembly")["wikipedia_collect.py"]
    assert assembly_source["git_blob_sha256"] == assembly_source["recorded_sha256"] == CURRENT_COLLECTOR
    assert assembly_source["historical_source_revision"] == INFERENCE_SOURCE
    assert assembly_source["compatibility_policy"] == "exact-source-lf-crlf-v1"
    assert all(p.read_bytes() == data for p, data in before.items())


@pytest.mark.parametrize("stage", ["assembly", "retrieval", "contexts", "unknown", None])
def test_historical_old_collector_rejected_outside_discovery(historical_discovery, stage):
    manifest, options, authorize = historical_discovery
    authorize()
    with pytest.raises(coverage.CoverageError, match="stage|compatibility context"):
        coverage._historical_sources(manifest, INFERENCE_SOURCE, **dict(options, stage=stage))


@pytest.mark.parametrize("mutation", ["unknown_hash", "other_helper", "schema", "revision", "supplied_manifest", "changed_bytes",
    "missing_path", "missing_cache", "self_reported_pin"])
def test_historical_compatibility_requires_exact_artifact_context(historical_discovery, mutation):
    original, options, authorize = historical_discovery
    authorize()
    manifest = copy.deepcopy(original)
    revision = INFERENCE_SOURCE
    if mutation == "unknown_hash":
        manifest["implementation_sha256"]["wikipedia_collect.py"] = "a" * 64
    elif mutation == "other_helper":
        manifest["implementation_sha256"] = {"wikipedia_preprocess.py": OLD_COLLECTOR}
    elif mutation == "schema":
        manifest["schema_version"] = "wikipedia-article-discovery-v3"
    elif mutation == "revision":
        revision = COLLECTOR_SOURCE
    elif mutation == "supplied_manifest":
        manifest["unrelated_claim"] = True
    elif mutation == "changed_bytes":
        path = Path(str(options["discovery_path"]) + ".manifest.json")
        path.write_bytes(path.read_bytes() + b"\n")
    elif mutation == "missing_path":
        options = dict(options, discovery_path=None)
    elif mutation == "missing_cache":
        options = dict(options, discovery_cache_dir=None)
    else:
        manifest["manifest_sha256"] = DISCOVERY_MANIFEST
        path = Path(str(options["discovery_path"]) + ".manifest.json")
        path.write_bytes(corpus._json_bytes(manifest))
    with pytest.raises(coverage.CoverageError):
        coverage._historical_sources(manifest, revision, **options)


@pytest.mark.parametrize("revision", [COLLECTOR_SOURCE, INFERENCE_SOURCE])
def test_historical_compatibility_rejects_substituted_git_source(historical_discovery, monkeypatch, revision):
    manifest, options, authorize = historical_discovery
    authorize()
    original = coverage._git_source
    monkeypatch.setattr(coverage, "_git_source", lambda commit, name: b"substituted Git source" if
        commit == revision and name == "wikipedia_collect.py" else original(commit, name))
    with pytest.raises(coverage.CoverageError, match="Git source mismatch"):
        coverage._historical_sources(manifest, INFERENCE_SOURCE, **options)


@pytest.mark.parametrize("helper", ["wikipedia_collect.py", "wikipedia_preprocess.py"])
@pytest.mark.parametrize("change", ["append", "crlf"])
def test_historical_current_sources_allow_only_checkout_line_endings(historical_discovery, monkeypatch, tmp_path, helper, change):
    manifest, options, authorize = historical_discovery
    authorize()
    recorded = manifest["implementation_sha256"]
    if helper == "wikipedia_preprocess.py":
        recorded = {helper: corpus._sha256(coverage._git_source(INFERENCE_SOURCE, helper))}
        manifest = {"implementation_sha256": recorded}
        options = {"stage": "assembly"}
    package = tmp_path / "isolated-source"
    package.mkdir()
    for name in recorded:
        data = (coverage.PACKAGE / name).read_bytes()
        if name == helper:
            data = data.replace(b"\r\n", b"\n")
            data = data + b"\n" if change == "append" else data.replace(b"\n", b"\r\n")
        (package / name).write_bytes(data)
    monkeypatch.setattr(coverage, "PACKAGE", package)
    if change == "append":
        with pytest.raises(coverage.CoverageError, match="incompatibility"):
            coverage._historical_sources(manifest, INFERENCE_SOURCE, **options)
    else:
        result = coverage._historical_sources(manifest, INFERENCE_SOURCE, **options)
        assert result[helper]["current_sha256"] == corpus._sha256((package / helper).read_bytes())


@pytest.mark.parametrize("damage", ["missing", "corrupt", "selection"])
def test_historical_compatibility_requires_successful_native_discovery(historical_discovery, damage):
    manifest, options, authorize = historical_discovery
    authorize()
    if damage == "selection":
        path = Path(str(options["discovery_path"]) + ".articles.jsonl")
        path.write_bytes(b"{}\n")
    else:
        path = next(options["discovery_cache_dir"].iterdir())
        if damage == "missing":
            path.unlink()
        else:
            path.write_bytes(b"{}\n")
    with pytest.raises(coverage.CoverageError):
        coverage._historical_sources(manifest, INFERENCE_SOURCE, **options)


@pytest.mark.parametrize("mutation", ["gold_id", "aliases", "aliases_sha256", "model_id", "query_id", "input_index"])
def test_archived_gold_mutations_rehashed_are_rejected(chain, mutation):
    inputs, profile, output = chain
    payload = coverage.parent._archive(inputs.object_archive.read_bytes(), "synthetic")
    rows = [json.loads(line) for line in payload["analysis/objects.jsonl"].splitlines()]
    if mutation in {"gold_id", "aliases", "aliases_sha256"}:
        rows[3]["gold"][0][mutation] = ["Changed Name"] if mutation == "aliases" else "b" * 64
    else:
        rows[3][mutation] = 100 if mutation == "input_index" else "changed"
    payload["analysis/objects.jsonl"] = b"".join(corpus._json_bytes(r) for r in rows)
    manifest = json.loads(payload["analysis/manifest.json"])
    manifest["outputs"]["objects.jsonl"] = coverage.parent._fingerprint(payload["analysis/objects.jsonl"])
    payload["analysis/manifest.json"] = corpus._json_bytes(manifest)
    _write_archive(inputs.object_archive, payload)
    inputs.object_checksum.write_text(f"{corpus._sha256(inputs.object_archive.read_bytes())}  {inputs.object_archive.name}\n", encoding="utf-8")
    updated = _profile(inputs, corpus._sha256(payload["analysis/objects.jsonl"]))
    with pytest.raises(coverage.CoverageError, match="identity|alias"):
        coverage.analyze(inputs, output, profile=updated)
    assert not output.exists()


def test_independent_summary_denominators_empty_ambiguous_and_available():
    queries, objects = [], []
    for i, (groups, text, status) in enumerate([([["Alpha"], ["Bravo"], ["May"]], "Alpha May", "verified_nonempty"),
        ([["Delta"]], "Delta", "verified_nonempty"), ([["Echo"]], "", "verified_empty"), ([], "", "verified_empty")]):
        label = dict(SubjectEntity=f"Subject {i}", Relation="awardWonBy", ObjectEntities=groups)
        local, _ = coverage.match_query(label, SHA, sources(*([text] * 5)))
        query = {"query_id": coverage._query_id(SHA, label), "Relation": label["Relation"], "gold_cardinality": len(groups),
            "source_availability": {"status": "synthetic"}, "stages": {s: {"availability": status} for s in coverage.STAGES}}
        queries.append(query)
        objects.extend(local)
    metrics = coverage.summarize(queries, objects)["groups"]["overall"]["string_primary"]["stages"][coverage.STAGES[0]]
    assert metrics["cohort"]["eligible"] == 5
    assert metrics["cohort"]["covered"] == 2 and metrics["cohort"]["ambiguous_only"] == 1
    assert metrics["cohort"]["absent"] == 2
    assert metrics["cohort"]["micro_coverage"] == 2 / 5
    assert metrics["cohort"]["macro_query_coverage"] == (1 / 3 + 1 + 0) / 3
    assert metrics["cohort"]["macro_query_denominator"] == 3
    assert metrics["cohort"]["empty_gold_queries"] == 1
    assert metrics["evidence_available"]["eligible"] == 4
    assert metrics["evidence_available"]["micro_coverage"] == 2 / 4
    assert metrics["evidence_available"]["macro_query_coverage"] == (1 / 3 + 1) / 2


@pytest.mark.parametrize("target", ["queries.jsonl", "objects.jsonl", "witnesses.jsonl", "summary.json"])
def test_rehashed_output_semantic_tampering(chain, target):
    inputs, profile, output = chain
    coverage.analyze(inputs, output, profile=profile)
    data = read_output(output, target)
    data[0]["invented_semantics"] = True
    content = b"".join(corpus._json_bytes(r) for r in data)
    (output / target).write_bytes(content)
    manifest = json.loads((output / "manifest.json").read_bytes())
    manifest["outputs"][target] = coverage.parent._fingerprint(content)
    (output / "manifest.json").write_bytes(corpus._json_bytes(manifest))
    with pytest.raises(coverage.CoverageError, match="contradiction"):
        coverage.verify(inputs, output, profile=profile)


def test_publication_interruption_and_overwrite_refusal(chain, monkeypatch):
    inputs, profile, output = chain
    original = corpus._publish
    def interrupted(path, content):
        if path.name == "objects.jsonl":
            raise KeyboardInterrupt()
        return original(path, content)
    monkeypatch.setattr(corpus, "_publish", interrupted)
    with pytest.raises(KeyboardInterrupt):
        coverage.analyze(inputs, output, profile=profile)
    assert output.exists() and not (output / "manifest.json").exists()
    with pytest.raises(coverage.CoverageError):
        coverage.verify(inputs, output, profile=profile)
    with pytest.raises(coverage.CoverageError, match="fresh"):
        coverage.analyze(inputs, output, profile=profile)


def test_concurrent_publication_exclusive_and_no_extra_outputs(chain, monkeypatch):
    inputs, profile, output = chain
    prepared = coverage._build(inputs, profile)
    monkeypatch.setattr(coverage, "_build", lambda *args: prepared)
    def attempt():
        try:
            coverage.analyze(inputs, output, profile=profile)
            return True
        except coverage.CoverageError:
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: attempt(), range(2))) == [False, True]
    assert {p.name for p in output.iterdir()} == {*coverage.FILES, "manifest.json"}


def test_executed_helper_fingerprint_completeness(chain):
    inputs, profile, output = chain
    observed = set()
    prefix = str(coverage.PACKAGE)
    def trace(frame, event, arg):
        if event == "call" and frame.f_code.co_filename.startswith(prefix):
            observed.add(Path(frame.f_code.co_filename).relative_to(coverage.PACKAGE).as_posix())
    prior = sys.getprofile()
    try:
        sys.setprofile(trace)
        coverage.analyze(inputs, output, profile=profile)
        coverage.verify(inputs, output, profile=profile)
    finally:
        sys.setprofile(prior)
    assert {"bm25_retrieval.py", "rag_object_diagnostics.py", "wikipedia_preprocess.py", "benchmark.py"} <= observed
    assert observed <= coverage._code().keys()


def test_controlled_cli_failure_and_help_without_loading(monkeypatch, capsys, tmp_path):
    with pytest.raises(SystemExit) as result:
        coverage.main(["--help"])
    assert result.value.code == 0
    argv = [value for name in coverage.Inputs.__dataclass_fields__ if name not in {"checksum_root", "pilot_identities"}
            for value in ("--" + name.replace("_", "-"), str(tmp_path / name))]
    argv += ["--output-dir", str(tmp_path / "out")]
    assert coverage.main(argv) == 2
    assert "Coverage error:" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_synthetic_timing_is_measured_not_a_full_corpus_estimate():
    text = "Alpha is described here. " * 1000
    start = time.perf_counter()
    objects, witnesses = match([["Alpha"]], text)
    elapsed = time.perf_counter() - start
    assert objects[0]["policies"]["string_primary"]["pattern"] == "11111"
    assert len(witnesses) == 5000  # Distinct source-unit identities in this fixture.
    print(f"Synthetic 5 x {len(text)} characters / 5000 occurrences: {elapsed:.3f}s")
