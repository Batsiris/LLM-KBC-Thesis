"""Synthetic offline comparisons; expected diagnostics are independent small cases."""

import copy
import hashlib
import json
import threading
from pathlib import Path

import pytest

from llm_kbc import qlora_comparison as diag
from llm_kbc import rag_error_analysis as parent
from llm_kbc._vendor.lm_kbc_2026 import evaluate as official
from llm_kbc.zero_shot import _parse_response, InferenceError


def encoded(value):
    return diag.encoded(value)


def write(path, value, *, rows=False):
    data = b"".join(encoded(row) for row in value) if rows else encoded(value)
    path.write_bytes(data)
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


def edit(entry, change, *, rows=False):
    path = Path(entry["path"])
    value = diag.json_rows(path.read_bytes()) if rows else json.loads(path.read_bytes())
    change(value)
    entry.update(write(path, value, rows=rows))


def run_files(root, name, gold, predictions, gold_sha, *, failure=False, model=diag.MODEL):
    root = root / name
    root.mkdir()
    rows = [{"SubjectEntity": g["SubjectEntity"], "Relation": g["Relation"], "ObjectEntities": values}
            for g, values in zip(gold, predictions)]
    prediction = write(root / "predictions.jsonl", rows, rows=True)
    raw, errors = [], []
    for i, row in enumerate(rows, 1):
        text = "24522⟩" if failure and i == 4 else json.dumps(row["ObjectEntities"], ensure_ascii=False)
        try:
            values, normalized = _parse_response(text)
        except InferenceError as error:
            status, reason = "parse_failed", str(error)
            errors.append({"input_line": i, "SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"], "response": text, "error": reason})
        else:
            status, reason = "valid", None
        raw.append({"input_line": i, "SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"], "response": text, "error": reason, "parsing_status": status})
    metadata = {"status": "complete", "model_id": model, "requested_revision": diag.REVISION, "resolved_revision": diag.REVISION,
                "dataset": {"sha256": gold_sha}, "output_sha256": prediction["sha256"], "total_inputs": len(gold), "processed_records": len(gold),
                "valid_records": len(gold) - len(errors), "parse_failures": len(errors), "format_validity_rate": (len(gold) - len(errors)) / len(gold),
                "numeric_normalized_responses": 0, "parse_failure_policy": "parse-failure-as-abstention-v1", "shots": 3 if name == "few_shot_3" else 5 if name == "few_shot_5" else 0,
                "dtype": "bfloat16", "quantization": None, "prompt_version": "test-template-v1", "prompt_sha256": "a" * 64,
                "chat_template_sha256": "b" * 64, "chat_template_configuration": {"enable_thinking": False}, "thinking": "disabled",
                "seed": 0, "attention_implementation": "eager", "generation": {"do_sample": False, "num_beams": 1, "max_new_tokens": 512, "eos_token_id": 248044, "pad_token_id": 248044},
                "versions": {"python": "synthetic"}, "prompt_token_hashes": {"query": "c" * 64}, "context_limit": 4096, "batch_size": 1}
    if name == "qlora":
        metadata["adapter"] = {"weights_sha256": "f" * 64, "merged": False}
        metadata["parameter_dtypes"] = {"base": {"bfloat16": 1}, "adapter": {"bfloat16": 1}}
    if name in ("standard_rag", "empty_evidence_rag") or name.startswith("rag-model"):
        metadata["schema_version"] = "rag-inference-v1"
        metadata["rag"] = {"ordered_inputs": [{k: g[k] for k in ("SubjectEntity", "Relation")} for g in gold]}
        metadata.pop("dataset")
        if name == "empty_evidence_rag":
            metadata["rag"]["evidence_ablation"] = {"policy": "matched-empty-evidence-v1"}
    scores = official.evaluate_per_sr_pair(rows, gold, official.RELATION_TYPE, .05)
    metrics = parent._metrics(scores, official)
    provenance = parent._official()[1]
    report = {"benchmark": "lm-kbc-2026", "split": "val", "overall": metrics[diag.ALL],
              "per_relation": {k: v for k, v in metrics.items() if k != diag.ALL},
              "metadata": {"upstream": provenance, "tolerance": .05, "evaluated_pairs": len(gold),
                           "gold": {"sha256": gold_sha, "input_records": len(gold)},
                           "predictions": {"sha256": prediction["sha256"], "input_records": len(gold)}}}
    return {"predictions": prediction, "metadata": write(root / "predictions.jsonl.metadata.json", metadata),
            "raw": write(root / "predictions.jsonl.raw.jsonl", raw, rows=True),
            "failures": write(root / "predictions.jsonl.failures.jsonl", errors, rows=True),
            "report": write(root / "report.json", {"evaluation": report})}


@pytest.fixture
def data(tmp_path):
    gold = [
        {"SubjectEntity": "Area", "Relation": "hasArea", "ObjectEntities": [["1000"]]},
        {"SubjectEntity": "Capacity", "Relation": "hasCapacity", "ObjectEntities": [["100"]]},
        {"SubjectEntity": "Borders", "Relation": "countryLandBordersCountry", "ObjectEntities": [["Alpha", "A"], ["Beta"]]},
        {"SubjectEntity": "Empty", "Relation": "personHasCityOfDeath", "ObjectEntities": []},
        {"SubjectEntity": "Award", "Relation": "awardWonBy", "ObjectEntities": [["X"], ["X"]]},
        {"SubjectEntity": "Company", "Relation": "companyTradesAtStockExchange", "ObjectEntities": [["Exchange"]]},
        {"SubjectEntity": "Person", "Relation": "personHasCityOfDeath", "ObjectEntities": [["City"]]},
        {"SubjectEntity": "Zero", "Relation": "hasArea", "ObjectEntities": [["0"]]},
    ]
    gold_file = write(tmp_path / "val.jsonl", gold, rows=True)
    q = [["1050"], ["100", "100"], ["A", "Gamma"], [], ["X"], [], ["City"], ["0"]]
    z = [["1500"], ["100"], ["Beta"], [], [], ["Exchange"], ["Wrong"], []]
    conditions = {name: run_files(tmp_path, name, gold, q if name == "qlora" else z, gold_file["sha256"], failure=name == "qlora") for name in diag.METHODS}
    spec = {"gold": gold_file, "records": len(gold), "conditions": conditions, "bootstrap_resamples": 100, "bootstrap_seed": 7}
    return spec, gold


def build(spec):
    return diag.build(spec, production=False)


def test_official_counts_aliases_dedup_empty_and_numeric_tolerance(data):
    payload, manifest = build(data[0])
    queries = diag.json_rows(payload["per_query_diagnostics.jsonl"])
    q = [r["conditions"]["qlora"] for r in queries]
    assert [r["score"]["tp"] for r in q] == [1, 1, 1, 0, 1, 0, 1, 0]
    assert q[1]["raw_cardinality"] == 2 and q[1]["score"]["total_pred"] == 1
    assert q[3]["score"]["p"] == q[3]["score"]["r"] == q[3]["score"]["f1"] == 1
    assert q[3]["parsing_status"] == "parse_failed" and q[3]["primary_category"] == "correct_scoring_abstention"
    assert q[-1]["score"]["tp"] == 0  # Preserve official zero-gold numerical quirk.
    assert manifest["evaluator"]["commit"] == parent.EVALUATOR_COMMIT
    summary = json.loads(payload["summary.json"])
    assert summary["unique_gold_groups"] == 9 and summary["unique_queries"] == 8
    assert summary["conditions"]["qlora"]["overall"]["tp"] == 5
    assert summary["conditions"]["qlora"]["overall"]["fp"] == 2
    assert summary["conditions"]["qlora"]["overall"]["fn"] == 4
    assert summary["shared_miss_recovery"]["status"] == "unavailable"


def test_pairs_do_not_use_naive_intersections_or_arbitrary_matchings(data):
    payload, _ = build(data[0])
    queries = diag.json_rows(payload["per_query_diagnostics.jsonl"])
    borders = queries[2]["qlora_vs"]["zero_shot"]
    assert borders["direction"] == "regressed"
    assert len(borders["newly_definitely_matched_gold_ids"]) == len(borders["lost_definitely_matched_gold_ids"]) == 1
    award = queries[4]["qlora_vs"]["zero_shot"]
    assert award["direction"] == "improved" and len(award["ambiguous_gold_ids"]) == 2
    assert award["newly_definitely_matched_gold_ids"] == []
    assert queries[3]["qlora_vs"]["zero_shot"]["validity_transition"] == "to_parse_failure"
    assert queries[0]["qlora_vs"]["zero_shot"]["validity_transition"] == "both_valid"
    numerical = json.loads(payload["numerical_diagnostics.json"])
    assert numerical["qlora"]["hasArea"]["comparable_queries"] == 2
    assert numerical["qlora"]["hasArea"]["official_matches"] == 1
    assert numerical["qlora"]["hasArea"]["relative_error_populations"]["official_pairs"]["median"] == .05
    error_pairs = numerical["qlora"]["hasArea"]["supplementary_paired_singleton_are"]["zero_shot"]
    assert error_pairs["query_denominator"] == 2 and error_pairs["eligible"] == 1
    assert error_pairs["directions"] == {"improved": 1}
    assert error_pairs["queries"][0]["qlora_are"]["value"] == .05


@pytest.mark.parametrize("kind", ["missing", "duplicate", "unexpected", "reordered", "nested", "malformed"])
def test_prediction_input_defects_rejected(data, kind):
    spec, _ = data
    entry = spec["conditions"]["qlora"]["predictions"]
    if kind == "malformed":
        path = Path(entry["path"])
        path.write_text("{bad\n", encoding="utf-8")
        entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        def mutate(rows):
            if kind == "missing": rows.pop()
            if kind == "duplicate": rows[-1] = rows[0]
            if kind == "unexpected": rows[-1]["SubjectEntity"] = "Other"
            if kind == "reordered": rows.reverse()
            if kind == "nested": rows[0]["ObjectEntities"] = [["1050"]]
        edit(entry, mutate, rows=True)
    with pytest.raises((ValueError, KeyError)):
        build(spec)


@pytest.mark.parametrize("kind", ["sha", "evaluator", "tolerance", "metrics", "count", "model", "revision", "parsed_status", "failure", "abstention", "metadata_checksum"])
def test_integrity_provenance_and_raw_contradictions_rejected(data, kind):
    spec, _ = data
    run = spec["conditions"]["qlora"]
    if kind == "sha": run["raw"]["sha256"] = "a" * 64
    elif kind == "evaluator": edit(run["report"], lambda r: r["evaluation"]["metadata"]["upstream"].update(commit="a" * 40))
    elif kind == "tolerance": edit(run["report"], lambda r: r["evaluation"]["metadata"].update(tolerance=.1))
    elif kind == "metrics": edit(run["report"], lambda r: r["evaluation"]["overall"].update({"macro-f1": .9}))
    elif kind == "count": edit(run["metadata"], lambda m: m.update(processed_records=7))
    elif kind == "model": edit(run["metadata"], lambda m: m.update(model_id="other"))
    elif kind == "revision": edit(run["metadata"], lambda m: m.update(resolved_revision="a" * 40))
    elif kind == "parsed_status": edit(run["raw"], lambda rows: rows[3].update(parsing_status="valid"), rows=True)
    elif kind == "failure": edit(run["failures"], lambda rows: rows.clear(), rows=True)
    elif kind == "abstention": edit(run["raw"], lambda rows: rows[0].update(response="24522⟩", parsing_status="parse_failed"), rows=True)
    elif kind == "metadata_checksum": edit(run["metadata"], lambda m: m.update(output_sha256="a" * 64))
    with pytest.raises((ValueError, KeyError)):
        build(spec)


def test_shared_misses_oracles_and_ambiguity_have_explicit_denominators(data, tmp_path):
    spec, gold = data
    spec["rag_models"] = {model: run_files(tmp_path, "rag-model-" + str(i), gold, [[] for _ in gold], spec["gold"]["sha256"], model=model)
                          for i, model in enumerate(diag.MODELS)}
    # The main Qwen RAG condition must agree with the shared-miss Qwen source.
    spec["conditions"]["standard_rag"] = spec["rag_models"][diag.MODEL]
    payload, _ = build(spec)
    recovery = json.loads(payload["summary.json"])["shared_miss_recovery"]["overall"]
    assert recovery["all_gold_groups"] == 9 and recovery["resolved_common_denominator"] == 7
    assert recovery["excluded_ambiguous"] == 2 and recovery["shared_rag_misses"] == 9
    assert recovery["qlora_recovered_shared_misses"] == 4 and recovery["recovery_rate"] == 4 / 9
    assert recovery["shared_misses_with_ambiguous_qlora_attribution"] == 2
    assert recovery["recovery_rate_upper_bound"] == 6 / 9
    assert recovery["retrospective_oracle_before"] == 0 and recovery["retrospective_oracle_after"] == 4
    assert recovery["full_cohort_oracle_bounds_after"] == [4, 6]


def test_missing_optional_logs_remain_unavailable_not_valid(data):
    spec, _ = data
    for key in ("raw", "failures", "metadata"):
        del spec["conditions"]["few_shot_3"][key]
    payload, _ = build(spec)
    s = json.loads(payload["summary.json"])
    assert s["conditions"]["few_shot_3"]["overall"]["format_validity"] is None
    assert s["conditions"]["few_shot_3"]["overall"]["parse_failures"] is None
    assert "unavailable" in s["qlora_vs"]["few_shot_3"]["paired"]["validity_strata"]


def test_configuration_audit_distinguishes_recordings_from_missing_fields(data):
    spec, _ = data
    edit(spec["conditions"]["qlora"]["metadata"], lambda m: m.update(seed=1))
    edit(spec["conditions"]["zero_shot"]["metadata"], lambda m: m.pop("prompt_token_hashes"))
    payload, _ = build(spec)
    audit = json.loads(payload["configuration_audit.json"])
    assert audit["primary"]["seed"]["status"] == "mismatch"
    assert audit["primary"]["precision"]["status"] == "confirmed_match"
    assert audit["primary"]["quantization"]["status"] == "confirmed_match"  # Explicit JSON null means no quantization.
    assert audit["primary"]["prompt_token_hashes"]["status"] == "unavailable"
    assert audit["primary"]["adapter_dtypes"]["status"] == "expected_method_difference"
    assert not audit["fully_matched_recorded_fields"]


def test_official_row_macro_is_not_relation_macro(data):
    payload, _ = build(data[0])
    rows = diag.json_rows(payload["per_query_diagnostics.jsonl"])
    values = [r["conditions"]["qlora"]["score"]["f1"] for r in sorted(rows, key=lambda r: (r["Relation"], r["SubjectEntity"]))]
    expected = sum(values) / len(values)
    summary = json.loads(payload["summary.json"])
    # Match the official sorted summation order exactly, not arbitrary relation weighting.
    assert summary["conditions"]["qlora"]["overall"]["metrics"][diag.ALL]["macro-f1"] == expected
    secondary = summary["conditions"]["qlora"]["excluding_awardWonBy_secondary"]
    assert secondary["queries"] == 7


def test_bootstrap_independent_constant_reference():
    result = diag.bootstrap([.25] * 4, 100, 19)
    assert result["ci95_percentile"] == [.25, .25] and result["mean_difference"] == .25
    assert result == diag.bootstrap([.25] * 4, 100, 19)
    assert diag.bootstrap([1], 0)["status"] == "unavailable"


def test_deterministic_replay_strict_verify_and_no_overwrite(data, tmp_path):
    spec, _ = data
    a, b = tmp_path / "a", tmp_path / "b"
    before = {p: Path(p).read_bytes() for entry in spec["conditions"].values() for p in [x["path"] for x in entry.values()]}
    diag.analyze(spec, a, production=False)
    diag.analyze(spec, b, production=False)
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()}
    diag.analyze(spec, a, production=False, verify=True)
    with pytest.raises(diag.ComparisonError, match="overwrite"):
        diag.analyze(spec, a, production=False)
    assert all(Path(path).read_bytes() == value for path, value in before.items())
    # Consistently rehashing a changed analytical count still fails reconstruction.
    p = a / "summary.json"
    summary = json.loads(p.read_bytes())
    summary["unique_gold_groups"] = 999
    p.write_bytes(encoded(summary))
    manifest = json.loads((a / "manifest.json").read_bytes())
    manifest["outputs"]["summary.json"] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
    (a / "manifest.json").write_bytes(encoded(manifest))
    with pytest.raises(diag.ComparisonError, match="reconstruction"):
        diag.analyze(spec, a, production=False, verify=True)


def test_failure_never_publishes_completion(data, tmp_path, monkeypatch):
    original = diag.corpus._publish
    def interrupt(path, contents):
        if path.name == "overall_comparison.csv":
            raise OSError("simulated interruption")
        return original(path, contents)
    monkeypatch.setattr(diag.corpus, "_publish", interrupt)
    output = tmp_path / "interrupted"
    with pytest.raises(diag.ComparisonError):
        diag.analyze(data[0], output, production=False)
    assert not (output / "manifest.json").exists()
    with pytest.raises(diag.ComparisonError):
        diag.analyze(data[0], output, production=False, verify=True)


def test_production_cannot_be_substituted_with_synthetic_data(data, tmp_path):
    with pytest.raises(diag.ComparisonError, match="validation SHA256"):
        diag.analyze(data[0], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_prepared_benchmark_manifest_is_not_mistaken_for_completed_rag_manifest(data, tmp_path):
    spec, gold = data
    run = spec["conditions"]["zero_shot"]
    manifest = {"status": "prepared", "tokenizer_checked": True, "dataset": {"sha256": spec["gold"]["sha256"]},
                "configuration": {"model": diag.MODEL}, "prompts": [{k: g[k] for k in ("SubjectEntity", "Relation")} for g in gold]}
    run["completion"] = write(tmp_path / "prepared.json", manifest)
    edit(run["metadata"], lambda m: m.update(manifest={"sha256": run["completion"]["sha256"]}))
    build(spec)
    edit(run["completion"], lambda m: m["prompts"].reverse())
    edit(run["metadata"], lambda m: m.update(manifest={"sha256": run["completion"]["sha256"]}))
    with pytest.raises(diag.ComparisonError, match="reordered"):
        build(spec)


def test_native_cross_reader_projection_requires_exact_outputs_and_gold_aliases(data, tmp_path, monkeypatch):
    spec, gold = data
    # Mock only the existing archive-reader boundary. Its own native archive
    # validation is covered by the unchanged RAG-06.6 regression suite.
    groups = [{"input_index": i + 1, "gold_group_index": j,
               "gold_id": diag.objects.gold_identity(spec["gold"]["sha256"], g["SubjectEntity"], g["Relation"], j),
               "aliases": aliases, "model_outcomes": ["U"] * 4,
               "policies": {policy: {"stages": {stage: {"status": "absent"} for stage in diag.cross.STAGES}} for policy in diag.cross.POLICIES}}
              for i, g in enumerate(gold) for j, aliases in enumerate(g["ObjectEntities"])]
    # Independently known Qwen RAG credits: Capacity, Beta, Exchange.
    for i in (1, 3, 6):
        groups[i]["model_outcomes"][0] = "M"
    contents = {"groups.jsonl": b"".join(encoded(g) for g in groups), "queries.jsonl": encoded({}), "summary.json": encoded({})}
    manifest = {"schema_version": diag.cross.VERSION, "status": "complete", "gold_sha256": spec["gold"]["sha256"],
                "model_order": list(diag.MODELS), "outputs": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)} for name, data in contents.items()}}
    entry = {}
    for name, value in {**contents, "manifest.json": encoded(manifest)}.items():
        path = tmp_path / ("cross-" + name)
        path.write_bytes(value)
        entry[name.split(".")[0]] = {"path": str(path), "sha256": hashlib.sha256(value).hexdigest()}
    entry["upstream_archive"] = write(tmp_path / "archive.json", {"mock": "archive bytes"})
    spec["cross_model"] = entry
    monkeypatch.setattr(diag.cross, "_build", lambda *args: (contents, manifest))
    payload, _ = build(spec)
    recovered = json.loads(payload["summary.json"])["shared_miss_recovery"]["overall"]
    assert recovered["qlora_recovered_shared_misses"] == 3
    assert recovered["evidence_strata_recovered"][diag.cross.POLICIES[0]][diag.cross.STAGES[0]] == {"absent": 3}
    completed = diag.analyze(spec, tmp_path / "native-projection", production=False)
    assert completed["analysis_scope"]["cross_model"] == {
        "requested": True, "evaluated": True, "input_route": "native_reconstructed_rag066"}
    diag.analyze(spec, tmp_path / "native-projection", production=False, verify=True)
    original = spec["conditions"]["standard_rag"]
    different = tmp_path / "different-rag"
    different.mkdir()
    spec["conditions"]["standard_rag"] = run_files(different, "standard_rag", gold, [[] for _ in gold], spec["gold"]["sha256"])
    with pytest.raises(diag.ComparisonError, match="Cross-source"):
        build(spec)
    spec["conditions"]["standard_rag"] = original
    edit(entry["groups"], lambda rows: rows[0].update(aliases=["Changed"]), rows=True)
    with pytest.raises(diag.ComparisonError, match="reconstruction"):
        build(spec)


def test_completed_rag_manifest_file_fingerprints_are_enforced(data, tmp_path):
    spec, _ = data
    run = spec["conditions"]["standard_rag"]
    fields = {"predictions": "predictions", "metadata": "predictions.metadata.json", "raw": "predictions.raw.jsonl", "failures": "predictions.failures.jsonl"}
    manifest = {"status": "complete", "record_count": 8, "files": {key: {"sha256": run[field]["sha256"], "bytes": Path(run[field]["path"]).stat().st_size} for field, key in fields.items()}}
    run["completion"] = write(tmp_path / "completion.json", manifest)
    build(spec)
    edit(run["completion"], lambda m: m["files"]["predictions"].update(sha256="a" * 64))
    with pytest.raises(diag.ComparisonError, match="fingerprint"):
        build(spec)


def test_concurrent_publication_has_only_one_owner(data, tmp_path):
    output = tmp_path / "concurrent"
    results = []
    barrier = threading.Barrier(2)
    def publish():
        barrier.wait()
        try:
            diag.analyze(data[0], output, production=False)
        except diag.ComparisonError:
            results.append("refused")
        else:
            results.append("complete")
    threads = [threading.Thread(target=publish) for _ in range(2)]
    for thread in threads: thread.start()
    for thread in threads: thread.join(30)
    assert all(not thread.is_alive() for thread in threads)
    assert sorted(results) == ["complete", "refused"]
    diag.analyze(data[0], output, production=False, verify=True)


def test_no_hidden_test_or_missing_half_log_inputs(data):
    spec, _ = data
    spec["gold"]["path"] = str(Path(spec["gold"]["path"]).with_name("test.jsonl"))
    with pytest.raises(diag.ComparisonError):
        build(spec)
    spec["gold"]["path"] = str(Path(spec["gold"]["path"]).with_name("val.jsonl"))
    del spec["conditions"]["zero_shot"]["failures"]
    with pytest.raises(diag.ComparisonError, match="together"):
        build(spec)


def test_additional_peft_package_is_an_expected_adapter_dependency(data):
    spec, _ = data
    edit(spec["conditions"]["qlora"]["metadata"], lambda m: m["versions"].update(peft="0.18.1"))
    payload, _ = build(spec)
    audit = json.loads(payload["configuration_audit.json"])
    assert audit["primary"]["software"]["packages"]["peft"] == "expected_method_difference"
    assert audit["primary"]["software"]["status"] == "confirmed_match"


def test_four_distinct_rag_labels_cannot_substitute_for_model_provenance(data):
    spec, _ = data
    spec["rag_models"] = {model: copy.deepcopy(spec["conditions"]["standard_rag"]) for model in diag.MODELS}
    del spec["rag_models"][diag.MODELS[0]]["metadata"]
    with pytest.raises(diag.ComparisonError, match="model identity metadata"):
        build(spec)


@pytest.fixture(scope="module")
def native_cross_bundle(tmp_path_factory):
    # Reuse the synthetic upstream archive producer; reconstruction is real.
    from test_rag_cross_model_diagnostics import bundle
    archive, _, models = bundle.__wrapped__(tmp_path_factory)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    contents, manifest = diag.cross._build(archive, digest, diag.cross.Limits())
    groups = diag.json_rows(contents["groups.jsonl"])
    gold = [{"SubjectEntity": query["SubjectEntity"], "Relation": query["Relation"],
             "ObjectEntities": [g["aliases"] for g in groups if g["input_index"] == query["input_index"]]}
            for query in diag.json_rows(contents["queries.jsonl"])]
    return archive, digest, contents, manifest, gold, models


@pytest.mark.parametrize("mutation", [None, "permuted", "duplicate", "missing", "unexpected", "null", "absent"])
def test_native_reconstruction_binds_ordered_model_inventory(native_cross_bundle, tmp_path, monkeypatch, mutation):
    archive, digest, contents, original, gold, models = native_cross_bundle
    manifest = copy.deepcopy(original)
    if mutation == "permuted":
        manifest["model_order"][1], manifest["model_order"][2] = manifest["model_order"][2], manifest["model_order"][1]
    elif mutation == "duplicate":
        manifest["model_order"].append(models[0])
    elif mutation == "missing":
        manifest["model_order"].pop()
    elif mutation == "unexpected":
        manifest["model_order"][1] = "synthetic/unexpected"
    elif mutation == "null":
        manifest["model_order"] = None
    elif mutation == "absent":
        del manifest["model_order"]
    entry = {"upstream_archive": {"path": str(archive), "sha256": digest}}
    for name, value in {**contents, "manifest.json": encoded(manifest)}.items():
        path = tmp_path / name
        path.write_bytes(value)
        # Rehash the changed manifest: byte checks alone cannot reject it.
        entry[name.split(".")[0]] = {"path": str(path), "sha256": hashlib.sha256(value).hexdigest()}
    # Different target ordering proves decoding uses native vector positions.
    monkeypatch.setattr(diag, "MODELS", tuple(reversed(models)))
    def project():
        return diag.shared_groups({"cross_model": entry}, {}, gold, original["gold_sha256"], None, None, {}, False)
    if mutation is not None:
        with pytest.raises(diag.ComparisonError, match="model order"):
            project()
    else:
        result, source = project()
        assert source == "native_reconstructed_rag066"
        expected = diag.json_rows(contents["groups.jsonl"])
        assert [r["outcomes"] for r in result] == [
            [g["model_outcomes"][models.index(model)] for model in diag.MODELS] for g in expected]
        assert [r["policies"] for r in result] == [g["policies"] for g in expected]


@pytest.mark.parametrize("order", [None, [], list(diag.MODELS[:3]), [diag.MODELS[0]] * 4,
                                   [*diag.MODELS[:3], "unsupported/model"], [[], *diag.MODELS[1:]]])
def test_native_inventory_itself_must_be_supported(native_cross_bundle, monkeypatch, order):
    archive, digest, contents, original, gold, _ = native_cross_bundle
    monkeypatch.setattr(diag.cross, "_build", lambda *args: (contents, {"model_order": order}))
    spec = {"cross_model": {"upstream_archive": {"path": str(archive), "sha256": digest},
                            "groups": {}, "queries": {}, "summary": {}, "manifest": {}}}
    with pytest.raises(diag.ComparisonError, match="native cross-model inventory"):
        diag.shared_groups(spec, {}, gold, original["gold_sha256"], None, None, {}, False)


@pytest.mark.parametrize("mutation", ["missing", "null", "list", "string", "empty", "incomplete", "extra",
                                     "entry_null", "entry_list", "hash_missing", "hash_wrong", "size_missing",
                                     "size_wrong", "size_float", "size_bool", "entry_extra"])
def test_completed_manifest_rejects_malformed_or_inconsistent_inventory(data, tmp_path, mutation):
    spec, gold = data
    run = spec["conditions"]["standard_rag"]
    fields = {"predictions": "predictions", "metadata": "predictions.metadata.json",
              "raw": "predictions.raw.jsonl", "failures": "predictions.failures.jsonl"}
    manifest = {"status": "complete", "record_count": len(gold), "files": {
        key: {"sha256": run[field]["sha256"], "bytes": Path(run[field]["path"]).stat().st_size}
        for field, key in fields.items()}}
    files = manifest["files"]
    record = files["predictions.failures.jsonl"]  # Empty valid log: 0 != false or 0.0 in the schema.
    if mutation == "missing": del manifest["files"]
    elif mutation == "null": manifest["files"] = None
    elif mutation == "list": manifest["files"] = list(files)
    elif mutation == "string": manifest["files"] = "files"
    elif mutation == "empty": manifest["files"] = {}
    elif mutation == "incomplete": del files["predictions.raw.jsonl"]
    elif mutation == "extra": files["unexpected"] = record
    elif mutation == "entry_null": files["predictions.failures.jsonl"] = None
    elif mutation == "entry_list": files["predictions.failures.jsonl"] = list(record.values())
    elif mutation == "hash_missing": del record["sha256"]
    elif mutation == "hash_wrong": record["sha256"] = "a" * 64
    elif mutation == "size_missing": del record["bytes"]
    elif mutation == "size_wrong": record["bytes"] += 1
    elif mutation == "size_float": record["bytes"] = float(record["bytes"])
    elif mutation == "size_bool": record["bytes"] = False
    elif mutation == "entry_extra": record["extra"] = "unsupported"
    run["completion"] = write(tmp_path / "complete.json", manifest)
    with pytest.raises(diag.ComparisonError, match="inventory|fingerprint"):
        build(spec)


@pytest.mark.parametrize("a,b,status", [(None, None, "unavailable"), (None, "bfloat16", "unavailable"),
    ("bfloat16", None, "unavailable"), ("", "", "unavailable"), (" ", "bfloat16", "unavailable"),
    ("bfloat16", "bfloat16", "confirmed_match"), ("bfloat16", "float16", "mismatch")])
def test_precision_configuration_unknowns(a, b, status):
    result = diag.configuration_audit({"qlora": {"metadata": {"dtype": a}}, "zero_shot": {"metadata": {"dtype": b}}})
    assert result["primary"]["precision"] == {"qlora": a, "zero_shot": b, "status": status}


@pytest.mark.parametrize("a,b,status", [(None, None, "unavailable"), (None, "2.2.3", "unavailable"),
    ("2.2.3", None, "unavailable"), ("", "", "unavailable"), (" ", "2.2.3", "unavailable"),
    ("2.2.3", "2.2.3", "confirmed_match"), ("2.2.3", "2.2.2", "mismatch")])
def test_software_package_unknowns(a, b, status):
    result = diag.configuration_audit({"qlora": {"metadata": {"versions": {"pandas": a}}},
                                       "zero_shot": {"metadata": {"versions": {"pandas": b}}}})
    assert result["primary"]["software"]["packages"]["pandas"] == status
    assert result["primary"]["software"]["status"] == status


@pytest.mark.parametrize("versions", [None, {}])
def test_unknown_software_inventory_is_not_confirmation(versions):
    result = diag.configuration_audit({"qlora": {"metadata": {"versions": versions}},
                                       "zero_shot": {"metadata": {"versions": versions}}})
    assert result["primary"]["software"]["status"] == "unavailable"


@pytest.mark.parametrize("version", [None, "", " "])
def test_unknown_peft_version_is_not_an_expected_known_dependency(version):
    result = diag.configuration_audit({"qlora": {"metadata": {"versions": {"peft": version}}},
                                       "zero_shot": {"metadata": {"versions": {"python": "3.11"}}}})
    assert result["primary"]["software"]["packages"]["peft"] == "unavailable"


def test_null_quantization_keeps_its_field_specific_meaning_and_missing_is_unknown():
    runs = {"qlora": {"metadata": {"quantization": None}}, "zero_shot": {"metadata": {"quantization": "none"}}}
    audit = diag.configuration_audit(runs)
    assert audit["primary"]["quantization"] == {"qlora": "none", "zero_shot": "none", "status": "confirmed_match"}
    del runs["qlora"]["metadata"]["quantization"]
    assert diag.configuration_audit(runs)["primary"]["quantization"]["status"] == "unavailable"
    assert diag.configuration_audit(runs)["primary"]["precision"]["status"] == "unavailable"


def test_core_only_scope_publication_and_reconstruction(data, tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("Core-only analysis must not reconstruct cross-model archives")
    monkeypatch.setattr(diag.cross, "_build", forbidden)
    spec, _ = data
    output = tmp_path / "core"
    manifest = diag.analyze(spec, output, production=False)
    scope = {"core": "six_condition_qwen", "cross_model": {"requested": False, "evaluated": False, "input_route": None}}
    assert manifest["analysis_scope"] == scope and manifest["rag_model_order"] is None
    assert manifest["condition_order"] == list(diag.METHODS)
    assert not any(key.startswith(("cross_model/", "rag_models/")) for key in manifest["inputs"])
    summary = json.loads((output / "summary.json").read_bytes())
    assert summary["analysis_scope"] == scope and set(summary["conditions"]) == set(diag.METHODS)
    assert summary["shared_miss_source"] == "not_requested"
    assert summary["shared_miss_recovery"] == {"status": "unavailable", "requested": False, "evaluated": False, "reason": "not requested"}
    assert summary["within_qwen_complementarity"] == {
        "all_gold_groups": 9, "resolved_denominator": 7, "excluded_ambiguous": 2,
        "qlora_matched_qwen_rag_missed": 3, "qwen_rag_matched_qlora_missed": 2, "both_matched": 1}
    groups = diag.json_rows((output / "gold_group_recovery.jsonl").read_bytes())
    assert all(set(g["outcomes"]) == set(diag.METHODS) and g["rag_outcomes"] is None and g["evidence_policies"] is None for g in groups)
    diag.analyze(spec, output, production=False, verify=True)
    replay = tmp_path / "replay"
    diag.analyze(spec, replay, production=False)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == {p.name: p.read_bytes() for p in replay.iterdir()}
    with pytest.raises(diag.ComparisonError, match="overwrite"):
        diag.analyze(spec, output, production=False)


def test_common_core_results_do_not_depend_on_cross_model_inputs(data, tmp_path):
    spec, gold = data
    core, core_manifest = build(spec)
    shared_spec = copy.deepcopy(spec)
    values = [r["ObjectEntities"] for r in diag.load_predictions(spec["conditions"]["standard_rag"]["predictions"]["path"])]
    shared_spec["rag_models"] = {model: run_files(tmp_path, "rag-model-scope-" + str(i), gold, values, spec["gold"]["sha256"], model=model)
                                 for i, model in enumerate(diag.MODELS)}
    shared, shared_manifest = build(shared_spec)
    assert shared_manifest["analysis_scope"]["cross_model"] == {
        "requested": True, "evaluated": True, "input_route": "four_model_predictions"}
    assert shared_manifest["rag_model_order"] == list(diag.MODELS)
    for name in set(diag.FILES) - {"summary.json", "gold_group_recovery.jsonl"}:
        assert core[name] == shared[name], name
    def core_summary(payload):
        return {k: v for k, v in json.loads(payload).items() if k not in {"analysis_scope", "shared_miss_source", "shared_miss_recovery"}}
    assert core_summary(core["summary.json"]) == core_summary(shared["summary.json"])
    def core_groups(payload):
        return [{k: v for k, v in row.items() if k not in {"rag_outcomes", "evidence_policies"}} for row in diag.json_rows(payload)]
    assert core_groups(core["gold_group_recovery.jsonl"]) == core_groups(shared["gold_group_recovery.jsonl"])


@pytest.mark.parametrize("entry", [None, {}, False, [], {"groups": {}},
    {key: {} for key in ("upstream_archive", "groups", "queries", "summary", "manifest")}])
def test_supplied_invalid_cross_model_configuration_cannot_downgrade(data, tmp_path, entry):
    spec, _ = data
    spec["cross_model"] = entry
    output = tmp_path / "invalid"
    with pytest.raises(diag.ComparisonError):
        diag.analyze(spec, output, production=False)
    assert not output.exists()


@pytest.mark.parametrize("entry", [None, {}, False, []])
def test_supplied_invalid_four_model_configuration_cannot_downgrade(data, tmp_path, entry):
    spec, _ = data
    spec["rag_models"] = entry
    with pytest.raises(diag.ComparisonError):
        diag.analyze(spec, tmp_path / "invalid", production=False)


def test_both_optional_routes_are_rejected_even_when_empty(data):
    spec, _ = data
    spec.update(cross_model={}, rag_models={})
    with pytest.raises(diag.ComparisonError, match="Choose"):
        build(spec)


@pytest.mark.parametrize("condition", diag.METHODS)
def test_all_six_core_conditions_are_required(data, condition):
    spec, _ = data
    del spec["conditions"][condition]
    with pytest.raises(diag.ComparisonError, match="all six"):
        build(spec)


def test_bad_upstream_fingerprint_does_not_invoke_native_reconstruction(data, native_cross_bundle, tmp_path, monkeypatch):
    spec, _ = data
    archive = native_cross_bundle[0]
    spec["cross_model"] = {"upstream_archive": {"path": str(archive), "sha256": "0" * 64},
                           "groups": {}, "queries": {}, "summary": {}, "manifest": {}}
    monkeypatch.setattr(diag.cross, "_build", lambda *args: pytest.fail("Checksum failure must precede reconstruction"))
    with pytest.raises(diag.ComparisonError, match="checksum"):
        diag.analyze(spec, tmp_path / "invalid", production=False)


def test_production_upstream_pin_is_not_replaced_by_a_self_supplied_hash(native_cross_bundle, monkeypatch):
    archive, digest, _, _, gold, _ = native_cross_bundle
    spec = {"cross_model": {"upstream_archive": {"path": str(archive), "sha256": digest},
                            "groups": {}, "queries": {}, "summary": {}, "manifest": {}}}
    monkeypatch.setattr(diag.cross, "_build", lambda *args: pytest.fail("Wrong production archive must be rejected"))
    with pytest.raises(diag.ComparisonError, match="upstream archive pin"):
        diag.shared_groups(spec, {}, gold, "a" * 64, None, None, {}, True)


@pytest.mark.parametrize("field", ["summary", "manifest", "configuration"])
def test_strict_verification_rejects_rehashed_scope_contradictions(data, tmp_path, field):
    spec, _ = data
    output = tmp_path / "scope"
    diag.analyze(spec, output, production=False)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if field == "summary":
        p = output / "summary.json"
        value = json.loads(p.read_bytes())
        value["analysis_scope"]["cross_model"].update(requested=True, evaluated=True)
        p.write_bytes(encoded(value))
        manifest["outputs"][p.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
    elif field == "manifest":
        manifest["analysis_scope"]["cross_model"].update(requested=True, evaluated=True)
    else:
        manifest["configuration"]["cross_model"] = {}
    manifest_path.write_bytes(encoded(manifest))
    with pytest.raises(diag.ComparisonError, match="reconstruction"):
        diag.analyze(spec, output, production=False, verify=True)
