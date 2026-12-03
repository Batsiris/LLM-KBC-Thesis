"""CPU-only synthetic archives, never the real validation transfer bundle."""

import copy
import gzip
import io
import json
import subprocess
import sys
import tarfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_kbc import rag_error_analysis as audit
from llm_kbc._vendor.lm_kbc_2026 import evaluate as official


def encoded(value):
    return audit.corpus._json_bytes(value)


def lines(rows):
    return b"".join(encoded(row) for row in rows)


def row(objects, subject, relation="countryLandBordersCountry"):
    return {"SubjectEntity": subject, "Relation": relation, "ObjectEntities": objects}


def tar_bytes(files, special=None):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name, data in sorted(files.items()):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
        if special is not None:
            archive.addfile(special)
    return gzip.compress(stream.getvalue(), mtime=0)


def checksums(files):
    return "".join(f"{audit.corpus._sha256(data)}  ./{name}\n" for name, data in sorted(files.items())).encode()


def reseal(files):
    """Rehash dependencies, so adversarial tests reach semantic validation."""
    prefix = "inference/predictions.jsonl"
    m = json.loads(files[prefix + ".metadata.json"])
    binding = m["rag"]
    m["output_sha256"] = audit.corpus._sha256(files[prefix])
    m["experiment_identity_sha256"] = audit.rag_inference._experiment(
        binding, audit.rag_inference._run_config(binding), m)
    files[prefix + ".metadata.json"] = encoded(m)
    completion = {"schema_version": "rag-inference-v1", "status": "complete",
        "artifact_role": "standard_rag_predictions", "packing_identity_sha256": audit.PACKING_ID,
        "experiment_identity_sha256": m["experiment_identity_sha256"],
        "ordered_inputs_sha256": audit.corpus._sha256(encoded(binding["ordered_inputs"])),
        "model_profile": binding["selected_tokenizer"]["profile"],
        "record_count": len(binding["ordered_inputs"]),
        "files": {"predictions" + s: audit._fingerprint(files[prefix + s]) for s in audit.rag_inference.SUFFIXES}}
    files[prefix + ".manifest.json"] = encoded(completion)
    completion_hash = audit.corpus._sha256(files[prefix + ".manifest.json"])
    files["evaluation/verification.json"] = encoded({"verification": "tokenizer-backed/output",
        "predictions": audit._rows(files[prefix], "fixture"), "metadata": m, "completion_sha256": completion_hash})
    if "evaluation/report.json" in files:
        report = json.loads(files["evaluation/report.json"])
        report.update(completion_sha256=completion_hash, prediction_sha256=m["output_sha256"])
        report["evaluation"]["metadata"]["predictions"]["sha256"] = m["output_sha256"]
        files["evaluation/report.json"] = encoded(report)


def synthetic_run(gold, responses, profile, gold_hash):
    source_hashes, _ = audit._experiment_sources()
    model = profile["model"]
    inputs = [{"input_index": i, "SubjectEntity": r["SubjectEntity"], "Relation": r["Relation"],
        "context_record_sha256": audit.corpus._sha256(f"context{i}".encode()),
        "messages_sha256": audit.corpus._sha256(f"messages{i}".encode()),
        "input_tokens": i + 10, "input_ids_sha256": audit.corpus._sha256(f"tokens{i}{model}".encode())}
        for i, r in enumerate(gold, 1)]
    native = profile["backend"] == "mistral-common"
    serialization = dict(resolved_revision=profile["revision"], context_limit=4096,
        model_type=audit.rag_inference.bench.TARGETS[model][0], architectures=["Synthetic"],
        loading_class=audit.rag_inference.bench.TARGETS[model][1],
        chat_template=None if native else "synthetic template", chat_backend=profile["backend"],
        chat_template_sha256=None if native else audit.corpus._sha256(b"synthetic template"),
        tokenizer_file_sha256="a" * 64 if native else None,
        chat_template_configuration={"tokenize": True, "truncation": False, "add_generation_prompt": True},
        special_tokens_map={}, special_token_ids={"bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 2},
        tokenizer_class="SyntheticTokenizer", tokenizer_model_max_length=4096)
    if profile["thinking"] != "default":
        serialization["chat_template_configuration"]["enable_thinking"] = profile["thinking"] == "enabled"
    assets = {"config.json": {"sha256": "a" * 64, "bytes": 1}}
    if native:
        assets["tekken.json"] = {"sha256": "a" * 64, "bytes": 1}
    binding = dict(packing_identity_sha256=audit.PACKING_ID,
        context_files={k: {"sha256": "b" * 64, "bytes": 1} for k in ("contexts", "manifest")},
        upstream={"fixture": "synthetic, no actual evidence"}, packing_implementation_sha256={},
        packing_library_versions={"fixture": "synthetic"}, ordered_inputs=inputs,
        selected_tokenizer={"profile": profile, "assets": assets, "serialization": serialization})
    raw, failures, predictions, numeric = [], [], [], 0
    for i, (g, text) in enumerate(zip(gold, responses, strict=True), 1):
        head = {"input_line": i, "SubjectEntity": g["SubjectEntity"], "Relation": g["Relation"], "response": text}
        try:
            values, normalized = audit._parse_response(text)
        except audit.InferenceError as error:
            values, status, reason = [], "parse_failed", str(error)
            failures.append({**head, "error": reason})
        else:
            status, reason = "valid", None
            numeric += normalized
        predictions.append(row(values, g["SubjectEntity"], g["Relation"]))
        raw.append({**head, "parsing_status": status, "error": reason})
    config = audit.rag_inference._run_config(binding)
    quant = None
    if profile["quantization"] == "nf4":
        quant = dict(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype="bfloat16")
    if profile["quantization"] == "fp8-dequantize":
        quant = dict(quant_method="fp8",activation_scheme="static",weight_block_size=None,dequantize=True)
    metadata = {**serialization, "model_id": model, "rag": binding, "schema_version": "rag-inference-v1", "status": "complete",
        "source": {"commit": audit.SOURCE_COMMIT, "files_sha256": source_hashes, "working_tree_dirty": True},
        "configuration": asdict(config), "requested_revision": profile["revision"], "resolved_revision": profile["revision"],
        "loaded_model_revision": profile["revision"], "dtype": profile["dtype"], "thinking": profile["thinking"],
        "seed": 0, "loading_class": serialization["loading_class"], "shots": 0,
        "determinism": "strict", "attention_implementation": "eager", "batch_size": 1,
        "deterministic_algorithms": True, "tf32": False, "model_cache_only": True,
        "loaded_model_type": serialization["model_type"], "quantization": quant,
        "loaded_in_4bit": profile["quantization"] == "nf4", "model_load_seconds": 1.0,
        "prompt_version": audit.rag_inference.context.PROMPT_VERSION,
        "parse_failure_policy": "parse-failure-as-abstention-v1", "versions": {"fixture": "synthetic"},
        "generation": {"do_sample": False, "num_beams": 1, "num_return_sequences": 1, "max_new_tokens": 512,
                       "use_cache": True, "eos_token_id": 2, "pad_token_id": 2},
        "generation_input_verification": [{k: r[k] for k in ("messages_sha256", "input_tokens", "input_ids_sha256")} for r in inputs],
        "output": "/archived/synthetic/predictions.jsonl", "inference_runtime_seconds": 1.0,
        "selection": {"strategy": "all_packed_records_in_order", "records": len(gold)},
        "total_inputs": len(gold), "processed_records": len(gold), "valid_records": len(gold) - len(failures),
        "parse_failures": len(failures), "format_validity_rate": (len(gold) - len(failures)) / len(gold),
        "numeric_normalized_responses": numeric}
    if profile["quantization"] == "fp8-dequantize":
        metadata["checkpoint_quantization"] = {k:v for k,v in quant.items() if k != "dequantize"}
    prefix = "inference/predictions.jsonl"
    files = {prefix: lines(predictions), prefix + ".raw.jsonl": lines(raw),
        prefix + ".failures.jsonl": lines(failures), prefix + ".metadata.json": encoded(metadata),
        "source_commit.txt": (audit.SOURCE_COMMIT + "\n").encode(),
        "evaluation/evaluation-1.err": b"", "evaluation/evaluation-1.out": b"synthetic\n",
        "logs/rag-1_0.err": b"", "logs/rag-1_0.out": b"synthetic\n"}
    reseal(files)
    meta = json.loads(files[prefix + ".metadata.json"])
    completion_hash = audit.corpus._sha256(files[prefix + ".manifest.json"])
    scores = official.evaluate_per_sr_pair(predictions, gold, official.RELATION_TYPE, 0.05)
    macro = official.macro_average_per_relation(scores)
    micro = official.micro_average_per_relation(scores)
    metrics = {k: {**macro[k], **micro[k]} for k in macro}
    _, provenance = audit._official()
    files["evaluation/report.json"] = encoded({"evaluation": {"benchmark": "lm-kbc-2026", "split": "val",
        "overall": metrics["*** All Relations ***"],
        "per_relation": {k: v for k, v in metrics.items() if k != "*** All Relations ***"},
        "metadata": {"upstream": provenance, "tolerance": 0.05, "evaluated_pairs": len(gold),
            "gold": {"path": "/archived/val.jsonl", "sha256": gold_hash, "input_records": len(gold)},
            "predictions": {"path": metadata["output"], "sha256": meta["output_sha256"], "input_records": len(gold)}}},
        "completion_sha256": completion_hash, "prediction_sha256": meta["output_sha256"], "gold_sha256": gold_hash,
        "model_id": model, "packing_identity_sha256": audit.PACKING_ID,
        "format_validity_rate": metadata["format_validity_rate"], "inference_runtime_seconds": 1.0})
    return files


@pytest.fixture
def prepared(tmp_path):
    gold = [row([["Québec", "QC"]], "Unicode Ω"), row([["City"]], "complete", "personHasCityOfDeath"),
        row([["France"], ["Spain"]], "partial"), row([["NYSE"]], "wrong", "companyTradesAtStockExchange"),
        row([], "empty", "awardWonBy"), row([["Winner"]], "missing", "awardWonBy"),
        row([], "extra"), row([["104.4", "999"]], "numeric", "hasArea"),
        row([], "failed_empty", "hasCapacity"), row([["418"]], "failed_nonempty", "hasCapacity"),
        row([["X", "Z"], ["Y", "Z"]], "shared"),
        row([[f"Winner{i}"] for i in range(101)], "large_award", "awardWonBy")]
    responses = ['["QC", "qc", "Québec"]', '["City"]', '["France"]', '["wrong"]', '[]', '[]',
                 '["Extra"]', '[104.40]', '24522⟩', '[418', '["Z"]', '["Winner0"]']
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    gold_path = gold_dir / "val.jsonl"
    gold_path.write_bytes(lines(gold))
    gold_hash = audit.corpus._sha256(gold_path.read_bytes())
    _, profiles = audit._experiment_sources()
    payloads = [synthetic_run(gold, responses, p, gold_hash) for p in profiles]

    def build(*, payload_edit=None, nested_edit=None, outer_edit=None):
        outer = {}
        for i, original in enumerate(payloads):
            files = copy.deepcopy(original)
            if payload_edit is not None and i == 0:
                payload_edit(files)
            data = tar_bytes(files)
            if nested_edit is not None and i == 0:
                data = nested_edit(data)
            name = f"model{i}/run.tar.gz"
            outer[name] = data
            outer[name + ".sha256"] = f"{audit.corpus._sha256(data)}  run.tar.gz\n".encode()
            outer[f"model{i}/SHA256SUMS"] = checksums(files)
        if outer_edit is not None:
            outer_edit(outer)
        bundle = tmp_path / "bundle.tar.gz"
        bundle.write_bytes(tar_bytes(outer))
        checksum = tmp_path / "bundle.tar.gz.sha256"
        bundle_hash = audit.corpus._sha256(bundle.read_bytes())
        checksum.write_bytes(f"{bundle_hash}  bundle.tar.gz\n".encode())
        return dict(bundle_path=bundle, checksum_path=checksum, gold_path=gold_path, output_dir=tmp_path / "analysis",
            expected_bundle_sha256=bundle_hash, expected_gold_sha256=gold_hash, expected_records=len(gold))

    return SimpleNamespace(gold=gold, responses=responses, profiles=profiles, payloads=payloads, build=build)


def read_queries(output):
    return audit._rows((output / "queries.jsonl").read_bytes(), "queries")


def mutate_json(files, path, change, *, seal=True):
    obj = json.loads(files[path])
    change(obj)
    files[path] = encoded(obj)
    if seal:
        reseal(files)


def test_complete_analysis_and_official_parity(prepared):
    args = prepared.build()
    originals = {p: p.read_bytes() for p in (args["bundle_path"], args["checksum_path"], args["gold_path"])}
    summary = audit.analyze(**args)
    assert summary["unique_dataset_queries"] == 12
    assert summary["model_count"] == 4
    assert summary["model_query_instances"] == 48
    assert summary["pooled_diagnostics"]["parsing_statuses"]["parse_failure_abstention"]["numerator"] == 8
    rows = read_queries(args["output_dir"])
    assert {r["primary_category"] for r in rows} == set(audit.CATEGORIES)
    first = rows[:12]
    assert first[0]["score"]["total_pred"] == 2
    assert first[0]["normalized_duplicate_occurrences"] == 1
    assert first[0]["exact_duplicate_occurrences"] == 0
    assert first[7]["numeric_normalized"] is True
    assert first[7]["score"]["tp"] == 1
    assert first[8]["score"]["p"] == first[8]["score"]["r"] == first[8]["score"]["f1"] == 1
    assert first[8]["parsing_status"] == "parse_failure_abstention"
    assert first[8]["raw_response_sha256"] == audit.corpus._sha256('24522⟩'.encode())
    assert first[4]["parsing_status"] == "parsed_empty"
    assert tuple(first[4]["score"][k] for k in ("p","r","f1")) == (1,1,1)
    assert tuple(first[5]["score"][k] for k in ("p","r","f1")) == (1,0,0)
    assert tuple(first[6]["score"][k] for k in ("p","r","f1")) == (0,1,0)
    assert first[9]["unclosed_array_observation"] is True
    assert all(r["token_budget_exhaustion"] is None for r in rows)
    assert first[10]["score"]["tp"] == 1
    assert not any("matched_objects" in r for r in rows)
    for profile, files in zip(prepared.profiles, prepared.payloads):
        report = json.loads(files["evaluation/report.json"])["evaluation"]
        group = summary["per_model"][profile["model"]]
        assert group["overall"]["official_metrics"]["*** All Relations ***"] == report["overall"]
        assert group["by_gold_cardinality"]["6-20"]["format_validity"]["value"] is None
        assert group["by_gold_cardinality"]["6-20"]["official_metrics"] is None
        assert sum(v["model_query_instances"] for v in group["by_primary_category"].values()) == 12
    manifest = audit.load_analysis(args["output_dir"])
    assert manifest["local_verification"] == "archive_level_only"
    assert all(x["source"]["working_tree_dirty"] is True for x in manifest["experiments"].values())
    assert set(p.name for p in args["output_dir"].iterdir()) == {"queries.jsonl", "summary.json", "manifest.json"}
    assert all(p.read_bytes() == b for p, b in originals.items())


@pytest.mark.parametrize("g,p,t,category", [(1,1,1,0),(2,1,1,1),(1,2,1,1),(1,1,0,2),(0,0,0,3),(1,0,0,4),(0,1,0,5)])
def test_six_categories(g, p, t, category):
    assert audit.classify(g, p, t) == audit.CATEGORIES[category]


@pytest.mark.parametrize("values", [(-1,0,0),(0,0,1),(1,1,2),(True,1,1),(1.0,1,1)])
def test_invalid_counts(values):
    with pytest.raises(audit.AnalysisError):
        audit.classify(*values)


@pytest.mark.parametrize("n,b", [(0,"0"),(1,"1"),(2,"2-5"),(5,"2-5"),(6,"6-20"),(20,"6-20"),
                                  (21,"21-100"),(100,"21-100"),(101,"101+"),(1000,"101+")])
def test_cardinality_boundaries(n, b):
    assert audit.cardinality_bin(n) == b


@pytest.mark.parametrize("n", [-1,False,1.2,"1",None])
def test_invalid_cardinality(n):
    with pytest.raises(audit.AnalysisError):
        audit.cardinality_bin(n)


def test_numeric_order_and_upstream_edge_cases(prepared):
    # Two compatible gold ranges; first-fit greedy intentionally loses one TP.
    gold = [row([["100"],["108"]], "N", "hasArea"), row([["0"]], "Z", "hasCapacity"),
            row([["100","999"]], "A", "hasArea"), row([["100"]], "D", "hasArea")]
    _, profile_list = audit._experiment_sources()
    gold_hash = audit.corpus._sha256(lines(gold))
    files = synthetic_run(gold, ['["104","100"]','["0"]','["999"]','["-100","100"]'], profile_list[0], gold_hash)
    hashes, profiles = audit._experiment_sources()
    _, provenance = audit._official()
    result = audit._validate_run(files, gold, gold_hash, official, provenance, hashes, {p['model']:p for p in profiles})[1]
    assert [r["score"]["tp"] for r in result] == [1,0,0,0]
    files2 = synthetic_run(gold, ['["100","104"]','["0"]','["999"]','["-100","100"]'], profile_list[0], gold_hash)
    result2 = audit._validate_run(files2, gold, gold_hash, official, provenance, hashes, {p['model']:p for p in profiles})[1]
    assert result2[0]["score"]["tp"] == 2
    assert result[-1]["score"]["total_pred"] == 1


@pytest.mark.parametrize("gold_values,prediction,tp", [
    ([["X","Z"],["Y","Z"]], '["Z","X"]', 2),
    ([["Québec","QC"]], '["QC","QC","qc"]', 1),
    ([["-100"]], '["900"]', 1),  # Preserve upstream's signed denominator.
    ([["100"]], '["NaN","Infinity","105.01"]', 0),
    ([["100"]], '["95"]', 1),
    ([["100"]], '["1e2"]', 1),
])
def test_alias_maximum_matching_duplicates_and_numeric_edges(gold_values, prediction, tp):
    numeric = gold_values[0][0] not in {"X", "Québec"}
    gold = [row(gold_values, "Synthetic", "hasArea" if numeric else "countryLandBordersCountry")]
    hashes, profiles = audit._experiment_sources()
    gold_hash = audit.corpus._sha256(lines(gold))
    files = synthetic_run(gold,[prediction],profiles[0],gold_hash)
    _, provenance = audit._official()
    result = audit._validate_run(files,gold,gold_hash,official,provenance,hashes,{p['model']:p for p in profiles})[1][0]
    assert result["score"]["tp"] == tp
    if gold_values[0][0] == "Québec":
        assert result["exact_duplicate_occurrences"] == 1
        assert result["normalized_duplicate_occurrences"] == 2
        assert result["raw_prediction_count"] == 3


@pytest.mark.parametrize("kind", ["missing","extra","duplicate","order","type"])
def test_prediction_identity_and_schema_rejected(prepared, kind):
    def edit(files):
        p = "inference/predictions.jsonl"
        rows = audit._rows(files[p], "fixture")
        if kind == "missing": rows.pop()
        if kind == "extra": rows.append(row([], "unexpected"))
        if kind == "duplicate": rows[-1] = rows[0]
        if kind == "order": rows[0], rows[1] = rows[1], rows[0]
        if kind == "type": rows[0]["ObjectEntities"] = [False]
        files[p] = lines(rows)
        reseal(files)
    args = prepared.build(payload_edit=edit)
    with pytest.raises(audit.AnalysisError): audit.analyze(**args)
    assert not args["output_dir"].exists()


@pytest.mark.parametrize("kind", ["raw_order","raw_status","raw_error","raw_response","raw_missing", "failures_missing", "failures_error", "counter", "prediction_hash", "completion", "verification"])
def test_rehashed_raw_and_completion_contradictions(prepared, kind):
    def edit(files):
        p = "inference/predictions.jsonl"
        raw = audit._rows(files[p + ".raw.jsonl"], "fixture")
        failures = audit._rows(files[p + ".failures.jsonl"], "fixture")
        if kind == "raw_order": raw[0], raw[1] = raw[1], raw[0]
        if kind == "raw_status": raw[0]["parsing_status"] = "parse_failed"
        if kind == "raw_error": raw[8]["error"] = "different error"
        if kind == "raw_response": raw[0]["response"] = '["changed"]'
        if kind == "raw_missing": raw.pop()
        if kind == "failures_missing": failures.pop()
        if kind == "failures_error": failures[0]["error"] = "different error"
        files[p + ".raw.jsonl"] = lines(raw)
        files[p + ".failures.jsonl"] = lines(failures)
        if kind == "counter": mutate_json(files, p + ".metadata.json", lambda m: m.update(valid_records=0))
        reseal(files)
        if kind == "prediction_hash": mutate_json(files,p + ".metadata.json",lambda m:m.update(output_sha256="0"*64),seal=False)
        if kind == "completion": mutate_json(files,p + ".manifest.json",lambda m:m.update(record_count=1),seal=False)
        if kind == "verification": mutate_json(files,"evaluation/verification.json",lambda v:v.update(predictions=[]),seal=False)
    args = prepared.build(payload_edit=edit)
    with pytest.raises(audit.AnalysisError): audit.analyze(**args)
    assert not args["output_dir"].exists()


@pytest.mark.parametrize("field,value", [("model_id","other/model"),("resolved_revision","0"*40),
    ("requested_revision","main"),("prompt_version","wrong"),("status","incomplete"),
    ("parse_failure_policy","repair"),("shots",3),("seed",1),("loading_class","AutoModelForCausalLM")])
def test_model_and_run_provenance(prepared, field, value):
    args = prepared.build(payload_edit=lambda f: mutate_json(f,"inference/predictions.jsonl.metadata.json",lambda m:m.update({field:value})))
    with pytest.raises(audit.AnalysisError): audit.analyze(**args)


@pytest.mark.parametrize("kind", ["source_commit","source_hash","packing","profile","input_identity","input_hash","actual_input","shared_binding"])
def test_rehashed_provenance_mismatches(prepared, kind):
    def edit(files):
        def mutate(m):
            if kind == "source_commit": m["source"]["commit"] = "0" * 40
            if kind == "source_hash": m["source"]["files_sha256"]["zero_shot.py"] = "0" * 64
            if kind == "packing": m["rag"]["packing_identity_sha256"] = "0" * 64
            if kind == "profile": m["rag"]["selected_tokenizer"]["profile"]["revision"] = "0" * 40
            if kind == "input_identity": m["rag"]["ordered_inputs"][0]["SubjectEntity"] = "other"
            if kind == "input_hash": m["rag"]["ordered_inputs"][0]["messages_sha256"] = "bad"
            if kind == "actual_input": m["generation_input_verification"][0]["input_tokens"] = 1
            if kind == "shared_binding": m["rag"]["upstream"] = {"fixture":"different"}
        mutate_json(files,"inference/predictions.jsonl.metadata.json",mutate)
    args = prepared.build(payload_edit=edit)
    with pytest.raises(audit.AnalysisError): audit.analyze(**args)


@pytest.mark.parametrize("kind", ["overall","per_relation","tolerance","gold_hash","upstream","split","count","huge_metric","boolean_metric"])
def test_report_disagreement_blocks_publication(prepared, kind):
    def edit(files):
        def mutate(r):
            e = r["evaluation"]
            if kind == "overall": e["overall"]["macro-f1"] += 1e-15
            if kind == "per_relation": e["per_relation"]["hasArea"]["micro-r"] += 1e-15
            if kind == "tolerance": e["metadata"]["tolerance"] = 0.1
            if kind == "gold_hash": e["metadata"]["gold"]["sha256"] = "0" * 64
            if kind == "upstream": e["metadata"]["upstream"]["commit"] = "0" * 40
            if kind == "split": e["split"] = "test"
            if kind == "count": e["metadata"]["evaluated_pairs"] = 1
            if kind == "huge_metric": e["overall"]["macro-f1"] = 10 ** 400
            if kind == "boolean_metric": e["overall"]["macro-f1"] = False
        mutate_json(files,"evaluation/report.json",mutate,seal=False)
    args = prepared.build(payload_edit=edit)
    with pytest.raises(audit.AnalysisError): audit.analyze(**args)
    assert not args["output_dir"].exists()


@pytest.mark.parametrize("path", ["../escape","/absolute","C:/drive","a\\b","AUX.txt","trailing.","bad\nname"])
def test_unsafe_archive_members(prepared, path):
    args = prepared.build(nested_edit=lambda data: tar_bytes({path:b"bad"}))
    with pytest.raises(audit.AnalysisError): audit.analyze(**args)


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE,tarfile.LNKTYPE,tarfile.CHRTYPE,tarfile.FIFOTYPE])
def test_links_and_special_archive_entries(prepared, kind):
    member = tarfile.TarInfo("unsafe")
    member.type = kind
    member.linkname = "elsewhere" if kind in (tarfile.SYMTYPE,tarfile.LNKTYPE) else ""
    args = prepared.build(nested_edit=lambda data: tar_bytes({}, special=member))
    with pytest.raises(audit.AnalysisError): audit.analyze(**args)


@pytest.mark.parametrize("kind", ["outer_hash","sidecar","nested_hash","payload_hash","missing_payload","extra_payload","bad_tar","missing_model","duplicate_model","json","duplicate_json_keys"])
def test_archive_integrity(prepared, kind):
    if kind == "duplicate_model": prepared.payloads[1] = copy.deepcopy(prepared.payloads[0])
    def payload_edit(files):
        if kind == "missing_payload": files.pop("logs/rag-1_0.err")
        if kind == "extra_payload": files["credentials.txt"] = b"synthetic placeholder"
        if kind == "json": files["inference/predictions.jsonl.metadata.json"] = b"{"
        if kind == "duplicate_json_keys": files["inference/predictions.jsonl.metadata.json"] = b'{"model_id":"a","model_id":"b"}'
    def outer_edit(files):
        if kind == "nested_hash": files["model0/run.tar.gz.sha256"] = b"0"*64 + b"  run.tar.gz\n"
        if kind == "payload_hash": files["model0/SHA256SUMS"] = files["model0/SHA256SUMS"].replace(files["model0/SHA256SUMS"][:64],b"0"*64,1)
        if kind == "missing_model":
            for k in list(files):
                if k.startswith("model0/"): del files[k]
    args = prepared.build(payload_edit=payload_edit, outer_edit=outer_edit,
                          nested_edit=(lambda data:b"not a gzip archive") if kind == "bad_tar" else None)
    if kind == "outer_hash": args["bundle_path"].write_bytes(b"corrupt")
    if kind == "sidecar": args["checksum_path"].write_bytes(b"malformed")
    with pytest.raises(audit.AnalysisError): audit.analyze(**args)
    assert not args["output_dir"].exists()


@pytest.mark.parametrize("kind", ["hash","duplicate","malformed","unsupported","wrong_name","count"])
def test_gold_validation(prepared, kind):
    args = prepared.build()
    p = args["gold_path"]
    if kind == "hash": args["expected_gold_sha256"] = "0" * 64
    if kind in ("duplicate","malformed","unsupported"):
        rows = copy.deepcopy(prepared.gold)
        if kind == "duplicate": rows[-1] = rows[0]
        if kind == "malformed": rows[0]["ObjectEntities"] = [[]]
        if kind == "unsupported": rows[0]["Relation"] = "other"
        p.write_bytes(lines(rows))
        args["expected_gold_sha256"] = audit.corpus._sha256(p.read_bytes())
    if kind == "wrong_name": args["gold_path"] = p.with_name("other.jsonl")
    if kind == "count": args["expected_records"] = 475
    with pytest.raises(audit.AnalysisError): audit.analyze(**args)


def test_determinism_paths_no_overwrite_and_corruption(prepared, tmp_path):
    args = prepared.build()
    audit.analyze(**args)
    first = {p.name:p.read_bytes() for p in args["output_dir"].iterdir()}
    with pytest.raises(audit.AnalysisError,match="overwrite"): audit.analyze(**args)
    second = tmp_path / "second"
    audit.analyze(**{**args,"output_dir":second})
    assert first == {p.name:p.read_bytes() for p in second.iterdir()}
    assert str(tmp_path).encode() not in b"".join(first.values())
    (second / "queries.jsonl").write_bytes(b"tamper")
    with pytest.raises(audit.AnalysisError,match="fingerprint"): audit.load_analysis(second)


@pytest.mark.parametrize("failure_at", [1,2,3])
def test_interrupted_publication_has_no_completion(prepared, monkeypatch, failure_at):
    args = prepared.build()
    publish = audit.corpus._publish
    calls = []
    def interrupted(path, content):
        calls.append(path.name)
        if len(calls) == failure_at: raise KeyboardInterrupt()
        publish(path,content)
    monkeypatch.setattr(audit.corpus,"_publish",interrupted)
    with pytest.raises(KeyboardInterrupt): audit.analyze(**args)
    assert not (args["output_dir"] / "manifest.json").exists()
    with pytest.raises(audit.AnalysisError,match="Incomplete"): audit.load_analysis(args["output_dir"])


def test_changed_input_before_publication(prepared, monkeypatch):
    args = prepared.build()
    summarize = audit._summary
    def changed(*a):
        result = summarize(*a)
        args["gold_path"].write_bytes(args["gold_path"].read_bytes()+b" ")
        return result
    monkeypatch.setattr(audit,"_summary",changed)
    with pytest.raises(audit.AnalysisError,match="changed"): audit.analyze(**args)
    assert not args["output_dir"].exists()


def test_cli_help_and_controlled_error(prepared, capsys):
    with pytest.raises(SystemExit) as result: audit.main(["--help"])
    assert result.value.code == 0
    args = prepared.build()
    with pytest.raises(SystemExit) as result:
        audit.main(["--bundle",str(args["bundle_path"]),"--checksum",str(args["checksum_path"]),
                    "--gold",str(args["gold_path"]),"--output",str(args["output_dir"])])
    assert result.value.code == 2  # CLI refuses fixture hashes instead of weakening production pins.
    assert "Traceback" not in capsys.readouterr().err
    assert not args["output_dir"].exists()


def test_help_never_imports_gpu_or_evaluation_dependencies():
    script = """
import sys
from llm_kbc import rag_error_analysis
assert not {'torch', 'transformers', 'pandas'} & sys.modules.keys()
rag_error_analysis.main(['--help'])
"""
    result = subprocess.run([sys.executable,"-B","-c",script],capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    assert "--bundle" in result.stdout


@pytest.mark.parametrize("names", [("a","a"),("A","a"),("a","a/b"),("a/b","a")])
def test_duplicate_and_colliding_archive_paths(names):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer,mode="w") as archive:
        for name in names:
            member = tarfile.TarInfo(name)
            member.size = 1
            archive.addfile(member,io.BytesIO(b"x"))
    with pytest.raises(audit.AnalysisError): audit._archive(gzip.compress(buffer.getvalue()),"synthetic")


def test_archive_expansion_bound_includes_extended_headers(monkeypatch):
    data = tar_bytes({"long"*100:b"content"})
    monkeypatch.setattr(audit,"MAX_EXPANDED",1024)
    with pytest.raises(audit.AnalysisError,match="expansion limit"): audit._archive(data,"synthetic")


@pytest.mark.parametrize("field,value", [("attention_implementation","sdpa"),("batch_size",2),
    ("deterministic_algorithms",False),("tf32",True),("loaded_model_type","other"),
    ("quantization",{}),("loaded_in_4bit",True),("model_cache_only",False),
    ("chat_template","different"),("inference_runtime_seconds",-1)])
def test_recorded_runtime_contradictions(prepared,field,value):
    args = prepared.build(payload_edit=lambda f:mutate_json(f,"inference/predictions.jsonl.metadata.json",lambda m:m.update({field:value})))
    with pytest.raises(audit.AnalysisError): audit.analyze(**args)


@pytest.mark.parametrize("model_index,field,value", [(1,"dequantize",False),(1,"quant_method","nf4"),
    (3,"bnb_4bit_use_double_quant",False),(3,"bnb_4bit_compute_dtype","float16")])
def test_recorded_quantization_contradictions(prepared,model_index,field,value):
    files = prepared.payloads[model_index]
    mutate_json(files,"inference/predictions.jsonl.metadata.json",lambda m:m["quantization"].update({field:value}))
    with pytest.raises(audit.AnalysisError): audit.analyze(**prepared.build())


def test_no_missing_git_object_fetch(monkeypatch):
    calls = []
    def failed(command,**kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(128,command)
    monkeypatch.setattr(audit.subprocess,"check_output",failed)
    with pytest.raises(audit.AnalysisError,match="no fetch"): audit._git("show","missing:source.py")
    assert len(calls) == 1 and "fetch" not in calls[0]
