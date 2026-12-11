"""Offline, retrospective QLoRA-05 comparison; no inference, repair or new matching."""

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import random
import subprocess
from collections import Counter
from pathlib import Path

from . import evidence_corpus as corpus, rag_error_analysis as parent
from . import rag_object_diagnostics as objects, rag_cross_model_diagnostics as cross
from .dataset_inspector import load_jsonl, DatasetError
from .prediction_io import load_predictions
from .zero_shot import _parse_response, InferenceError

VERSION = "qlora-comparison-v2"
MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
ADAPTER = "c4e2f9b6a285a46d9bd0689c1745dd95945ba95d8b2040627f7363982a10abf1"
PREDICTIONS = "66a9d8ef06b79bc93c7f600080c02c2fbc65ce1f7b1c62abbbec409942c1edf1"
REPORT = "16adc357e7f064bd74da779691f81d286381b455cfe7bb69edcb10a74b3f44a9"
METHODS = ("zero_shot", "few_shot_3", "few_shot_5", "qlora", "standard_rag", "empty_evidence_rag")
MODELS = (MODEL, "mistralai/Ministral-3-14B-Instruct-2512", "ibm-granite/granite-4.1-8b", "google/gemma-4-31B-it")
FILES = ("summary.json", "overall_comparison.csv", "per_relation_comparison.csv",
         "per_query_diagnostics.jsonl", "gold_group_recovery.jsonl", "configuration_audit.json", "numerical_diagnostics.json")
ALL = "*** All Relations ***"
LIMIT = 64 * 1024 * 1024  # Individual prediction/log/report inputs, not evidence corpora.
LIMITATIONS = [
    "Retrospective validation analysis; no official test access or deployable ensemble performance.",
    "Official row-macro scoring, numeric first-alias/ordered-greedy/zero/signed-denominator quirks are preserved.",
    "String ambiguous attribution is not resolved by choosing one matching witness; recovery bounds may not be jointly attainable.",
    "Oracle counts describe observed gold-group coverage, not merged-prediction precision, recall or F1.",
    "Lexical evidence coverage is not semantic support, factual correctness or causal retrieval/generation attribution.",
    "High cardinality and awardWonBy are confounded. Excluding awards is a secondary view only.",
    "Raw malformed text alone does not establish token-budget exhaustion, repetition causes or factual hallucination.",
    "Checksums validate trusted artifacts, not historical execution authenticity; dirty-flag causes remain unverified.",
    "No native tokenizer/evidence/model replay. Missing recorded runtime fields remain unverified.",
    "Paired bootstrap samples queries, not independent trained adapters, seeds or datasets.",
]


class ComparisonError(ValueError):
    """Incomplete, incompatible or inconsistent comparative artifacts."""


def require(condition, message):
    if not condition:
        raise ComparisonError(message)


def encoded(value):
    return corpus._json_bytes(value)


def read_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ComparisonError(f"Non-finite JSON: {value}")))


def asset(spec, inputs, label):
    require(isinstance(spec, dict) and set(spec) == {"path", "sha256"}, f"{label}: require path and trusted sha256")
    require(parent._hash(spec["sha256"]), f"{label}: malformed SHA256")
    path = Path(spec["path"]).expanduser().absolute()
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= LIMIT, f"{label}: missing/oversized/nonregular input")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    require(digest == spec["sha256"], f"{label}: checksum mismatch")
    inputs[label] = {"path": str(path), "sha256": digest, "bytes": len(data)}
    return path, data


def json_rows(data):
    return [read_json(line) for line in data.decode("utf-8").splitlines()]


def aligned(rows, identities, label):
    require(all(isinstance(row, dict) for row in rows), f"{label}: expected JSON objects")
    actual = [(row.get("SubjectEntity"), row.get("Relation")) for row in rows]
    require(len(actual) == len(set(actual)), f"{label}: duplicate identities")
    require(actual == identities, f"{label}: missing/unexpected/reordered identities")


def report_check(report, scores, official, provenance, gold_sha, prediction_sha, count):
    evaluation = report.get("evaluation", report)
    require(evaluation["benchmark"] == "lm-kbc-2026" and evaluation["split"] == "val", "Evaluation benchmark/split mismatch")
    meta = evaluation["metadata"]
    require(meta["upstream"] == provenance and meta["tolerance"] == 0.05, "Official evaluator provenance mismatch")
    require(meta["evaluated_pairs"] == count, "Evaluation record count mismatch")
    for key, digest in (("gold", gold_sha), ("predictions", prediction_sha)):
        require(meta[key]["sha256"] == digest and meta[key]["input_records"] == count, f"Evaluation {key} binding mismatch")
    metrics = parent._metrics(scores, official)
    parent._check_metrics(evaluation["overall"], metrics[ALL], "overall")
    relations = {key: value for key, value in metrics.items() if key != ALL}
    require(evaluation["per_relation"].keys() == relations.keys(), "Evaluation relation inventory mismatch")
    for relation, values in relations.items():
        parent._check_metrics(evaluation["per_relation"][relation], values, relation)
    return metrics


def run_input(name, spec, gold, gold_sha, official, provenance, inputs, *, model=MODEL, production=True):
    require(isinstance(spec, dict) and not set(spec) - {"predictions", "report", "metadata", "raw", "failures", "completion"}, "Unknown run input fields")
    require("predictions" in spec and "report" in spec, f"{name}: predictions AND official report required")
    pp, prediction_bytes = asset(spec["predictions"], inputs, name + "/predictions")
    # Native schema validator; strict JSON decoding also rejects duplicate keys/nonfinite constants.
    parsed = json_rows(prediction_bytes)
    predictions = list(load_predictions(pp))
    require(parsed == predictions, "Prediction decoding mismatch")
    identities = [(row["SubjectEntity"], row["Relation"]) for row in gold]
    aligned(predictions, identities, name)
    scores = official.evaluate_per_sr_pair(predictions, gold, official.RELATION_TYPE, 0.05)
    by_id = {(row["SubjectEntity"], row["Relation"]): row for row in scores}
    scores = [by_id[identity] for identity in identities]
    _, report_bytes = asset(spec["report"], inputs, name + "/report")
    report = read_json(report_bytes)
    psha = spec["predictions"]["sha256"]
    metrics = report_check(report, scores, official, provenance, gold_sha, psha, len(gold))
    metadata = None
    if spec.get("metadata"):
        _, data = asset(spec["metadata"], inputs, name + "/metadata")
        metadata = read_json(data)
        require(metadata.get("status") == "complete" and metadata.get("model_id") == model, f"{name}: incomplete/wrong model metadata")
        require(metadata.get("output_sha256") == psha, f"{name}: metadata prediction checksum mismatch")
        if "dataset" in metadata:
            require(metadata["dataset"].get("sha256") == gold_sha, f"{name}: metadata dataset mismatch")
        else:
            require("rag" in metadata, f"{name}: absent dataset binding")
            aligned(metadata["rag"]["ordered_inputs"], identities, "RAG ordered inputs")
        require(metadata.get("total_inputs") == metadata.get("processed_records") == len(gold), "Incomplete metadata coverage")
        require(metadata.get("parse_failure_policy") == "parse-failure-as-abstention-v1", "Parser policy mismatch")
        if model == MODEL:
            require(metadata.get("requested_revision", metadata.get("model_revision")) == REVISION
                    and metadata.get("resolved_revision", metadata.get("model_revision")) == REVISION, "Qwen revision mismatch")
        if name in ("zero_shot", "few_shot_3", "few_shot_5"):
            require(metadata.get("shots") == {"zero_shot": 0, "few_shot_3": 3, "few_shot_5": 5}[name], "Prompting condition mismatch")
        if name in ("standard_rag", "empty_evidence_rag") or name.startswith("rag_models/"):
            require(metadata.get("schema_version") == "rag-inference-v1", "RAG condition/schema mismatch")
            ablation = metadata.get("rag", {}).get("evidence_ablation")
            require((ablation is not None) == (name == "empty_evidence_rag"), "RAG evidence condition mismatch")
            if ablation is not None:
                require(ablation.get("policy") == "matched-empty-evidence-v1", "Unsupported evidence ablation")
    require(bool(spec.get("raw")) == bool(spec.get("failures")), "Raw and failure logs must be supplied together")
    flags = [{"parsing_status": None, "parse_error": None, "raw_response_sha256": None} for _ in gold]
    if spec.get("raw"):
        _, data = asset(spec["raw"], inputs, name + "/raw")
        raw = json_rows(data)
        aligned(raw, identities, name + "/raw")
        expected_failures, normalized = [], 0
        for index, (row, prediction) in enumerate(zip(raw, predictions, strict=True), 1):
            require(type(row.get("input_line")) is int and row["input_line"] == index
                    and isinstance(row.get("response"), str), "Invalid raw input index/response")
            try:
                values, numeric = _parse_response(row["response"])
            except InferenceError as error:
                values, numeric, status, reason = [], False, "parse_failed", str(error)
                expected_failures.append({key: row[key] for key in ("input_line", "SubjectEntity", "Relation", "response")} | {"error": reason})
            else:
                status, reason = "valid", None
            require(row.get("parsing_status") == status and row.get("error") == reason, "Raw parsing status/error contradiction")
            require(prediction["ObjectEntities"] == values, "Raw parsing/prediction or abstention contradiction")
            normalized += int(numeric)
            flags[index - 1] = {"parsing_status": status, "parse_error": reason,
                                "raw_response_sha256": hashlib.sha256(row["response"].encode("utf-8")).hexdigest()}
        _, data = asset(spec["failures"], inputs, name + "/failures")
        require(json_rows(data) == expected_failures, "Failure log mismatch")
        if metadata:
            for key, value in {"parse_failures": len(expected_failures), "valid_records": len(gold) - len(expected_failures),
                               "format_validity_rate": (len(gold) - len(expected_failures)) / len(gold),
                               "numeric_normalized_responses": normalized}.items():
                require(metadata.get(key) == value, f"Metadata parser counter mismatch: {key}")
            for key, value in (("model_id", model), ("prediction_sha256", psha), ("gold_sha256", gold_sha),
                               ("format_validity_rate", metadata["format_validity_rate"])):
                if key in report:
                    require(report[key] == value, "Report provenance/counter mismatch: " + key)
    if spec.get("completion"):
        _, data = asset(spec["completion"], inputs, name + "/completion")
        completion = read_json(data)
        if completion.get("status") == "prepared":
            # Existing benchmark manifests describe prepared inputs; metadata is
            # the completion authority. Do not relabel an old schema as complete.
            require(metadata is not None and metadata.get("manifest", {}).get("sha256") == spec["completion"]["sha256"], "Prepared manifest binding mismatch")
            require(completion.get("dataset", {}).get("sha256") == gold_sha and completion.get("tokenizer_checked") is True, "Prepared dataset/tokenizer binding")
            aligned(completion["prompts"], identities, "Prepared prompts")
            require(completion["configuration"]["model"] == model, "Prepared model mismatch")
            files = None
        else:
            require(completion.get("status") == "complete" and completion.get("record_count") == len(gold), "Incomplete completion manifest")
            files = completion.get("files")
            require(isinstance(files, dict), "Unsupported completion file inventory")
        # Native benchmark/RAG completion formats bind all four inference files.
        if files is not None:
            require(isinstance(files, dict) and set(files) == {"predictions", "predictions.metadata.json", "predictions.raw.jsonl", "predictions.failures.jsonl"}, "Unsupported completion file inventory")
            for key, field in (("predictions", "predictions"), ("predictions.metadata.json", "metadata"), ("predictions.raw.jsonl", "raw"), ("predictions.failures.jsonl", "failures")):
                source = inputs.get(name + "/" + field)
                require(source is not None and isinstance(files[key], dict)
                        and type(files[key].get("bytes")) is int
                        and files[key] == {k: source[k] for k in ("sha256", "bytes")}, "Completion file fingerprint mismatch")
    if production and name == "qlora":
        require(psha == PREDICTIONS and spec["report"]["sha256"] == REPORT, "QLoRA experiment pin mismatch")
        require(metadata is not None and spec.get("raw") and spec.get("failures"), "Production QLoRA requires metadata/raw/failure artifacts")
        require(metadata.get("adapter", {}).get("weights_sha256") == ADAPTER, "QLoRA adapter fingerprint mismatch")
    rows = []
    for index, (g, prediction, score, flag) in enumerate(zip(gold, predictions, scores, flags, strict=True), 1):
        qid = cross.upstream._query_id(gold_sha, g)
        nodes = objects._prediction_nodes(prediction["ObjectEntities"], official, qid, model, name, psha)
        retained = [node["value"] for node in nodes]
        numeric = official.RELATION_TYPE[g["Relation"]] == "numeric"
        attribution = (objects.numerical_diagnostics(g["ObjectEntities"], retained, g["Relation"], official) if numeric
                       else objects.string_attribution(g["ObjectEntities"], retained, official))
        require(attribution["tp"] == score["tp"] and len(retained) == score["total_pred"], "Attribution/official TP disagreement")
        statuses = ["M" if s in ("definitely_matched", "official_greedy_matched") else "U" if s in ("definitely_unmatched", "official_greedy_unmatched") else "A"
                    for s in attribution["gold_statuses"]]
        rows.append({"input_index": index, "SubjectEntity": g["SubjectEntity"], "Relation": g["Relation"],
                     "score": score, "fp": score["total_pred"] - score["tp"], "fn": score["total_gt"] - score["tp"],
                     "raw_cardinality": len(prediction["ObjectEntities"]), "gold_statuses": statuses,
                     "predictions": prediction["ObjectEntities"], "normalized_keys": [n["normalized_key"] for n in nodes],
                     "primary_category": parent.classify(score["total_gt"], score["total_pred"], score["tp"]),
                     "gold_cardinality_bin": parent.cardinality_bin(score["total_gt"]), **flag,
                     "numerical": attribution if numeric else None})
    return {"rows": rows, "metadata": metadata, "metrics": metrics, "report_verified": True}


def cohort(rows, official):
    known = all(row["parsing_status"] is not None for row in rows)
    sizes = [row["raw_cardinality"] for row in rows]
    return {"queries": len(rows), "metrics": parent._metrics([r["score"] for r in rows], official),
            "tp": sum(r["score"]["tp"] for r in rows), "fp": sum(r["fp"] for r in rows), "fn": sum(r["fn"] for r in rows),
            "format_validity": sum(r["parsing_status"] == "valid" for r in rows) / len(rows) if rows and known else None,
            "parse_failures": sum(r["parsing_status"] == "parse_failed" for r in rows) if known else None,
            "empty_predictions": sum(r["score"]["total_pred"] == 0 for r in rows),
            "nonempty_predictions": sum(r["score"]["total_pred"] > 0 for r in rows),
            "complete_nonempty_sets": sum(r["primary_category"] == "complete_nonempty_answer" for r in rows),
            "correct_scoring_abstentions": sum(r["primary_category"] == "correct_scoring_abstention" for r in rows),
            "prediction_cardinality": {"raw_sum": sum(sizes), "official_deduplicated_sum": sum(r["score"]["total_pred"] for r in rows),
                                       "mean_raw": sum(sizes) / len(sizes) if sizes else None, "max_raw": max(sizes, default=None)},
            "categories": dict(sorted(Counter(r["primary_category"] for r in rows).items())),
            "parse_errors": dict(sorted(Counter(error_category(r["parse_error"]) for r in rows if r["parsing_status"] == "parse_failed").items()))}


def error_category(error):
    for phrase in ("Expecting value", "Unterminated string"):
        if phrase in error:
            return phrase
    return "other_strict_parser_error"


def paired(a, b, gold_ids):
    difference = a["score"]["f1"] - b["score"]["f1"]
    gained = [gid for gid, x, y in zip(gold_ids, a["gold_statuses"], b["gold_statuses"], strict=True) if x == "M" and y == "U"]
    lost = [gid for gid, x, y in zip(gold_ids, a["gold_statuses"], b["gold_statuses"], strict=True) if x == "U" and y == "M"]
    statuses = a["parsing_status"], b["parsing_status"]
    validity = ("unavailable" if None in statuses else "both_valid" if statuses == ("valid", "valid") else
                "from_parse_failure" if statuses == ("valid", "parse_failed") else
                "to_parse_failure" if statuses == ("parse_failed", "valid") else "both_failed")
    return {"f1_difference": difference, "direction": "improved" if difference > 0 else "regressed" if difference < 0 else "unchanged",
            "tp_difference": a["score"]["tp"] - b["score"]["tp"], "fp_difference": a["fp"] - b["fp"], "fn_difference": a["fn"] - b["fn"],
            "exact_prediction_set_agreement": set(a["predictions"]) == set(b["predictions"]),
            "normalized_candidate_set_agreement": set(a["normalized_keys"]) == set(b["normalized_keys"]),
            "newly_definitely_matched_gold_ids": gained, "lost_definitely_matched_gold_ids": lost,
            "ambiguous_gold_ids": [gid for gid, x, y in zip(gold_ids, a["gold_statuses"], b["gold_statuses"], strict=True) if "A" in (x, y)],
            "validity_transition": validity, "category_before": b["primary_category"], "category_after": a["primary_category"]}


def paired_summary(pairs):
    return {"queries": len(pairs), "directions": dict(sorted(Counter(p["direction"] for p in pairs).items())),
            "exact_prediction_set_agreement": sum(p["exact_prediction_set_agreement"] for p in pairs),
            "normalized_candidate_set_agreement": sum(p["normalized_candidate_set_agreement"] for p in pairs),
            "newly_definitely_matched_groups": sum(len(p["newly_definitely_matched_gold_ids"]) for p in pairs),
            "lost_definitely_matched_groups": sum(len(p["lost_definitely_matched_gold_ids"]) for p in pairs),
            "ambiguous_groups": sum(len(p["ambiguous_gold_ids"]) for p in pairs),
            "validity_strata": {key: dict(sorted(Counter(p["direction"] for p in pairs if p["validity_transition"] == key).items()))
                                for key in sorted({p["validity_transition"] for p in pairs})},
            "category_transitions": dict(sorted(Counter(p["category_before"] + " -> " + p["category_after"] for p in pairs).items()))}


def bootstrap(differences, resamples=10000, seed=0):
    require(type(resamples) is int and 0 <= resamples <= 100000 and type(seed) is int, "Invalid bootstrap configuration")
    if not resamples:
        return {"status": "unavailable", "reason": "explicitly disabled"}
    rng, n = random.Random(seed), len(differences)
    require(n > 0, "Empty paired bootstrap population")
    distribution = [sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples)]
    from fractions import Fraction
    return {"status": "complete", "paired_queries": n, "resamples": resamples, "seed": seed,
            "mean_difference": sum(differences) / n,
            "ci95_percentile": [objects._quantile(distribution, Fraction(1, 40)), objects._quantile(distribution, Fraction(39, 40))],
            "interpretation": "query-paired empirical uncertainty; not adapter-seed or training-run uncertainty"}


def paired_numerical_errors(a, b):
    """Supplementary ARE comparisons on finite singleton pairs; never invent pairings."""
    errors = []
    for row in (a, b):
        value = row["numerical"]
        if len(value["gold_values"]) != 1 or len(value["prediction_values"]) != 1:
            return {"input_index": a["input_index"], "status": "excluded", "reason": "requires_one_gold_and_one_deduplicated_prediction_in_both"}
        g, p = value["gold_values"][0]["value"], value["prediction_values"][0]["value"]
        if g is None or p is None or g == 0:
            return {"input_index": a["input_index"], "status": "excluded", "reason": "nonfinite_unparseable_or_zero_gold"}
        errors.append(objects._distance_values(g, p)["absolute_relative_error"])
    delta = errors[0] - errors[1]
    return {"input_index": a["input_index"], "status": "eligible",
            "qlora_are": objects._metric(errors[0]), "comparator_are": objects._metric(errors[1]),
            "are_difference": objects._metric(delta), "direction": "improved" if delta < 0 else "regressed" if delta > 0 else "unchanged"}


def configuration_audit(runs):
    unavailable = "[unavailable]"
    def pick(metadata, *paths):
        for path in paths:
            value = metadata
            for key in path.split("."):
                if not isinstance(value, dict) or key not in value:
                    value = unavailable
                    break
                value = value[key]
            if value != unavailable:
                return value
        return unavailable
    paths = {
        "model": ("model_id",), "revision": ("resolved_revision", "model_revision"),
        "precision": ("dtype",), "quantization": ("quantization", "configuration.quantization"),
        "prompt_version": ("prompt_version",), "prompt_hash": ("prompt_sha256", "preparation.prompt_sha256"),
        "chat_template_hash": ("chat_template_sha256", "tokenizer_preflight.chat_template_sha256"),
        "chat_configuration": ("chat_template_configuration", "tokenizer_preflight.chat_template_configuration"),
        "prompt_token_hashes": ("prompt_token_hashes", "tokenizer_preflight.prompt_token_hashes"),
        "thinking": ("thinking", "tokenizer_preflight.chat_template_configuration.enable_thinking"),
        "seed": ("seed",), "generation": ("generation",), "attention": ("attention_implementation",),
        "parser": ("parse_failure_policy",), "software": ("versions",),
        "context_limit": ("context_limit", "tokenizer_preflight.context_limit"),
        "eos": ("generation.eos_token_id",), "pad": ("generation.pad_token_id",),
        "max_new_tokens": ("generation.max_new_tokens",), "do_sample": ("generation.do_sample",),
        "num_beams": ("generation.num_beams",), "batch_size": ("batch_size",),
        "adapter_dtypes": ("parameter_dtypes.adapter", "runtime.parameter_dtypes.adapter"),
    }
    result = {}
    left = runs["qlora"]["metadata"] or {}
    right = runs["zero_shot"]["metadata"] or {}
    for key, candidates in paths.items():
        a, b = pick(left, *candidates), pick(right, *candidates)
        if key == "quantization":
            a, b = ("none" if a is None else a), ("none" if b is None else b)
        if key == "thinking":
            a, b = ("disabled" if a is False else "enabled" if a is True else a), ("disabled" if b is False else "enabled" if b is True else b)
        unknown = unavailable in (a, b)
        if key == "precision":
            unknown = unknown or any(not isinstance(value, str) or not value.strip() for value in (a, b))
        if key == "software":
            unknown = unknown or any(not isinstance(value, dict) or not value for value in (a, b))
        result[key] = {"qlora": a, "zero_shot": b,
                       "status": "unavailable" if unknown else "confirmed_match" if a == b else "mismatch"}
    a, b = result["software"]["qlora"], result["software"]["zero_shot"]
    if isinstance(a, dict) and isinstance(b, dict):
        packages = {}
        for key in sorted(a.keys() | b.keys()):
            known_a = isinstance(a.get(key), str) and bool(a[key].strip())
            known_b = isinstance(b.get(key), str) and bool(b[key].strip())
            packages[key] = ("confirmed_match" if a[key] == b[key] else "mismatch") if known_a and known_b else (
                "expected_method_difference" if key == "peft" and known_a and key not in b else "unavailable")
        result["software"]["packages"] = packages
        result["software"]["status"] = "mismatch" if "mismatch" in packages.values() else "unavailable" if not packages or "unavailable" in packages.values() else "confirmed_match"
    result["adapter_dtypes"]["status"] = "expected_method_difference" if result["adapter_dtypes"]["qlora"] != unavailable else "unavailable"
    return {"primary": result, "fully_matched_recorded_fields": all(v["status"] == "confirmed_match" for k, v in result.items() if k != "adapter_dtypes"),
            "adapter": left.get("adapter"), "other_methods": "few-shot prompts and RAG evidence intentionally differ; not adapter-only controls",
            "interpretation": "Recorded hash domains and inactive generation defaults may differ. A differing hash alone does not establish a prompt-content difference.",
            "sampling": "do_sample=False makes temperature/top_p/top_k inactive; the complete recorded generation dictionaries are retained without substituting defaults",
            "scope": "recorded artifact metadata only; unknown fields are never replaced with current source defaults"}


def shared_groups(spec, runs, gold, gold_sha, official, provenance, inputs, production):
    """Use complete four-model predictions, or existing native RAG-06.6 reconstruction."""
    require(not ("rag_models" in spec and "cross_model" in spec), "Choose four-model predictions or compatible cross-model diagnostics")
    if "rag_models" in spec:
        require(isinstance(spec["rag_models"], dict) and set(spec["rag_models"]) == set(MODELS), "Shared-miss analysis requires all four Standard RAG models")
        require(all(entry.get("metadata") for entry in spec["rag_models"].values()), "Four-model recovery requires recorded model identity metadata")
        models = {model: run_input("rag_models/" + model, run, gold, gold_sha, official, provenance, inputs,
                                  model=model, production=production) for model, run in spec["rag_models"].items()}
        if "standard_rag" in runs:
            require([r["predictions"] for r in models[MODEL]["rows"]] == [r["predictions"] for r in runs["standard_rag"]["rows"]], "Conflicting Qwen Standard RAG predictions")
        return [{"outcomes": [models[m]["rows"][i]["gold_statuses"][j] for m in MODELS], "policies": None}
                for i, g in enumerate(gold) for j in range(len(g["ObjectEntities"]))], "four_model_predictions"
    if "cross_model" in spec:
        entry = spec["cross_model"]
        require(isinstance(entry, dict) and set(entry) == {"upstream_archive", "groups", "queries", "summary", "manifest"}, "Cross-model input inventory")
        archive, _ = asset(entry["upstream_archive"], inputs, "cross_model/upstream_archive")
        require(not production or entry["upstream_archive"]["sha256"] == cross.ARCHIVE_SHA256, "Production RAG-06.5 upstream archive pin mismatch")
        # Native safe archive reader validates the original RAG-06.5 bundle and
        # reconstructs all RAG-06.6 analytical payloads. New code fingerprints do
        # not falsely purport to regenerate an old completion manifest verbatim.
        contents, reconstructed = cross._build(archive, entry["upstream_archive"]["sha256"], cross.Limits())
        order = reconstructed.get("model_order")
        require(isinstance(order, list) and len(order) == 4 and all(isinstance(model, str) for model in order)
                and len(set(order)) == 4 and set(order) == set(MODELS), "Incompatible native cross-model inventory")
        payload = {}
        for name in (*cross.FILES, "manifest.json"):
            _, data = asset(entry[name.split(".")[0]], inputs, "cross_model/" + name)
            payload[name] = data
            if name in contents:
                require(data == contents[name], "Cross-model native reconstruction mismatch: " + name)
        manifest = read_json(payload["manifest.json"])
        require(manifest.get("schema_version") == cross.VERSION and manifest.get("status") == "complete"
                and manifest.get("gold_sha256") == gold_sha and manifest.get("model_order") == order, "Incompatible cross-model completion/model order")
        for name in cross.FILES:
            require(manifest["outputs"][name] == {"sha256": hashlib.sha256(payload[name]).hexdigest(), "bytes": len(payload[name])}, "Cross-model completion fingerprint mismatch")
        groups = json_rows(payload["groups.jsonl"])
        expected = [(i + 1, j, objects.gold_identity(gold_sha, g["SubjectEntity"], g["Relation"], j), aliases)
                    for i, g in enumerate(gold) for j, aliases in enumerate(g["ObjectEntities"])]
        require([(g["input_index"], g["gold_group_index"], g["gold_id"], g["aliases"]) for g in groups] == expected, "Cross-model gold identity/alias alignment")
        return [{"outcomes": [g["model_outcomes"][order.index(m)] for m in MODELS], "policies": g["policies"]} for g in groups], "native_reconstructed_rag066"
    return None, "not_requested"


def recovery_summary(groups):
    rag_resolved = [g for g in groups if g["rag_outcomes"] is not None and "A" not in g["rag_outcomes"]]
    resolved = [g for g in rag_resolved if g["outcomes"]["qlora"] != "A"]
    shared = [g for g in rag_resolved if all(s == "U" for s in g["rag_outcomes"])]
    recovered = [g for g in shared if g["outcomes"]["qlora"] == "M"]
    oracle_before = sum("M" in g["rag_outcomes"] for g in resolved)
    return {"all_gold_groups": len(groups), "resolved_common_denominator": len(resolved),
            "excluded_ambiguous": sum(g["rag_outcomes"] is not None for g in groups) - len(resolved),
            "rag_only_resolved_denominator": len(rag_resolved),
            "rag_only_retrospective_oracle": sum("M" in g["rag_outcomes"] for g in rag_resolved),
            "shared_rag_misses": len(shared), "qlora_recovered_shared_misses": len(recovered),
            "recovery_rate": len(recovered) / len(shared) if shared else None,
            "shared_misses_with_ambiguous_qlora_attribution": sum(g["outcomes"]["qlora"] == "A" for g in shared),
            "recovery_rate_upper_bound": sum(g["outcomes"]["qlora"] in ("M", "A") for g in shared) / len(shared) if shared else None,
            "recovery_rate_semantics": "definite recoveries / all RAG-resolved shared misses; lower bound if QLoRA attribution is ambiguous",
            "retrospective_oracle_before": oracle_before, "retrospective_oracle_after": oracle_before + len(recovered),
            "qlora_only_across_four_rag_models_plus_adapter": len(recovered),
            "rag_matched_qlora_missed": sum("M" in g["rag_outcomes"] and g["outcomes"]["qlora"] == "U" for g in resolved),
            "qwen_rag_matched_qlora_missed": sum(g["rag_outcomes"][0] == "M" and g["outcomes"]["qlora"] == "U" for g in resolved),
            "qwen_rag_qlora_both_matched": sum(g["rag_outcomes"][0] == g["outcomes"]["qlora"] == "M" for g in resolved),
            "full_cohort_oracle_bounds_before": [sum("M" in g["rag_outcomes"] for g in groups), sum(any(s in ("M", "A") for s in g["rag_outcomes"]) for g in groups)],
            "full_cohort_oracle_bounds_after": [sum("M" in [*g["rag_outcomes"], g["outcomes"]["qlora"]] for g in groups), sum(any(s in ("M", "A") for s in [*g["rag_outcomes"], g["outcomes"]["qlora"]]) for g in groups)],
            "evidence_strata_recovered": {policy: {stage: dict(sorted(Counter(g["evidence_policies"][policy]["stages"][stage]["status"]
                for g in recovered if g["evidence_policies"] is not None).items())) for stage in cross.STAGES}
                for policy in cross.POLICIES} if recovered and recovered[0]["evidence_policies"] is not None else None}


def _csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def code_provenance():
    root = Path(__file__).resolve().parents[2]
    modules = [path for path in (root / "src/llm_kbc").rglob("*.py")]
    modules += [root / "src/llm_kbc/_vendor/lm_kbc_2026" / name for name in ("LICENSE", "provenance.json")]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True).stdout
    return {"commit": commit, "working_tree_dirty": bool(dirty),
            "files_sha256": {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(modules)}}


def build(spec, *, production=True):
    require(isinstance(spec, dict) and not set(spec) - {"gold", "records", "conditions", "rag_models", "cross_model", "bootstrap_resamples", "bootstrap_seed", "training_metadata"}, "Unknown analysis configuration fields")
    inputs = {}
    gp, gold_bytes = asset(spec["gold"], inputs, "gold")
    gold_sha = spec["gold"]["sha256"]
    require(not production or gold_sha == parent.GOLD_SHA256, "Frozen validation SHA256 mismatch")
    require(gp.name != "test.jsonl" and gp.resolve().name != "test.jsonl", "Test-set analysis is forbidden")
    gold = list(load_jsonl(gp))
    require(json_rows(gold_bytes) == gold, "Gold decoding mismatch")
    expected_count = 475 if production else spec["records"]
    require(type(expected_count) is int and expected_count > 0 and len(gold) == expected_count, "Incomplete validation cohort")
    ids = [(g["SubjectEntity"], g["Relation"]) for g in gold]
    aligned(gold, ids, "gold")
    official, provenance = parent._official()
    require(all(g["Relation"] in official.RELATION_TYPE for g in gold), "Unsupported relation")
    require(isinstance(spec["conditions"], dict) and set(spec["conditions"]) == set(METHODS), "Require all six Qwen conditions; unsupported or missing method")
    runs = {name: run_input(name, spec["conditions"][name], gold, gold_sha, official, provenance, inputs, production=production)
            for name in METHODS if name in spec["conditions"]}
    if spec.get("training_metadata"):
        _, data = asset(spec["training_metadata"], inputs, "training_metadata")
        training = read_json(data)
        require(training["status"] == "complete" and training["model_id"] == MODEL and training["model_revision"] == REVISION, "Training metadata model/completion mismatch")
        require(training["adapter_sha256"]["adapter_model.safetensors"] == runs["qlora"]["metadata"]["adapter"]["weights_sha256"], "Training/inference adapter mismatch")
    shared, shared_source = shared_groups(spec, runs, gold, gold_sha, official, provenance, inputs, production)
    analysis_scope = {"core": "six_condition_qwen", "cross_model": {
        "requested": shared is not None, "evaluated": shared is not None,
        "input_route": shared_source if shared is not None else None}}
    if shared is not None and "standard_rag" in runs:
        require([entry["outcomes"][0] for entry in shared] == [status for row in runs["standard_rag"]["rows"] for status in row["gold_statuses"]],
                "Cross-source Qwen Standard RAG gold attribution mismatch")
    per_query, groups, offset = [], [], 0
    comparisons = {name: [] for name in runs if name != "qlora"}
    for i, g in enumerate(gold):
        gids = [objects.gold_identity(gold_sha, *ids[i], j) for j in range(len(g["ObjectEntities"]))]
        pairs = {name: paired(runs["qlora"]["rows"][i], run["rows"][i], gids) for name, run in runs.items() if name != "qlora"}
        for name, pair in pairs.items():
            comparisons[name].append(pair)
        per_query.append({"input_index": i + 1, "SubjectEntity": ids[i][0], "Relation": ids[i][1], "gold_cardinality": len(gids),
                          "gold_cardinality_bin": parent.cardinality_bin(len(gids)), "gold_ids": gids,
                          "conditions": {name: {k: v for k, v in run["rows"][i].items() if k != "numerical"} for name, run in runs.items()},
                          "qlora_vs": pairs})
        for j, aliases in enumerate(g["ObjectEntities"]):
            source = shared[offset] if shared is not None else None
            outcomes = {name: run["rows"][i]["gold_statuses"][j] for name, run in runs.items()}
            groups.append({"input_index": i + 1, "SubjectEntity": ids[i][0], "Relation": ids[i][1], "gold_group_index": j,
                           "evidence_object_index": j + 1,
                           "gold_id": gids[j], "aliases": aliases, "aliases_sha256": objects._digest(aliases), "outcomes": outcomes,
                           "rag_outcomes": source["outcomes"] if source else None, "evidence_policies": source["policies"] if source else None})
            offset += 1
    relations = sorted({g["Relation"] for g in gold})
    summary = {"schema_version": VERSION, "unique_queries": len(gold), "unique_gold_groups": len(groups),
               "analysis_scope": analysis_scope,
               "conditions": {}, "qlora_vs": {}, "shared_miss_source": shared_source,
               "unavailable_conditions": [name for name in METHODS if name not in runs]}
    overall_csv, relation_csv = [], []
    for name, run in runs.items():
        rows = run["rows"]
        views = {"overall": cohort(rows, official), "excluding_awardWonBy_secondary": cohort([r for r in rows if r["Relation"] != "awardWonBy"], official),
                 "per_gold_cardinality": {bucket: cohort([r for r in rows if r["gold_cardinality_bin"] == bucket], official) for bucket in parent.BINS},
                 "per_relation": {relation: cohort([r for r in rows if r["Relation"] == relation], official) for relation in relations}}
        summary["conditions"][name] = views
        overall_csv.append({"method": name, **run["metrics"][ALL], "tp": views["overall"]["tp"], "fp": views["overall"]["fp"], "fn": views["overall"]["fn"],
                            "format_validity": views["overall"]["format_validity"], "parse_failures": views["overall"]["parse_failures"]})
        for relation in relations:
            view = views["per_relation"][relation]
            relation_csv.append({"method": name, "relation": relation, **run["metrics"][relation], "tp": view["tp"], "fp": view["fp"], "fn": view["fn"],
                                 "format_validity": view["format_validity"], "parse_failures": view["parse_failures"]})
    for name, pairs in comparisons.items():
        summary["qlora_vs"][name] = {"paired": paired_summary(pairs),
            "metric_difference_percentage_points": {metric: 100 * (runs["qlora"]["metrics"][ALL][metric] - runs[name]["metrics"][ALL][metric]) for metric in runs[name]["metrics"][ALL]},
            "per_relation": {relation: {"paired": paired_summary([p for p, g in zip(pairs, gold) if g["Relation"] == relation]),
                "metric_difference_percentage_points": {metric: 100 * (runs["qlora"]["metrics"][relation][metric] - runs[name]["metrics"][relation][metric])
                                                        for metric in runs[name]["metrics"][relation]}} for relation in relations}}
    summary["bootstrap_primary_macro_f1_difference"] = bootstrap([p["f1_difference"] for p in comparisons["zero_shot"]], spec.get("bootstrap_resamples", 10000), spec.get("bootstrap_seed", 0))
    summary["awards_and_high_cardinality_queries"] = [{"input_index": q["input_index"], "SubjectEntity": q["SubjectEntity"],
        "Relation": q["Relation"], "gold_cardinality": q["gold_cardinality"], "conditions": {name: {
            "raw_cardinality": row["raw_cardinality"], "official_cardinality": row["score"]["total_pred"],
            "matched_groups": row["score"]["tp"], "recall": row["score"]["r"],
            "complete_nonempty": row["primary_category"] == "complete_nonempty_answer", "parsing_status": row["parsing_status"],
            "abstention": row["score"]["total_pred"] == 0} for name, row in q["conditions"].items()}}
        for q in per_query if q["Relation"] == "awardWonBy" or q["gold_cardinality"] > 20]
    summary["shared_miss_recovery"] = ({"overall": recovery_summary(groups), "per_relation": {relation: recovery_summary([g for g in groups if g["Relation"] == relation]) for relation in relations}}
                                       if shared is not None else {"status": "unavailable", "requested": False, "evaluated": False, "reason": "not requested"})
    qwen_resolved = [g for g in groups if "A" not in (g["outcomes"]["qlora"], g["outcomes"]["standard_rag"])]
    summary["within_qwen_complementarity"] = {
        "all_gold_groups": len(groups), "resolved_denominator": len(qwen_resolved),
        "excluded_ambiguous": len(groups) - len(qwen_resolved),
        "qlora_matched_qwen_rag_missed": sum(g["outcomes"]["qlora"] == "M" and g["outcomes"]["standard_rag"] == "U" for g in qwen_resolved),
        "qwen_rag_matched_qlora_missed": sum(g["outcomes"]["standard_rag"] == "M" and g["outcomes"]["qlora"] == "U" for g in qwen_resolved),
        "both_matched": sum(g["outcomes"]["standard_rag"] == g["outcomes"]["qlora"] == "M" for g in qwen_resolved)}
    if production:
        # Verification targets are never used to generate scores or populations.
        observed = summary["conditions"]["qlora"]
        targets = {"macro-p": 0.5178619575253924, "macro-r": 0.4790601503759399, "macro-f1": 0.41558380800486056,
                   "micro-p": 0.5057692307692307, "micro-r": 0.13343480466768137, "micro-f1": 0.21116017663588918}
        require(observed["overall"]["metrics"][ALL] == targets, "Researcher QLoRA reference metric reconciliation failed")
        require(observed["overall"]["parse_failures"] == 8 and observed["per_relation"]["awardWonBy"]["parse_failures"] == 8,
                "Researcher QLoRA parse-failure reconciliation failed")
        require(observed["overall"]["parse_errors"] == {"Expecting value": 3, "Unterminated string": 5}, "QLoRA parser error-category reconciliation failed")
        if shared is not None:
            rs = summary["shared_miss_recovery"]["overall"]
            require(len(groups) == 1971 and rs["rag_only_resolved_denominator"] == 1971
                    and rs["shared_rag_misses"] == 1524 and rs["rag_only_retrospective_oracle"] == 447,
                    "Researcher four-model RAG reference reconciliation failed")
        summary["reference_checks"] = {"qlora_metrics_and_parsing": "passed", "four_model_rag_counts": "passed" if shared is not None else "not_evaluated"}
    numerical = {}
    for name, run in runs.items():
        numerical[name] = {}
        for relation in (r for r in relations if official.RELATION_TYPE[r] == "numeric"):
            rows = [r for r in run["rows"] if r["Relation"] == relation]
            populations = {key: [p for row in rows for p in row["numerical"]["populations"][key]] for key in objects.POPULATIONS}
            numerical[name][relation] = {"query_denominator": len(rows), "nonempty_predictions": sum(r["score"]["total_pred"] > 0 for r in rows),
                "valid_nonempty_predictions": sum(r["parsing_status"] == "valid" and r["score"]["total_pred"] > 0 for r in rows) if all(r["parsing_status"] for r in rows) else None,
                "empty_predictions": sum(r["score"]["total_pred"] == 0 for r in rows),
                "comparable_queries": sum(any(p["value"] is not None for p in r["numerical"]["prediction_values"]) and any(g["value"] is not None for g in r["numerical"]["gold_values"]) for r in rows),
                "official_matches": sum(r["score"]["tp"] for r in rows),
                "relative_error_populations": {key: objects._population_summary(values, relation)["metrics"]["absolute_relative_error"] for key, values in populations.items()},
                "paired_official_f1_improvements_regressions": {other: paired_summary([p for p, g in zip(comparisons[other], gold) if g["Relation"] == relation]) for other in ("zero_shot", "standard_rag") if other in comparisons}}
            if name == "qlora":
                paired_errors = {}
                for other in ("zero_shot", "standard_rag"):
                    if other not in runs:
                        continue
                    observations = [paired_numerical_errors(a, b) for a, b in zip(run["rows"], runs[other]["rows"], strict=True) if a["Relation"] == relation]
                    eligible = [o for o in observations if o["status"] == "eligible"]
                    paired_errors[other] = {"query_denominator": len(observations), "eligible": len(eligible),
                        "directions": dict(sorted(Counter(o["direction"] for o in eligible).items())),
                        "excluded_by_reason": dict(sorted(Counter(o["reason"] for o in observations if o["status"] == "excluded").items())),
                        "queries": observations}
                numerical[name][relation]["supplementary_paired_singleton_are"] = paired_errors
    contents = {"summary.json": encoded(summary), "overall_comparison.csv": _csv(overall_csv), "per_relation_comparison.csv": _csv(relation_csv),
                "per_query_diagnostics.jsonl": b"".join(encoded(row) for row in per_query), "gold_group_recovery.jsonl": b"".join(encoded(row) for row in groups),
                "configuration_audit.json": encoded(configuration_audit(runs)), "numerical_diagnostics.json": encoded(numerical)}
    manifest = {"schema_version": VERSION, "status": "complete", "scope": "retrospective_validation_only", "production_profile": production,
                "analysis_scope": analysis_scope,
                "inputs": inputs, "configuration": spec, "evaluator": provenance, "tolerance": 0.05,
                "condition_order": list(runs), "rag_model_order": list(MODELS) if shared is not None else None,
                "source": code_provenance(), "environment": {"python": platform.python_version(), "pandas": official.pd.__version__},
                "outputs": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)} for name, data in contents.items()},
                "limitations": LIMITATIONS}
    return contents, manifest


def _unchanged(manifest):
    for record in manifest["inputs"].values():
        path = Path(record["path"])
        require(path.is_file() and path.stat().st_size == record["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], "Input changed during analysis")
    require(code_provenance() == manifest["source"], "Source changed during analysis")


def analyze(spec, output, *, production=True, verify=False):
    """Validate before reserving a fresh output; completion last; strict replay verification."""
    try:
        output = Path(output).absolute()
        require(not any(p.is_symlink() for p in (output, *output.parents)), "Output must not traverse symlinks")
        require(output.parent.is_dir(), "Output parent must exist")
        require(output.is_dir() if verify else not output.exists(), "Incomplete output or refusing overwrite")
        contents, manifest = build(spec, production=production)
        _unchanged(manifest)
        complete = {**contents, "manifest.json": encoded(manifest)}
        if verify:
            require({p.name for p in output.iterdir()} == set(complete), "Incomplete/unexpected output inventory")
            for name, data in complete.items():
                require((output / name).read_bytes() == data, "Strict semantic reconstruction mismatch: " + name)
        else:
            output.mkdir(exist_ok=False)
            for name, data in contents.items():
                corpus._publish(output / name, data)
            _unchanged(manifest)
            for name, data in contents.items():
                require((output / name).read_bytes() == data, "Published output changed")
            corpus._publish(output / "manifest.json", encoded(manifest))
        return manifest
    except ComparisonError:
        raise
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, RuntimeError, RecursionError, subprocess.SubprocessError) as error:
        raise ComparisonError(f"Invalid comparative artifacts/publication: {error}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="JSON with explicit independently trusted file paths and SHA256 pins")
    parser.add_argument("--output", required=True, type=Path, help="Fresh output directory (parent must exist)")
    parser.add_argument("--verify", action="store_true", help="Reconstruct all outputs from original inputs, not checksum-only")
    args = parser.parse_args(argv)
    try:
        spec = read_json(args.config.read_bytes())
        analyze(spec, args.output, verify=args.verify)
    except (ComparisonError, OSError, ValueError) as error:
        parser.error(str(error))
    print("Verified comparative analysis" if args.verify else "Completed retrospective comparative analysis")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
