"""Archive-level, validation-only Standard RAG diagnostics; never runtime policy.

Archives are inspected in memory, not extracted. Scoring is delegated entirely
to the pinned official evaluator. No evidence or tokenizer verification is
claimed by this analysis of previously verified experiment archives.
"""

import argparse
import gzip
import io
import json
import math
import platform
import re
import subprocess
import tarfile
import unicodedata
import zlib
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path, PurePosixPath, PureWindowsPath

from . import evidence_corpus as corpus, rag_inference
from .candidate_audit import _metrics as _official_metrics
from .dataset_inspector import DatasetError, _validate_record
from .prediction_io import validate_prediction
from .zero_shot import InferenceError, _parse_response

VERSION = "rag-error-analysis-v1"
POLICY = "official-count-first-validation-v1"
BUNDLE_SHA256 = "500ea5581673986344e3b47a3ed2ddaf0f1b0dec3d86a9da924107c1fab5b4e6"
GOLD_SHA256 = rag_inference.VAL_SHA256
SOURCE_COMMIT = "f7db866d737a5ec8c96e4512fd274c2fb3f11836"
EVALUATOR_COMMIT = "e079024b809568f28cded5537203dfd52f5b04ae"
PACKING_ID = "1e89f1f8f26edb040002865741e47b7cb49a148fc230439628a832642d8858f2"
TOLERANCE = 0.05
CATEGORIES = (
    "complete_nonempty_answer", "partially_correct_answer", "entirely_unmatched_answer",
    "correct_scoring_abstention", "incorrect_scoring_abstention",
    "nonempty_prediction_against_empty_gold",
)
PARSING = ("parsed_nonempty", "parsed_empty", "parse_failure_abstention")
BINS = ("0", "1", "2-5", "6-20", "21-100", "101+")
OUTPUTS = ("queries.jsonl", "summary.json")
SOURCE_FILES = (
    "few_shot_inference.py", "few_shot.py", "zero_shot.py", "prediction_io.py",
    "dataset_inspector.py", "benchmark.py", "evidence_corpus.py", "rag_retrieval.py",
    "rag_query.py", "rag_context.py", "rag_inference.py",
)
LIMITATIONS = (
    "Retrospective validation diagnostics; gold must never enter runtime retrieval or inference.",
    "Archive-level validation only; frozen evidence and native tokenizer assets are not reverified.",
    "Archived HPC verification is a recorded claim, not a local native-verification replay.",
    "Historical working_tree_dirty flags are preserved; their historical cause is unverified.",
    "Unmatched predictions are benchmark mismatches, not established hallucinations.",
    "Counts do not uniquely attribute individual objects; no assignment witnesses are produced.",
    "Raw logs lack generated-token counts and finish reasons; truncation is not established.",
    "Checksums establish consistency with pinned inputs, not independent factual authenticity.",
)
# This transfer format is small. Bound compressed input and total expanded bytes
# independently; do not let an untrusted header allocate an unbounded payload.
MAX_COMPRESSED = 64 * 1024 * 1024
MAX_EXPANDED = 128 * 1024 * 1024
MAX_MEMBER = 16 * 1024 * 1024


class AnalysisError(ValueError):
    """An incomplete, malformed or contradictory diagnostic input."""


def _require(condition, message):
    if not condition:
        raise AnalysisError(message)


def _same(actual, expected, message):
    _require(corpus._json_bytes(actual) == corpus._json_bytes(expected), message)


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _fingerprint(data):
    return {"sha256": corpus._sha256(data), "bytes": len(data)}


def _object(data, location):
    try:
        value = json.loads(data, object_pairs_hook=corpus._unique_keys,
                           parse_constant=corpus._invalid_constant)
        _require(isinstance(value, dict), f"{location}: expected JSON object")
        corpus._json_bytes(value)  # Reject overflowed JSON floats as well as NaN.
        return value
    except (ValueError, TypeError, UnicodeError, RecursionError) as error:
        raise AnalysisError(f"{location}: invalid JSON: {error}") from error


def _rows(data, location):
    return [_object(line, f"{location}:{i}")
            for i, line in enumerate(data.decode("utf-8").splitlines(), 1)]


def _name(name):
    _require(isinstance(name, str) and name and not any(ord(c) < 32 or ord(c) == 127 for c in name)
             and "\\" not in name and ":" not in name, "Unsafe archive/checksum path")
    path = PurePosixPath(name)
    _require(not path.is_absolute() and ".." not in path.parts
             and not PureWindowsPath(name).drive, "Unsafe archive/checksum path")
    reserved = {"con", "prn", "aux", "nul", *[f"com{i}" for i in range(1, 10)],
                *[f"lpt{i}" for i in range(1, 10)]}
    _require(all(p.rstrip(" .") == p and p.split(".")[0].casefold() not in reserved
                 for p in path.parts), "Unsafe Windows archive/checksum path")
    name.encode("utf-8")
    return path.as_posix()


def _archive(data, location):
    _require(len(data) <= MAX_COMPRESSED, f"{location}: compressed archive too large")
    # Bound expansion before tarfile interprets even extended/PAX headers.
    with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as stream:
        expanded = stream.read(MAX_EXPANDED + 1)
    _require(len(expanded) <= MAX_EXPANDED, f"{location}: archive expansion limit exceeded")
    files, entries, total = {}, {}, 0
    with tarfile.open(fileobj=io.BytesIO(expanded), mode="r:") as archive:
        for entry_index, member in enumerate(archive, 1):
            _require(entry_index <= 256, f"{location}: archive entry limit exceeded")
            _require(member.isfile() or member.isdir(), f"{location}: links/special archive entries forbidden")
            _require(not member.linkname, f"{location}: archive link forbidden")
            name = _name(member.name)
            if name == ".":
                _require(member.isdir(), f"{location}: invalid archive root")
                continue
            key = name.casefold()
            _require(key not in entries, f"{location}: duplicate archive path")
            entries[key] = member.isdir()
            total += member.size
            _require(0 <= member.size <= MAX_MEMBER and total <= MAX_EXPANDED
                     and len(entries) <= 256, f"{location}: archive expansion limit exceeded")
            if member.isfile():
                with archive.extractfile(member) as stream:
                    files[name] = stream.read(member.size + 1)
                _require(len(files[name]) == member.size, f"{location}: truncated archive member")
    for name in entries:
        _require(all(entries.get(str(p), True) for p in PurePosixPath(name).parents),
                 f"{location}: archive file/directory collision")
    return files


def _checksums(data, location):
    result, seen = {}, set()
    for line in data.decode("utf-8-sig").splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        _require(match is not None, f"{location}: malformed checksum entry")
        name = _name(match[2])
        _require(name != "." and name.casefold() not in seen, f"{location}: duplicate checksum path")
        result[name] = match[1].lower()
        seen.add(name.casefold())
    _require(bool(result), f"{location}: empty checksum manifest")
    return result


def _payload_inventory(files):
    fixed = {"inference/predictions.jsonl" + s for s in (
        "", ".raw.jsonl", ".failures.jsonl", ".metadata.json", ".manifest.json")}
    fixed |= {"evaluation/report.json", "evaluation/verification.json", "source_commit.txt"}
    extra = set(files) - fixed
    _require(fixed <= files.keys() and len(extra) == 4, "Missing/extra archive payload files")
    for directory, pattern in (("evaluation", r"evaluation-\d+"), ("logs", r"rag-\d+_\d+")):
        names = [p for p in extra if re.fullmatch(directory + "/" + pattern + r"\.(out|err)", p)]
        _require(len(names) == 2 and {PurePosixPath(p).suffix for p in names} == {".out", ".err"}
                 and len({str(PurePosixPath(p).with_suffix("")) for p in names}) == 1,
                 "Unexpected/missing archived log pair")


def _bundle(bundle_data, checksum_data, basename, expected):
    _require(_hash(expected), "Malformed expected bundle SHA256")
    _require(_checksums(checksum_data, "Outer checksum") == {basename: expected}
             and corpus._sha256(bundle_data) == expected, "Outer bundle checksum mismatch")
    outer = _archive(bundle_data, "Outer bundle")
    groups = {}
    for name, data in outer.items():
        parts = PurePosixPath(name).parts
        _require(len(parts) == 2, "Unexpected outer archive layout")
        groups.setdefault(parts[0], {})[parts[1]] = data
    _require(len(groups) == 4, "Expected exactly four model archives")
    result = []
    for directory, members in sorted(groups.items()):
        archives = [n for n in members if n.endswith(".tar.gz")]
        _require(len(archives) == 1, "Expected one nested archive per model")
        name = archives[0]
        _same(sorted(members), sorted([name, name + ".sha256", "SHA256SUMS"]),
              "Unexpected nested archive inventory")
        digest = corpus._sha256(members[name])
        _same(_checksums(members[name + ".sha256"], "Nested checksum"), {name: digest},
              "Nested archive checksum mismatch")
        payload = _archive(members[name], name)
        sums = _checksums(members["SHA256SUMS"], "Payload checksums")
        _same({p: corpus._sha256(b) for p, b in payload.items()}, sums, "Payload checksum/inventory mismatch")
        _payload_inventory(payload)
        result.append((payload, {"archive_name": directory + "/" + name,
            "archive": _fingerprint(members[name]),
            "payload_manifest": _fingerprint(members["SHA256SUMS"]),
            "payloads": {p: _fingerprint(b) for p, b in sorted(payload.items())}}))
    return result


def _git(*args):
    root = Path(__file__).resolve().parents[2]
    try:
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE, timeout=30)
    except (OSError, subprocess.SubprocessError) as error:
        raise AnalysisError("Local Git provenance unavailable; no fetch or network fallback is permitted") from error


@lru_cache(maxsize=1)
def _experiment_sources():
    """Use immutable local Git objects, never historical working-tree filenames."""
    hashes = {name: corpus._sha256(_git("show", f"{SOURCE_COMMIT}:src/llm_kbc/{name}"))
              for name in SOURCE_FILES}
    config = _object(_git("show", f"{SOURCE_COMMIT}:configs/rag_context_v1.json"), "Pinned model roster")
    return hashes, config["models"]


def _official():
    root = Path(__file__).parent / "_vendor" / "lm_kbc_2026"
    provenance = _object((root / "provenance.json").read_bytes(), "Evaluator provenance")
    _require(provenance["commit"] == EVALUATOR_COMMIT and provenance["modifications"].startswith("None;"),
             "Unexpected official evaluator revision/modifications")
    for name, entry in provenance["files"].items():
        _require(name in {"evaluate.py", "LICENSE"}
                 and corpus._sha256((root / name).read_bytes()) == entry["sha256"],
                 "Vendored evaluator/license checksum mismatch")
    _same(sorted(provenance["files"]), ["LICENSE", "evaluate.py"], "Incomplete evaluator provenance")
    from ._vendor.lm_kbc_2026 import evaluate as official
    return official, provenance


def _identities(rows, label):
    keys = [(r["SubjectEntity"], r["Relation"]) for r in rows]
    _require(len(set(keys)) == len(keys), f"{label}: duplicate query identities")
    return keys


def _metrics(scores, official):
    """Use exactly upstream's ordering and aggregators; never reconstruct F1."""
    return _official_metrics(official, scores) if scores else None


def _check_metrics(actual, expected, label):
    _require(isinstance(actual, dict) and actual.keys() == expected.keys(),
             f"Aggregate metric disagreement: {label} metric inventory")
    for key, value in expected.items():
        recorded = actual[key]
        _require(type(recorded) in (int, float) and recorded == value,
                 f"Aggregate metric disagreement: {label}/{key}: archived {recorded!r}, official {value!r}")


def classify(gold, predicted, tp):
    """Six exhaustive categories on official counts, without object assignments."""
    _require(all(type(v) is int and v >= 0 for v in (gold, predicted, tp))
             and tp <= min(gold, predicted), "Invalid official counts")
    if gold == 0:
        return CATEGORIES[3] if predicted == 0 else CATEGORIES[5]
    if predicted == 0:
        return CATEGORIES[4]
    if tp == gold == predicted:
        return CATEGORIES[0]
    return CATEGORIES[1] if tp else CATEGORIES[2]


def cardinality_bin(count):
    _require(type(count) is int and count >= 0, "Invalid gold cardinality")
    return next(label for bound, label in zip((0, 1, 5, 20, 100, math.inf), BINS) if count <= bound)


def _validate_run(payload, gold, gold_hash, official, provenance, source_hashes, profiles):
    prefix = "inference/predictions.jsonl"
    metadata = _object(payload[prefix + ".metadata.json"], "Inference metadata")
    model = metadata["model_id"]
    _require(model in profiles, "Unexpected model identity")
    binding = metadata["rag"]
    selected = binding["selected_tokenizer"]
    _same(selected["profile"], profiles[model], "Model/tokenizer profile mismatch")
    # This validates recorded serialization, not unavailable native assets.
    rag_inference.context._check_tokenizer_metadata([selected], {"models": [profiles[model]]})
    _require(binding["packing_identity_sha256"] == PACKING_ID, "Packing identity mismatch")
    for value in binding["context_files"].values():
        _require(set(value) == {"sha256", "bytes"} and _hash(value["sha256"])
                 and type(value["bytes"]) is int and value["bytes"] > 0, "Invalid context fingerprint")
    _same(sorted(binding["context_files"]), ["contexts", "manifest"], "Incomplete context fingerprints")
    source = metadata["source"]
    _require(source["commit"] == SOURCE_COMMIT and type(source["working_tree_dirty"]) is bool,
             "Experiment source provenance mismatch")
    _same(source["files_sha256"], source_hashes, "Experiment source hashes mismatch")
    _require(payload["source_commit.txt"] == (SOURCE_COMMIT + "\n").encode("ascii"),
             "Source commit file mismatch")
    config = rag_inference._run_config(binding)
    expected = {"schema_version": "rag-inference-v1", "status": "complete", "shots": 0,
        "prompt_version": rag_inference.context.PROMPT_VERSION,
        "parse_failure_policy": "parse-failure-as-abstention-v1", "configuration": asdict(config),
        "requested_revision": config.revision, "resolved_revision": config.revision,
        "dtype": config.dtype, "thinking": config.thinking, "seed": 0,
        "determinism": "strict", "attention_implementation": "eager", "batch_size": 1,
        "deterministic_algorithms": True, "tf32": False, "model_cache_only": True,
        "loaded_model_type": rag_inference.bench.TARGETS[model][0],
        "loading_class": rag_inference.bench.TARGETS[model][1],
        "selection": {"strategy": "all_packed_records_in_order", "records": len(gold)}}
    expected.update(selected["serialization"])
    for key, value in expected.items():
        _same(metadata.get(key), value, f"Inference provenance mismatch: {key}")
    _require(metadata.get("loaded_model_revision") in (None, config.revision), "Loaded revision mismatch")
    _require(isinstance(metadata["versions"], dict) and bool(metadata["versions"])
             and all(v is None or isinstance(v, str) for v in metadata["versions"].values()), "Invalid library versions")
    _require(isinstance(metadata["generation"], dict), "Missing generation configuration")
    for k, v in {"do_sample": False, "num_beams": 1, "num_return_sequences": 1,
                 "max_new_tokens": 512, "use_cache": True}.items():
        _same(metadata["generation"].get(k), v, f"Recorded generation mismatch: {k}")
    eos = metadata["generation"]["eos_token_id"]
    _require(type(eos) is int and eos >= 0 or isinstance(eos, list) and bool(eos)
             and all(type(v) is int and v >= 0 for v in eos), "Invalid recorded generation EOS")
    ids = selected["serialization"]["special_token_ids"]
    pad = ids["pad_token_id"]
    if pad is None or pad < 0:
        pad = ids["eos_token_id"]
    if pad is None:
        pad = eos[0] if isinstance(eos, list) else eos
    _same(metadata["generation"]["pad_token_id"], pad, "Recorded generation padding mismatch")
    quant = metadata.get("quantization")
    if config.quantization == "none":
        _same(quant, None, "Unquantized loading mismatch")
    else:
        required = ({"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "bfloat16"} if config.quantization == "nf4" else
            {"quant_method": "fp8", "activation_scheme": "static", "weight_block_size": None, "dequantize": True})
        _require(isinstance(quant, dict), "Missing recorded quantization")
        for k, v in required.items():
            _require(k in quant, f"Missing recorded quantization: {k}")
            _same(quant[k], v, f"Recorded quantization mismatch: {k}")
        if config.quantization == "fp8-dequantize":
            checkpoint = metadata["checkpoint_quantization"]
            for k in ("quant_method", "activation_scheme", "weight_block_size"):
                _same(checkpoint[k], required[k], f"Recorded checkpoint quantization mismatch: {k}")
    loaded = metadata.get("loaded_in_4bit")
    _require(loaded is None or type(loaded) is bool and loaded == (config.quantization == "nf4"),
             "Contradictory loaded four-bit state")
    for k in ("model_load_seconds", "inference_runtime_seconds"):
        value = metadata[k]
        _require(type(value) in (int, float) and 0 <= value < float("inf"), "Invalid recorded inference runtime")
    _same(metadata["experiment_identity_sha256"], rag_inference._experiment(binding, config, metadata),
          "Experiment identity mismatch")
    predictions = _rows(payload[prefix], "Predictions")
    for row in predictions:
        validate_prediction(row)
    identities = _identities(gold, "Gold")
    _same(_identities(predictions, "Predictions"), identities, "Prediction coverage/order mismatch")
    inputs = binding["ordered_inputs"]
    _same(_identities(inputs, "Packed inputs"), identities, "Packed input coverage/order mismatch")
    for i, row in enumerate(inputs, 1):
        _require(type(row["input_index"]) is int and row["input_index"] == i
                 and type(row["input_tokens"]) is int and 1 <= row["input_tokens"] <= 3584
                 and all(_hash(row[k]) for k in ("context_record_sha256", "messages_sha256", "input_ids_sha256")),
                 "Invalid ordered packed-input provenance")
    _same(metadata["generation_input_verification"], [{k: row[k] for k in (
        "messages_sha256", "input_tokens", "input_ids_sha256")} for row in inputs],
        "Generation input verification mismatch")
    raw = _rows(payload[prefix + ".raw.jsonl"], "Raw responses")
    _require(len(raw) == len(gold), "Incomplete raw-response coverage")
    failures, flags, valid, numeric = [], [], 0, 0
    for i, (response, prediction, identity) in enumerate(zip(raw, predictions, identities, strict=True), 1):
        _require(isinstance(response.get("response"), str), "Invalid raw model response")
        text = response["response"]
        head = {"input_line": i, "SubjectEntity": identity[0], "Relation": identity[1], "response": text}
        try:
            objects, normalized = _parse_response(text)
        except InferenceError as error:
            objects, normalized, status, reason = [], False, "parse_failed", str(error)
            failures.append({**head, "error": reason})
        else:
            status, reason = "valid", None
            valid += 1
            numeric += int(normalized)
        _same(response, {**head, "parsing_status": status, "error": reason}, "Raw response/status/error mismatch")
        _same(prediction, {"SubjectEntity": identity[0], "Relation": identity[1], "ObjectEntities": objects},
              "Raw response/prediction mismatch")
        flags.append({"parsing_status": PARSING[2] if status == "parse_failed" else PARSING[0] if objects else PARSING[1],
            "numeric_normalized": normalized, "parse_error": reason,
            "raw_response_sha256": corpus._sha256(text.encode("utf-8")),
            "unclosed_array_observation": status == "parse_failed" and text.strip().startswith("[")
                and not text.strip().endswith("]"), "token_budget_exhaustion": None})
    _same(_rows(payload[prefix + ".failures.jsonl"], "Failure log"), failures, "Failure log mismatch")
    counters = {"total_inputs": len(gold), "processed_records": len(gold), "valid_records": valid,
        "parse_failures": len(failures), "format_validity_rate": valid / len(gold),
        "numeric_normalized_responses": numeric, "output_sha256": corpus._sha256(payload[prefix])}
    for k, v in counters.items():
        _same(metadata.get(k), v, f"Inference counter/checksum mismatch: {k}")
    completion = _object(payload[prefix + ".manifest.json"], "Inference completion")
    expected_completion = {"schema_version": "rag-inference-v1", "status": "complete",
        "artifact_role": "standard_rag_predictions", "packing_identity_sha256": PACKING_ID,
        "experiment_identity_sha256": metadata["experiment_identity_sha256"],
        "ordered_inputs_sha256": corpus._sha256(corpus._json_bytes(inputs)),
        "model_profile": profiles[model], "record_count": len(gold),
        "files": {"predictions" + s: _fingerprint(payload[prefix + s]) for s in rag_inference.SUFFIXES}}
    _same(completion, expected_completion, "Inference completion mismatch")
    completion_hash = corpus._sha256(payload[prefix + ".manifest.json"])
    verification = _object(payload["evaluation/verification.json"], "Archived HPC verification")
    _same(verification, {"verification": "tokenizer-backed/output", "predictions": predictions,
        "metadata": metadata, "completion_sha256": completion_hash}, "Archived verification mismatch")
    report = _object(payload["evaluation/report.json"], "Evaluation report")
    for k, v in {"completion_sha256": completion_hash, "prediction_sha256": counters["output_sha256"],
                 "gold_sha256": gold_hash, "model_id": model, "packing_identity_sha256": PACKING_ID,
                 "format_validity_rate": counters["format_validity_rate"],
                 "inference_runtime_seconds": metadata["inference_runtime_seconds"]}.items():
        _same(report.get(k), v, f"Evaluation provenance mismatch: {k}")
    evaluation = report["evaluation"]
    _same([evaluation["benchmark"], evaluation["split"]], ["lm-kbc-2026", "val"], "Evaluation split mismatch")
    details = evaluation["metadata"]
    for k, v in {"upstream": provenance, "tolerance": TOLERANCE, "evaluated_pairs": len(gold)}.items():
        _same(details.get(k), v, f"Evaluator provenance mismatch: {k}")
    for key, digest in (("gold", gold_hash), ("predictions", counters["output_sha256"])):
        _same({k: details[key][k] for k in ("sha256", "input_records")},
              {"sha256": digest, "input_records": len(gold)}, f"Evaluation {key} fingerprint mismatch")
    _require(PureWindowsPath(details["gold"]["path"]).name == "val.jsonl"
             and details["predictions"]["path"] == metadata["output"], "Archived evaluation path mismatch")
    scores = official.evaluate_per_sr_pair(predictions, gold, official.RELATION_TYPE, TOLERANCE)
    metrics = _metrics(scores, official)
    _check_metrics(evaluation["overall"], metrics["*** All Relations ***"], f"{model}/overall")
    relations = {k: v for k, v in metrics.items() if k != "*** All Relations ***"}
    _require(isinstance(evaluation["per_relation"], dict) and evaluation["per_relation"].keys() == relations.keys(),
             "Aggregate metric disagreement: per_relation inventory")
    for relation, values in relations.items():
        _check_metrics(evaluation["per_relation"][relation], values, f"{model}/per_relation/{relation}")
    by_identity = {(r["SubjectEntity"], r["Relation"]): r for r in scores}
    rows = []
    for i, (prediction, identity, flag) in enumerate(zip(predictions, identities, flags, strict=True), 1):
        score = by_identity[identity]
        g, p, t = (score[k] for k in ("total_gt", "total_pred", "tp"))
        objects = prediction["ObjectEntities"]
        exact = len(objects) - len(set(objects))
        normalized = len(objects) - len({official.normalize_string(v) for v in objects})
        rows.append({"schema_version": VERSION, "model_id": model, "input_index": i,
            "SubjectEntity": identity[0], "Relation": identity[1], "score": score,
            "false_positives": p - t, "false_negatives": g - t,
            "gold_cardinality": g, "gold_cardinality_bin": cardinality_bin(g),
            "raw_prediction_count": len(objects), "exact_duplicate_occurrences": exact,
            "normalized_duplicate_occurrences": normalized, "duplicate_predictions": normalized > 0,
            "primary_category": classify(g, p, t), **flag})
    shared = {k: v for k, v in binding.items() if k != "selected_tokenizer"}
    shared["ordered_inputs"] = [{k: v for k, v in row.items() if k not in ("input_tokens", "input_ids_sha256")}
                                for row in inputs]
    return model, rows, {"source": source, "model_profile": profiles[model], "versions": metadata["versions"],
        "generation": metadata["generation"], "experiment_identity_sha256": metadata["experiment_identity_sha256"],
        "packing_identity_sha256": PACKING_ID, "historical_verification": verification["verification"],
        "report_metrics_exactly_equal": True}, shared


def _rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def _group(rows, official, *, include_metrics=True):
    n = len(rows)
    result = {"model_query_instances": n, "gold_object_instances": sum(r["gold_cardinality"] for r in rows),
        "official_prediction_instances": sum(r["score"]["total_pred"] for r in rows),
        "raw_prediction_occurrences": sum(r["raw_prediction_count"] for r in rows),
        "true_positives": sum(r["score"]["tp"] for r in rows),
        "false_positives": sum(r["false_positives"] for r in rows),
        "false_negatives": sum(r["false_negatives"] for r in rows),
        "primary_categories": {k: _rate(sum(r["primary_category"] == k for r in rows), n) for k in CATEGORIES},
        "parsing_statuses": {k: _rate(sum(r["parsing_status"] == k for r in rows), n) for k in PARSING},
        "format_validity": _rate(sum(r["parsing_status"] != PARSING[2] for r in rows), n),
        "numeric_normalized_responses": _rate(sum(r["numeric_normalized"] for r in rows), n),
        "queries_with_duplicates": _rate(sum(r["duplicate_predictions"] for r in rows), n),
        "exact_duplicate_occurrences": sum(r["exact_duplicate_occurrences"] for r in rows),
        "normalized_duplicate_occurrences": sum(r["normalized_duplicate_occurrences"] for r in rows)}
    if include_metrics:
        result["official_metrics"] = _metrics([r["score"] for r in rows], official)
    return result


def _summary(rows, models, official):
    per_model = {}
    for model in models:
        selected = [r for r in rows if r["model_id"] == model]
        per_model[model] = {"overall": _group(selected, official),
            "by_relation": {rel: _group([r for r in selected if r["Relation"] == rel], official)
                            for rel in sorted(official.RELATION_TYPE)},
            "by_gold_cardinality": {b: _group([r for r in selected if r["gold_cardinality_bin"] == b], official) for b in BINS},
            "by_primary_category": {c: _group([r for r in selected if r["primary_category"] == c], official) for c in CATEGORIES},
            "by_parsing_status": {p: _group([r for r in selected if r["parsing_status"] == p], official) for p in PARSING},
            "archived_report_consistency": {"overall": "exact", "per_relation": "exact"}}
    # Never pass repeated cross-model query identities to the official evaluator.
    # Counts/rates pool model-query instances; official metrics stay per model.
    pooled = _group(rows, official, include_metrics=False)
    return {"schema_version": VERSION, "scope": "retrospective_validation_only",
        "unique_dataset_queries": len({(r["SubjectEntity"], r["Relation"]) for r in rows}),
        "unique_gold_objects": sum(r["gold_cardinality"] for r in rows if r["model_id"] == models[0]),
        "model_count": len(models), "model_query_instances": len(rows),
        "pooled_diagnostics": pooled, "per_model": per_model}


def analyze(*, bundle_path, checksum_path, gold_path, output_dir,
            expected_bundle_sha256=BUNDLE_SHA256, expected_gold_sha256=GOLD_SHA256, expected_records=475):
    """Validate all four archives, score retrospectively, publish diagnostics last.

    Explicit expected-input overrides support synthetic fixtures. The CLI keeps
    the reviewed production pins; outputs record every expectation used.
    """
    try:
        return _analyze(Path(bundle_path), Path(checksum_path), Path(gold_path), Path(output_dir),
                        expected_bundle_sha256, expected_gold_sha256, expected_records)
    except AnalysisError:
        raise
    except (DatasetError, InferenceError, corpus.CorpusError, OSError, UnicodeError,
            ValueError, TypeError, KeyError, AttributeError, OverflowError, EOFError,
            tarfile.TarError, zlib.error) as error:
        raise AnalysisError(f"Invalid/incomplete analysis input or publication: {error}") from error


def _analyze(bundle, checksum, gold_path, output, bundle_hash, gold_hash, count):
    _require(type(count) is int and count > 0 and _hash(gold_hash), "Malformed expected gold hash/record count")
    _require(not output.exists() and not output.is_symlink() and output.parent.is_dir(),
             "Output directory must be new, with an existing parent; refusing overwrite")
    _require(not any(p.is_symlink() for p in (output, *output.absolute().parents)), "Output must not traverse symlinks")
    _require(gold_path.name == "val.jsonl" and gold_path.resolve().name == "val.jsonl", "Only explicit val.jsonl gold is supported")
    _require(not output.resolve().is_relative_to(gold_path.parent.resolve()), "Output must be outside the gold directory")
    _require(bundle.stat().st_size <= MAX_COMPRESSED, "Compressed bundle too large")
    inputs = {"bundle": bundle.read_bytes(), "checksum": checksum.read_bytes(), "gold": gold_path.read_bytes()}
    archives = _bundle(inputs["bundle"], inputs["checksum"], bundle.name, bundle_hash)
    _require(corpus._sha256(inputs["gold"]) == gold_hash, "Validation gold SHA256 mismatch")
    official, evaluator = _official()
    gold = [_validate_record(r, f"Validation gold:{i}") for i, r in enumerate(_rows(inputs["gold"], "Validation gold"), 1)]
    _require(len(gold) == count and all(r["Relation"] in official.RELATION_TYPE for r in gold),
             "Gold record count/relations mismatch")
    _identities(gold, "Gold")
    hashes, roster = _experiment_sources()
    profiles = {p["model"]: p for p in roster}
    runs, shared = {}, None
    for payload, fingerprints in archives:
        model, rows, provenance, common = _validate_run(payload, gold, gold_hash, official, evaluator, hashes, profiles)
        _require(model not in runs, "Duplicate model archive")
        if shared is not None:
            _same(common, shared, "Cross-model logical evidence bindings mismatch")
        shared = common
        runs[model] = (rows, {**provenance, "archive": fingerprints})
    _same(sorted(runs), sorted(profiles), "Missing/extra model archives")
    models = list(profiles)
    rows = [r for model in models for r in runs[model][0]]
    summary = _summary(rows, models, official)
    data = {"queries.jsonl": b"".join(corpus._json_bytes(r) for r in rows), "summary.json": corpus._json_bytes(summary)}
    manifest = {"schema_version": VERSION, "policy_version": POLICY, "status": "complete",
        "artifact_role": "gold_aware_validation_diagnostics_not_runtime_features",
        "scope": "retrospective_validation_only", "local_verification": "archive_level_only",
        "expected_inputs": {"bundle_sha256": bundle_hash, "gold_sha256": gold_hash, "records_per_model": count,
            "experiment_source_commit": SOURCE_COMMIT, "packing_identity_sha256": PACKING_ID, "tolerance": TOLERANCE},
        "inputs": {k: _fingerprint(v) for k, v in inputs.items()},
        "model_order": models, "query_order": "model_roster_then_original_gold_file_order",
        "unique_dataset_queries": count, "model_query_instances": len(rows),
        "experiments": {model: runs[model][1] for model in models}, "evaluator": evaluator,
        "analysis_code": {"git_head": _git("rev-parse", "HEAD").decode("ascii").strip(),
            "files_sha256": {name: corpus._sha256((Path(__file__).parent / name).read_bytes())
                for name in (Path(__file__).name, *SOURCE_FILES)}},
        "environment": {"python": platform.python_version(), "pandas": official.pd.__version__,
            "unicode": unicodedata.unidata_version}, "limitations": list(LIMITATIONS),
        "outputs": {name: _fingerprint(value) for name, value in data.items()}}
    # Detect ordinary concurrent input changes before reserving any final path.
    _require(all(path.read_bytes() == inputs[key] for key, path in (
        ("bundle", bundle), ("checksum", checksum), ("gold", gold_path))), "Inputs changed during analysis")
    output.mkdir()
    for name, content in data.items():
        corpus._publish(output / name, content)
    corpus._publish(output / "manifest.json", corpus._json_bytes(manifest))
    return summary


def load_analysis(output_dir):
    """Check completion and output hashes; does not replay original input archives."""
    try:
        root = Path(output_dir)
        manifest = _object((root / "manifest.json").read_bytes(), "Analysis completion manifest")
        _same([manifest["schema_version"], manifest["policy_version"], manifest["status"], manifest["scope"]],
              [VERSION, POLICY, "complete", "retrospective_validation_only"], "Unsupported/incomplete analysis manifest")
        _same(sorted(manifest["outputs"]), sorted(OUTPUTS), "Incomplete analysis outputs")
        for name, entry in manifest["outputs"].items():
            _same(_fingerprint((root / name).read_bytes()), entry, "Analysis output fingerprint mismatch")
        return manifest
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise AnalysisError(f"Incomplete/invalid analysis output: {error}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checksum", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True, help="Pinned validation val.jsonl; never test gold")
    parser.add_argument("--output", type=Path, required=True, help="New diagnostic directory; parent must exist")
    args = parser.parse_args(argv)
    try:
        analyze(bundle_path=args.bundle, checksum_path=args.checksum, gold_path=args.gold, output_dir=args.output)
    except (AnalysisError, ModuleNotFoundError) as error:
        parser.error(str(error))
    print(f"Completed validation diagnostics: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
