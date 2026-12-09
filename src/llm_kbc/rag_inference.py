"""Single-generation Standard RAG over frozen contexts; scoring is separate."""

import argparse
import copy
import json
import math
import re
import time
from dataclasses import asdict
from pathlib import Path

from . import benchmark as bench, evidence_corpus as corpus, rag_context as context, zero_shot
from .prediction_io import load_predictions, validate_prediction

VERSION = "rag-inference-v1"
EMPTY_EVIDENCE_POLICY = "matched-empty-evidence-v1"
VAL_SHA256 = "ba86b53ac38eb4b23b80391b291e5987ff4bbfe79827596fc09751b1bb0ce2be"
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/rag_context_v1.json"
Error = zero_shot.InferenceError
SUFFIXES = ("", ".raw.jsonl", ".failures.jsonl", ".metadata.json")
# These 4.57 controls may be absent from newer GenerationConfig schemas. Their
# neutral values remain readable; their active forms are never approved here.
_LEGACY_GENERATION_DEFAULTS = {"low_memory": None, "penalty_alpha": None, "dola_layers": None,
    "diversity_penalty": 0.0, "num_beam_groups": 1, "constraints": None, "force_words_ids": None}
_INACTIVE_SAMPLING = {"temperature", "top_k", "top_p", "min_p", "typical_p", "epsilon_cutoff", "eta_cutoff"}


def _same(actual, expected, description):
    if corpus._json_bytes(actual) != corpus._json_bytes(expected):
        raise Error(f"Inconsistent {description}")


def _files(paths):
    return {key: {"sha256": bench._sha256(Path(path)), "bytes": Path(path).stat().st_size}
            for key, path in paths.items()}


def _configuration(value):
    config = context.validate_configuration(value)
    _same(config, context.load_configuration(DEFAULT_CONFIG), "approved Standard RAG configuration")
    return config


def _binding(records, manifest, contexts_path, model):
    selected = next((p for p in manifest["tokenizers"] if p["profile"]["model"] == model), None)
    if selected is None:
        raise Error("Model is not in the approved packed roster")
    inputs = []
    for r in records:
        measured = r["final_serialization"][model]
        inputs.append({"input_index": r["input_index"],
            "SubjectEntity": r["query_provenance"]["subject"], "Relation": r["query_provenance"]["relation_id"],
            "context_record_sha256": context._digest(r), "messages_sha256": r["messages_sha256"],
            "input_tokens": measured["input_tokens"], "input_ids_sha256": measured["input_ids_sha256"]})
    if (len({(i["SubjectEntity"], i["Relation"]) for i in inputs}) != len(inputs)
            or len({i["messages_sha256"] for i in inputs}) != len(inputs)):
        raise Error("Duplicate packed inference identities/messages")
    return {"packing_identity_sha256": manifest["packing_identity_sha256"],
        "context_files": _files({"contexts": contexts_path, "manifest": str(contexts_path) + ".manifest.json"}),
        "upstream": manifest["inputs"], "packing_implementation_sha256": manifest["implementation_sha256"],
        "packing_library_versions": manifest["library_versions"],
        "selected_tokenizer": selected, "ordered_inputs": inputs}


def _load(*, contexts_path, configuration, model, expected_packing_identity,
          retrieval_path, assembly_dir, discovery_path, discovery_cache_dir,
          store_dir=None, revision_cache_dir=None, cache_dir=None, model_caches=None,
          expected_count=None, structural_only=False, empty_evidence=False):
    if type(empty_evidence) is not bool:
        raise Error("empty_evidence must be a boolean")
    if empty_evidence and (structural_only or model != context._ROSTER[0]):
        raise Error("Matched empty evidence requires Qwen3.5 and native tokenizer verification")
    if type(structural_only) is not bool:
        raise Error("structural_only must be a boolean verification option")
    if not isinstance(expected_packing_identity, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_packing_identity):
        raise Error("Expected packing identity must be an explicit lowercase SHA256")
    config = _configuration(configuration)
    if model not in [p["model"] for p in config["models"]]:
        raise Error("Unsupported Standard RAG model")
    records, manifest = context.load_contexts(contexts_path, configuration=config,
        verify_tokenization=not structural_only, retrieval_path=retrieval_path,
        assembly_dir=assembly_dir, discovery_path=discovery_path, discovery_cache_dir=discovery_cache_dir,
        store_dir=store_dir, revision_cache_dir=revision_cache_dir, cache_dir=cache_dir,
        model_caches=model_caches, expected_count=expected_count)
    if manifest["packing_identity_sha256"] != expected_packing_identity:
        raise Error("Unexpected packing identity")
    binding = _binding(records, manifest, contexts_path, model)
    if empty_evidence:
        records, binding = _empty_evidence(records, binding, dict(cache_dir=cache_dir, model_caches=model_caches))
    return records, binding


def _empty_evidence(records, binding, options):
    """Derive messages from verified contexts; preserve their original source binding."""
    binding = copy.deepcopy(binding)
    original_inputs = copy.deepcopy(binding["ordered_inputs"])
    transformed, controls = [], []
    for record, identity in zip(records, original_inputs, strict=True):
        messages = copy.deepcopy(record["messages"])
        user = json.loads(messages[1]["content"])
        if not user["evidence"]:
            controls.append(identity["input_index"])
        user["evidence"] = []
        messages[1]["content"] = corpus._json_bytes(user).decode("utf-8").rstrip("\n")
        if identity["input_index"] in controls:
            _same(messages, record["messages"], "unchanged empty-evidence control")
        transformed.append({"messages": messages, "messages_sha256": bench._chat_hash(messages)})
    binding["evidence_ablation"] = {
        "policy": EMPTY_EVIDENCE_POLICY, "original_ordered_inputs": original_inputs,
        "unchanged_input_indices": controls, "unchanged_input_count": len(controls),
        "changed_input_count": len(records) - len(controls),
    }
    # Reuse the native preflight and tensor-format checks, never archived counts.
    _selected(transformed, binding, options, recompute=True)
    return transformed, binding


def _run_config(binding):
    p = binding["selected_tokenizer"]["profile"]
    return bench.RunConfig(model=p["model"], revision=p["revision"], shots=0, seed=0,
        max_new_tokens=512, context_limit=4096, dtype=p["dtype"], quantization=p["quantization"],
        thinking=p["thinking"], determinism="strict")


def _expectations(binding):
    return {"chat_template_configuration": copy.deepcopy(binding["selected_tokenizer"]["serialization"]["chat_template_configuration"]),
        "records": {r["messages_sha256"]: {key: r[key] for key in
            ("messages_sha256", "input_tokens", "input_ids_sha256")} for r in binding["ordered_inputs"]}}


def _selected(records, binding, options, *, recompute=False):
    config = _run_config(binding)
    cache = (options.get("model_caches") or {}).get(config.model, options.get("cache_dir"))
    inventory = context._assets(binding["selected_tokenizer"]["profile"], cache)
    _same(inventory, binding["selected_tokenizer"]["assets"], "selected tokenizer assets")
    prompts = [{"SubjectEntity": i["SubjectEntity"], "Relation": i["Relation"], "messages": copy.deepcopy(r["messages"])}
               for r, i in zip(records, binding["ordered_inputs"], strict=True)]
    tokenizer, preflight = bench._tokenizer_preflight(config, prompts, cache,
        local_files_only=True, native_tokens_only=True)
    context._check_loaded_assets(tokenizer, binding["selected_tokenizer"]["profile"], inventory, cache)
    _same({k: preflight[k] for k in context._PREFLIGHT_KEYS}, binding["selected_tokenizer"]["serialization"],
        "selected native serialization")
    for r, prompt, expected in zip(records, prompts, binding["ordered_inputs"], strict=True):
        _same(prompt["messages"], r["messages"], "preflight logical messages")
        if recompute:
            original = copy.deepcopy(expected)
            expected.update(messages_sha256=r["messages_sha256"], input_tokens=prompt["input_tokens"],
                            input_ids_sha256=prompt["input_ids_sha256"])
            if expected["input_index"] in binding["evidence_ablation"]["unchanged_input_indices"]:
                _same(expected, original, "unchanged control native serialization")
        _same({"input_tokens": prompt["input_tokens"], "input_ids_sha256": prompt["input_ids_sha256"]},
            {k: expected[k] for k in ("input_tokens", "input_ids_sha256")}, "selected preflight count/hash")
    expected = _expectations(binding)
    # Packed expectations remain authoritative, even after native comparison.
    preflight["prompt_token_hashes"] = {k: v["input_ids_sha256"] for k, v in expected["records"].items()}
    for r in records:
        bench._verified_batch(tokenizer, copy.deepcopy(r["messages"]), preflight["chat_template_configuration"],
            expected["records"][r["messages_sha256"]], expected_chat=expected["chat_template_configuration"])
    _same(context._assets(binding["selected_tokenizer"]["profile"], cache), inventory, "assets after CPU preflight")
    return config, cache, tokenizer, preflight, expected


def _source():
    source = bench._source_provenance()
    source["files_sha256"].update(context._implementations())
    source["files_sha256"][Path(__file__).name] = bench._sha256(Path(__file__))
    return source


def _experiment(binding, config, metadata):
    return context._digest({"schema_version": VERSION, "binding": binding, "configuration": asdict(config),
        "inference_implementation_sha256": metadata["source"]["files_sha256"],
        "inference_library_versions": metadata["versions"], "generation": metadata["generation"],
        "prompt_version": context.PROMPT_VERSION, "parse_failure_policy": "parse-failure-as-abstention-v1"})


def _generation_policy(generation):
    """Compare supplied controls with the unchanged producer's native defaults.

    Sparse test/older serializations may omit defaults. Extra defaults exposed by
    the installed Transformers schema are accepted, not guessed; unknown fields
    fail closed. This checks recorded policy, not historical execution authenticity.
    """
    from transformers import GenerationConfig

    reference = {**_LEGACY_GENERATION_DEFAULTS, **GenerationConfig(
        do_sample=False, num_beams=1, num_return_sequences=1, max_new_tokens=512,
        use_cache=True, eos_token_id=generation["eos_token_id"], pad_token_id=generation["pad_token_id"],
    ).to_dict()}
    for key, value in generation.items():
        if key not in reference:
            raise Error(f"Unsupported generation control: {key}; use the recorded Transformers environment")
        if key == "transformers_version":
            if not isinstance(value, str) or not value:
                raise Error("Invalid generation Transformers version")
        elif key in _INACTIVE_SAMPLING:
            # With sampling disabled and all alternative modes neutral, these
            # warpers are inactive. Still require well-formed numeric metadata.
            if value is not None and (type(value) not in (int, float)
                    or type(value) is float and not math.isfinite(value)
                    or value < 0 or key == "top_k" and type(value) is not int
                    or key not in ("temperature", "top_k") and value > 1):
                raise Error(f"Invalid inactive sampling parameter: {key}")
        elif (type(value) in (int, float) and type(reference[key]) in (int, float)
                and value == reference[key]):
            continue  # Equivalent JSON numeric spellings of neutral defaults.
        else:
            _same(value, reference[key], f"generation {key}")


def _runtime(metadata, binding):
    config = _run_config(binding)
    expected = {"model_id": config.model, "requested_revision": config.revision,
        "shots": 0, "seed": 0, "dtype": config.dtype, "thinking": config.thinking, "determinism": "strict",
        "attention_implementation": "eager", "batch_size": 1, "deterministic_algorithms": True,
        "tf32": False, "model_cache_only": True, "loaded_model_type": bench.TARGETS[config.model][0],
        "configuration": asdict(config), "prompt_version": context.PROMPT_VERSION,
        "parse_failure_policy": "parse-failure-as-abstention-v1", "status": "complete"}
    for k, v in binding["selected_tokenizer"]["serialization"].items():
        expected[k] = v
    for key, value in expected.items():
        _same(metadata.get(key), value, f"runtime {key}")
    revision = metadata.get("loaded_model_revision")
    if revision is not None and revision != config.revision:
        raise Error("Contradictory loaded model revision")
    generation = metadata.get("generation")
    if not isinstance(generation, dict):
        raise Error("Missing actual generation configuration")
    for key, value in {"do_sample": False, "num_beams": 1, "num_return_sequences": 1,
                       "max_new_tokens": 512, "use_cache": True}.items():
        _same(generation.get(key), value, f"generation {key}")
    eos = generation.get("eos_token_id")
    if not ((type(eos) is int and eos >= 0) or (isinstance(eos, list) and eos
            and all(type(v) is int and v >= 0 for v in eos))):
        raise Error("Invalid recorded EOS")
    ids = binding["selected_tokenizer"]["serialization"]["special_token_ids"]
    pad = ids["pad_token_id"]
    if pad is None or pad < 0:
        pad = ids["eos_token_id"]
    if pad is None:
        pad = eos[0] if isinstance(eos, list) else eos
    _same(generation.get("pad_token_id"), pad, "generation padding")
    _generation_policy(generation)
    quant = metadata.get("quantization")
    required = ({"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True,
                 "bnb_4bit_compute_dtype": "bfloat16"} if config.quantization == "nf4" else
        {"quant_method": "fp8", "activation_scheme": "static", "weight_block_size": None, "dequantize": True}
        if config.quantization == "fp8-dequantize" else None)
    if required is None:
        _same(quant, None, "unquantized loading")
    else:
        if not isinstance(quant, dict):
            raise Error("Missing quantization configuration")
        for key, value in required.items():
            _same(quant.get(key), value, f"quantization {key}")
    if config.quantization == "fp8-dequantize":
        checkpoint = metadata.get("checkpoint_quantization")
        if not isinstance(checkpoint, dict):
            raise Error("Missing reviewed checkpoint quantization")
        for key in ("quant_method", "activation_scheme", "weight_block_size"):
            _same(checkpoint.get(key), required[key], f"checkpoint quantization {key}")
    if metadata.get("loaded_in_4bit") is not None and type(metadata["loaded_in_4bit"]) is not bool:
        raise Error("Invalid exposed four-bit state")
    if config.quantization == "nf4" and metadata.get("loaded_in_4bit") is False:
        raise Error("Contradictory loaded four-bit state")
    versions = metadata.get("versions")
    if not isinstance(versions, dict) or not versions or any(
            v is not None and not isinstance(v, str) for v in versions.values()):
        raise Error("Invalid recorded software versions")
    _same(metadata.get("generation_input_verification"), list(_expectations(binding)["records"].values()),
        "ordered actual generation-input verification")


def _rows(path):
    try:
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    except (ValueError, OSError) as error:
        raise Error(f"Invalid inference artifact {path}: {error}") from error


def _outputs(output, binding):
    rows = list(load_predictions(output))
    raw = _rows(str(output) + ".raw.jsonl")
    failures = _rows(str(output) + ".failures.jsonl")
    metadata = json.loads(Path(str(output) + ".metadata.json").read_bytes())
    if len(rows) != len(binding["ordered_inputs"]) or len(raw) != len(rows):
        raise Error("Incomplete inference coverage")
    expected_failures, valid, numeric = [], 0, 0
    for index, (prediction, response, identity) in enumerate(zip(rows, raw, binding["ordered_inputs"], strict=True), 1):
        if not isinstance(response, dict) or not isinstance(response.get("response"), str):
            raise Error("Invalid raw response")
        head = {"input_line": index, "SubjectEntity": identity["SubjectEntity"], "Relation": identity["Relation"],
                "response": response["response"]}
        try:
            objects, normalized = zero_shot._parse_response(response["response"])
        except Error as error:
            objects, status, reason = [], "parse_failed", str(error)
            expected_failures.append({**head, "error": reason})
        else:
            status, reason = "valid", None
            valid += 1
            numeric += int(normalized)
        _same(response, {**head, "parsing_status": status, "error": reason}, "ordered raw response")
        _same(prediction, {"SubjectEntity": identity["SubjectEntity"], "Relation": identity["Relation"],
                           "ObjectEntities": objects}, "prediction/raw correspondence")
    _same(failures, expected_failures, "parse failure log")
    counters = {"total_inputs": len(rows), "processed_records": len(rows), "valid_records": valid,
        "parse_failures": len(rows) - valid, "numeric_normalized_responses": numeric,
        "format_validity_rate": valid / len(rows), "output_sha256": bench._sha256(output)}
    for key, value in counters.items():
        _same(metadata.get(key), value, f"metadata {key}")
    _same(metadata.get("rag"), binding, "packed input provenance")
    _same(metadata.get("schema_version"), VERSION, "inference metadata version")
    _same(metadata.get("selection"), {"strategy": "all_packed_records_in_order", "records": len(rows)}, "selection")
    source = metadata.get("source")
    if (not isinstance(source, dict) or not isinstance(source.get("commit"), str)
            or not re.fullmatch(r"[0-9a-f]{40}", source["commit"])
            or type(source.get("working_tree_dirty")) is not bool
            or not isinstance(source.get("files_sha256"), dict)
            or not {Path(__file__).name, "benchmark.py", "rag_context.py", "zero_shot.py", "prediction_io.py"}
                <= source["files_sha256"].keys()
            or any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v)
                   for v in source["files_sha256"].values())):
        raise Error("Invalid inference source provenance")
    for key in ("model_load_seconds", "inference_runtime_seconds"):
        value = metadata.get(key)
        if type(value) not in (int, float) or not 0 <= value < float("inf"):
            raise Error("Invalid inference runtime")
    _runtime(metadata, binding)
    _same(metadata.get("experiment_identity_sha256"), _experiment(binding, _run_config(binding), metadata), "experiment identity")
    return rows, metadata


def _completion(output, binding, metadata):
    role = "matched_empty_evidence_predictions" if "evidence_ablation" in binding else "standard_rag_predictions"
    return {"schema_version": VERSION, "status": "complete", "artifact_role": role,
        "packing_identity_sha256": binding["packing_identity_sha256"],
        "experiment_identity_sha256": _experiment(binding, _run_config(binding), metadata),
        "ordered_inputs_sha256": context._digest(binding["ordered_inputs"]),
        "model_profile": binding["selected_tokenizer"]["profile"], "record_count": len(binding["ordered_inputs"]),
        "files": _files({"predictions" + suffix: str(output) + suffix for suffix in SUFFIXES})}


def run(*, output_root, run_id, preflight_only=False, **options):
    """Verify every context, then load at most one model and generate once per row."""
    if "structural_only" in options:
        raise Error("structural_only is permitted only by verify(); run requires native reconstruction")
    if not Path(output_root).is_absolute() or ".." in Path(output_root).parts:
        raise Error("Output root must be absolute and must not contain traversal components")
    records, binding = _load(structural_only=False, **options)
    config, cache, tokenizer, preflight, expected = _selected(records, binding, options)
    root = Path(output_root)
    if "evidence_ablation" in binding:
        root = root / EMPTY_EVIDENCE_POLICY
    output = bench.output_path(root / binding["packing_identity_sha256"], config, run_id)
    if preflight_only:
        return {"status": "preflight_only", "model": config.model,
            "packing_identity_sha256": binding["packing_identity_sha256"], "verified_records": len(records),
            "generation_input_counts_and_hashes_verified": True,
            **({"evidence_ablation": {k: v for k, v in binding["evidence_ablation"].items()
                if k != "original_ordered_inputs"}} if "evidence_ablation" in binding else {})}
    generate, runtime = bench._load_generator(config, tokenizer, preflight, cache,
        verified_inputs=expected, local_files_only=True)
    _same(context._assets(binding["selected_tokenizer"]["profile"], cache),
          binding["selected_tokenizer"]["assets"], "assets after model loading")
    source = _source()
    output.parent.mkdir(parents=True, exist_ok=False)
    metadata = {**runtime, "schema_version": VERSION, "configuration": asdict(config), "rag": binding,
        "source": source,
        "shots": 0, "prompt_version": context.PROMPT_VERSION, "output": str(output.resolve()),
        "selection": {"strategy": "all_packed_records_in_order", "records": len(records)},
        "total_inputs": len(records), "status": "running", "processed_records": 0,
        "valid_records": 0, "parse_failures": 0, "format_validity_rate": None,
        "numeric_normalized_responses": 0, "parse_failure_policy": "parse-failure-as-abstention-v1",
        "inference_runtime_seconds": 0.0}
    metadata["experiment_identity_sha256"] = _experiment(binding, config, metadata)

    def timed(messages):
        start = time.perf_counter()
        try:
            return generate(messages)
        finally:
            metadata["inference_runtime_seconds"] += time.perf_counter() - start

    zero_shot._run_prepared([(r["SubjectEntity"], r["Relation"]) for r in binding["ordered_inputs"]],
        [copy.deepcopy(r["messages"]) for r in records], timed, metadata, output)
    checked_records, checked_binding = _load(structural_only=False, **options)
    _same(checked_records, records, "contexts after inference")
    _same(checked_binding, binding, "upstream/packed inputs after inference")
    _same(_source()["files_sha256"], source["files_sha256"], "inference implementation after execution")
    _, finalized = _outputs(output, binding)
    corpus._publish(Path(str(output) + ".manifest.json"), corpus._json_bytes(_completion(output, binding, finalized)))
    return {"predictions": str(output), "metadata": finalized}


def verify(*, predictions, structural_only=False, **options):
    """Output replay plus upstream verification; native reconstruction is default."""
    output = Path(predictions)
    manifest_bytes = Path(str(output) + ".manifest.json").read_bytes()
    records, binding = _load(structural_only=structural_only, **options)
    rows, metadata = _outputs(output, binding)
    if manifest_bytes != corpus._json_bytes(_completion(output, binding, metadata)):
        raise Error("Incomplete or inconsistent inference completion manifest")
    return {"verification": "structural/output" if structural_only else "tokenizer-backed/output",
        "predictions": rows, "metadata": metadata, "completion_sha256": bench._sha256(Path(str(output) + ".manifest.json"))}


def report(*, data_dir, split, predictions, **options):
    """Full aligned train/val scoring only; gold is accessed exclusively here."""
    if "structural_only" in options:
        raise Error("structural_only is permitted only by verify(); report requires native reconstruction")
    from .evaluation.lm_kbc_2026 import LMKBC2026Evaluator

    if split not in ("train", "val"):
        raise Error("Only explicit train/val gold may be evaluated")
    checked = verify(predictions=predictions, structural_only=False, **options)
    gold = Path(data_dir) / f"{split}.jsonl"
    fingerprint = bench._sha256(gold)
    if fingerprint != (VAL_SHA256 if split == "val" else bench.TRAIN_SHA256):
        raise Error("Scoring dataset differs from the official reviewed split")
    identities = bench._inputs(gold)
    predicted = [(r["SubjectEntity"], r["Relation"]) for r in checked["predictions"]]
    if identities != predicted or split == "val" and len(identities) != 475:
        raise Error("Predictions must align with the complete ordered scoring split; do not score the pilot")
    scores = LMKBC2026Evaluator().evaluate(data_dir=Path(data_dir), split=split, predictions_path=Path(predictions))
    if bench._sha256(gold) != fingerprint:
        raise Error("Gold changed during offline reporting")
    if (bench._sha256(Path(predictions)) != checked["metadata"]["output_sha256"]
            or bench._sha256(Path(str(predictions) + ".manifest.json")) != checked["completion_sha256"]):
        raise Error("Inference artifacts changed during offline reporting")
    return {"evaluation": asdict(scores), "completion_sha256": checked["completion_sha256"],
        "prediction_sha256": checked["metadata"]["output_sha256"], "gold_sha256": fingerprint,
        "format_validity_rate": checked["metadata"]["format_validity_rate"],
        "inference_runtime_seconds": checked["metadata"]["inference_runtime_seconds"],
        "model_id": options["model"], "packing_identity_sha256": options["expected_packing_identity"],
        **({"evidence_ablation": {k: v for k, v in checked["metadata"]["rag"]["evidence_ablation"].items()
            if k != "original_ordered_inputs"}} if "evidence_ablation" in checked["metadata"]["rag"] else {})}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "verify", "report"):
        cmd = commands.add_parser(name)
        for flag in ("contexts", "config", "retrieval", "assembly", "discovery", "discovery-cache-dir",
                     "store-dir", "revision-cache-dir", "cache-dir"):
            cmd.add_argument("--" + flag, type=Path, required=True)
        cmd.add_argument("--model", choices=context._ROSTER, required=True)
        cmd.add_argument("--model-cache", action="append", default=[], metavar="MODEL=HUB_CACHE")
        cmd.add_argument("--expected-packing-identity", required=True)
        cmd.add_argument("--expected-records", type=int)
        cmd.add_argument("--empty-evidence", action="store_true",
                         help="Qwen-only matched ablation: empty the verified evidence list and re-tokenize")
        if name == "run":
            cmd.add_argument("--output-root", required=True, type=Path)
            cmd.add_argument("--run-id", required=True)
            cmd.add_argument("--preflight-only", action="store_true")
        else:
            cmd.add_argument("--predictions", required=True, type=Path)
            if name == "verify":
                cmd.add_argument("--structural-only", action="store_true")
            else:
                cmd.add_argument("--data-dir", required=True, type=Path)
                cmd.add_argument("--split", required=True, choices=("train", "val"))
    args = parser.parse_args(argv)
    try:
        caches = {}
        for item in args.model_cache:
            model, sep, path = item.partition("=")
            if not sep or model not in context._ROSTER or not path or model in caches:
                raise Error("Expected unique --model-cache MODEL=HUB_CACHE")
            caches[model] = Path(path)
        options = dict(contexts_path=args.contexts, configuration=context.load_configuration(args.config),
            retrieval_path=args.retrieval, assembly_dir=args.assembly, discovery_path=args.discovery,
            discovery_cache_dir=args.discovery_cache_dir, store_dir=args.store_dir,
            revision_cache_dir=args.revision_cache_dir, cache_dir=args.cache_dir, model_caches=caches,
            model=args.model, expected_packing_identity=args.expected_packing_identity, expected_count=args.expected_records)
        if args.empty_evidence:
            options["empty_evidence"] = True
        if args.command == "run":
            result = run(**options, output_root=args.output_root, run_id=args.run_id, preflight_only=args.preflight_only)
        elif args.command == "verify":
            result = verify(**options, predictions=args.predictions, structural_only=args.structural_only)
        else:
            result = report(**options, predictions=args.predictions, data_dir=args.data_dir, split=args.split)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as error:
        parser.exit(2, f"Standard RAG failed: {error}\n")
    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
