"""Deterministic retrospective casebook; selection is separate from enrichment.

Consumes trusted frozen diagnostics, never scores, matches evidence or generates
answers. Human interpretations belong outside the deterministic outputs.
"""

import argparse
import hashlib
import html
import math
import platform
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from . import rag_cross_model_diagnostics as cross
from .prediction_io import validate_prediction

native = cross.upstream
parent, attribution, coverage = native.parent, native.attribution, native.coverage
VERSION = "rag-casebook-v1"
POLICY_VERSION = "rag-casebook-selection-v1"
SEED = 0
EXCERPTS = 4
FILES = ("cases.jsonl", "casebook.md")
Limits = native.Limits
CasebookError = native.DiagnosticError
_require, _same, _digest = native._require, native._same, native._digest
_encoded = native.corpus._json_bytes
AVAILABILITY = {"full_candidate_availability", "partial_candidate_availability",
                "resolved_no_usable_evidence", "unresolved_discovery"}
LIMITATIONS = [
    "Deliberately stratified retrospective validation sample; not population-representative.",
    "Mentions are not entailment, factual correctness, inferability or causal evidence.",
    "Evaluator credit is not independent factual verification; inherited numeric quirks remain.",
    "Absent coverage does not establish absent knowledge; covered failures do not establish ignored evidence.",
    "Exclusive success does not establish a uniquely learned fact; shared failures need not share a cause.",
    "Scale flags do not prove unit errors. No prediction correction or new matching is performed.",
    "Historical full article/section/passage text and packed messages are unavailable in these archives.",
    "Witness excerpts and offsets describe normalized text, not exact original-source spans.",
    "Recorded max_new_tokens is not observed exhaustion; output-token counts and stopping reasons are missing.",
    "Historical dirty flags, native evidence/tokenizer replay, shared-evidence dependence and relation/cardinality confounding remain.",
    "Immutable inputs/source required; disk hashes do not attest loaded code or eliminate filesystem races.",
    "No causal attribution, RAVEC effectiveness or RAVEC novelty is established.",
]


@dataclass(frozen=True)
class Inputs:
    objects_archive: Path
    coverage_archive: Path
    cross_model_archive: Path
    inference_bundle: Path


@dataclass(frozen=True)
class Pins:
    objects: str = "cbaa280c12769b63a36637737e8b982d1a82266c45c340309f45b6a212ce09fc"
    coverage: str = "665f508c114b9b3ffe298eaf2968832958906c7fbf1baea49e5036b456e35c3f"
    cross_model: str = "9369801f0fa010633a8a8b27830298c3774f01bdc4933994839b2e28be9cf311"
    bundle: str = parent.BUNDLE_SHA256


def slots(models):
    """The slot order, rather than input iteration order, controls allocation."""
    _require(isinstance(models, list) and len(models) == len(set(models)) == 4
             and all(isinstance(m, str) and m for m in models), "Four ordered models required")
    return ([f"G{i}" for i in range(1, 5)] + [f"F{i}" for i in range(1, 6)]
            + [f"H{i}" for i in range(1, 4)]
            + [f"{letter}{i}" for letter in "DBCAE" for i in range(1, 4)])


def selection_key(slot, candidate):
    """Exact canonical JSON key: sorted keys, compact UTF-8, no NaN, one LF."""
    return _digest({"policy_version": POLICY_VERSION, "seed": SEED, "slot_id": slot,
                    "query_id": candidate["query_id"], "gold_id": candidate["gold_id"],
                    "model_id": candidate["model_id"]})


def _candidate(slot, query, group=None, model=None):
    return {"slot": slot, "query_id": query["query_id"], "Relation": query["Relation"],
            "gold_id": group["gold_id"] if group else None, "model_id": model,
            "unit": "query" if group is None else "model_gold" if model else "gold_group"}


def _defined(metric):
    _same(set(metric), {"value", "reason"}, "Published metric fields")
    value = metric["value"]
    if metric["reason"] is not None:
        _require(isinstance(metric["reason"], str) and value is None, "Undefined metric")
        return None
    _require(type(value) in (int, float) and math.isfinite(value), "Finite published metric required")
    return value


def candidates(queries, groups, numerical, models):
    """Pure selection projection. No predictions, excerpts or human labels enter."""
    order = slots(models)
    qi = native._index(queries, lambda q: q["query_id"], "selection query")
    gi = native._index(groups, lambda g: g["gold_id"], "selection group")
    ni = native._index(numerical, lambda n: (n["model_id"], n["query_id"]), "numerical query")
    result = []
    for q in qi.values():
        n = q["gold_cardinality"]
        native._count(n)
        if all(r["score"]["tp"] < n for r in q["models"]):
            h = "H1" if q["Relation"] == "awardWonBy" and n > 100 else "H2" if (
                q["Relation"] == "awardWonBy" and 21 <= n <= 100) else "H3" if (
                q["Relation"] != "awardWonBy" and 6 <= n <= 20) else None
            if h:
                result.append(_candidate(h, q))
    for g in gi.values():
        q = qi[g["query_id"]]
        _same(g["Relation"], q["Relation"], "Candidate relation")
        vector = g["model_outcomes"]
        if g["fully_resolved"] and vector.count("M") == 1 and vector.count("U") == 3:
            result.append(_candidate(f"G{vector.index('M') + 1}", q, g))
        if g["Relation"] not in coverage.lexical.NUMERIC_RELATIONS:
            p = g["policies"]["string_aliases"]
            if not (g["fully_resolved"] and p["eligible"]):
                continue
            if g["shared_failure"]:
                pattern = p["pattern"]
                if pattern == "00000":
                    source = q["source_availability"]["status"]
                    raw = p["stages"][cross.STAGES[0]]
                    a = "A1" if (source == "full_candidate_availability"
                        and g["availability"][cross.STAGES[0]] == "verified_nonempty"
                        and raw["status"] == "absent" and not raw["excluded_observation"]) else (
                        "A2" if source == "unresolved_discovery" else "A3" if source in (
                            "partial_candidate_availability", "resolved_no_usable_evidence") else None)
                    if a:
                        result.append(_candidate(a, q, g))
                for pattern_value, letter in (("10000", "B"), ("11100", "C"), ("11111", "D")):
                    if pattern == pattern_value:
                        result.extend(_candidate(f"{letter}{i}", q, g) for i in range(1, 4))
            if "M" in vector and p["stages"][cross.STAGES[-1]]["status"] in ("absent", "ambiguous_only"):
                result.extend(_candidate(f"E{i}", q, g) for i in range(1, 4))
            continue
        for i, model in enumerate(models):
            n = ni[model, g["query_id"]]
            index = g["gold_group_index"]
            if vector[i] == "M":
                p = g["policies"]["numeric_exact_aliases"]
                if p["eligible"] and not p["stages"][cross.STAGES[-1]]["covered"]:
                    result.append(_candidate("F4", q, g, model))
            if vector[i] != "U":
                continue
            p = g["policies"]["numeric_tolerance_aliases"]
            if p["eligible"] and p["stages"][cross.STAGES[-1]]["covered"]:
                result.append(_candidate("F5", q, g, model))
            rows = [r for r in n["populations"]["unmatched_gold_proximity"]
                    if r["anchor"] == {"gold_group_index": index}]
            _require(len(rows) == 1, "One unmatched-gold proximity row per uncredited gold")
            row = rows[0]
            _same(row["candidate_count"], len(row["candidates"]), "Proximity candidate count")
            error = _defined(row["metrics"]["absolute_relative_error"])
            unique = len(row["candidates"]) == 1
            if unique:
                counterpart = row["candidates"][0]
                _same(counterpart["gold_group_index"], index, "Proximity anchor")
                prediction_index = counterpart["prediction_index"]
                value = n["gold_values"][index]
                positive = value["classification"] == "finite" and value["value"] > 0
                rejected = any(t["prediction_index"] == prediction_index and any(
                    e["gold_group_index"] == index and e["skip_reason"] is None
                    and e["official_comparison"]["within_tolerance"] is False
                    for e in t["examined_gold"]) for t in n["trace"])
                if positive and rejected and error is not None and .05 < error <= .10:
                    result.append(_candidate("F1", q, g, model))
                if error is not None and error >= 1:
                    result.append(_candidate("F2", q, g, model))
            scale = row["scale"]
            _require(type(scale["all_eligible"]) is bool and isinstance(scale["all_factors"], list), "Scale summary")
            if row["candidates"] and scale["all_eligible"] and scale["all_factors"]:
                _require(all(c["scale"]["eligible"] is True for c in row["candidates"]), "Scale eligibility")
                _same(scale["all_factors"], [f for f in attribution.FACTORS
                    if all(f in c["scale"]["factors"] for c in row["candidates"])], "Scale factor intersection")
                result.append(_candidate("F3", q, g, model))
    _require(all(c["slot"] in order for c in result), "Unknown candidate slot")
    return result


def select(catalogue, models):
    """Allocate all 27 slots without discarding model-gold candidates beforehand."""
    order, seen, chosen, accounting = slots(models), set(), [], []
    used, relation_counts, category_counts, awards = set(), Counter(), Counter(), 0
    for c in catalogue:
        _same(set(c), {"slot", "query_id", "Relation", "gold_id", "model_id", "unit"}, "Candidate fields")
        _require(c["slot"] in order and parent._hash(c["query_id"]) and isinstance(c["Relation"], str)
                 and c["Relation"].strip(), "Candidate identity")
        expected_unit = "query" if c["slot"].startswith("H") else "model_gold" if c["slot"].startswith("F") else "gold_group"
        _same(c["unit"], expected_unit, "Candidate analytical unit")
        _require((c["gold_id"] is None if expected_unit == "query" else parent._hash(c["gold_id"]))
                 and (c["model_id"] in models if expected_unit == "model_gold" else c["model_id"] is None), "Focal identity")
        key = (c["slot"], c["query_id"], c["gold_id"], c["model_id"])
        _require(key not in seen, "Duplicate candidate")
        seen.add(key)
    for slot in order:
        rows = [c for c in catalogue if c["slot"] == slot]
        duplicate = [c for c in rows if c["query_id"] in used]
        capped = [c for c in rows if c["query_id"] not in used and c["Relation"] == "awardWonBy" and awards >= 4]
        available = [c for c in rows if c["query_id"] not in used
                     and not (c["Relation"] == "awardWonBy" and awards >= 4)]
        if available:
            c = min(available, key=lambda c: (category_counts[slot[0], c["Relation"]], relation_counts[c["Relation"]],
                selection_key(slot, c), c["query_id"], c["gold_id"] or "", c["model_id"] or ""))
            chosen.append({**c, "selection_key": selection_key(slot, c)})
            used.add(c["query_id"])
            relation_counts[c["Relation"]] += 1
            category_counts[slot[0], c["Relation"]] += 1
            awards += c["Relation"] == "awardWonBy"
        accounting.append({"slot": slot, "analytical_unit": "query" if slot[0] == "H" else "model_gold" if slot[0] == "F" else "gold_group",
            "eligible_candidates": len(rows), "distinct_eligible_queries": len({c["query_id"] for c in rows}),
            "excluded_prior_query": len(duplicate), "excluded_award_cap": len(capped),
            "selected": int(bool(available)), "unfilled_reason": None if available else
            "no_eligible_candidates" if not rows else "prior_query_and_or_award_cap"})
    return chosen, accounting


def _ref(archive, member, row=None, **identity):
    result = {"archive_role": archive["role"], "archive": archive["archive"], "member": member,
              "file": archive["fingerprints"][member]}
    if row is not None:
        result["record_sha256"] = _digest(row)
    return {**result, **identity}


def _cross_manifest(a, root, limits):
    m = native._json(a["files"]["diagnostics/manifest.json"].read_bytes())
    expected = {"schema_version", "status", "scope", "policy", "model_order", "gold_sha256", "input_archive",
        "expected_sha256", "upstream_completion", "upstream_payloads", "limits", "analysis_code", "source_hash_semantics",
        "environment", "verification_scope", "native_evidence_reconstructed", "native_tokenizers_replayed", "outputs", "limitations"}
    _same(set(m), expected, "Cross-model completion fields")
    _same([m["schema_version"], m["status"], m["scope"], m["policy"]],
          [cross.VERSION, "complete", "retrospective_validation_only", cross.POLICY], "Cross-model completion contract")
    _same(m["outputs"], {n: a["fingerprints"]["diagnostics/" + n] for n in cross.FILES}, "Cross-model outputs")
    _same(m["verification_scope"], cross.POLICY["verification"], "Cross-model verification scope")
    _same(m["limitations"], cross.LIMITATIONS, "Cross-model limitation contract")
    _require(isinstance(m["environment"], dict) and set(m["environment"]) == {"python"}
             and isinstance(m["environment"]["python"], str) and m["environment"]["python"].strip(), "Cross-model environment")
    _require(isinstance(m["limits"], dict) and set(m["limits"]) == set(asdict(Limits()))
             and all(type(v) is int and v > 0 for v in m["limits"].values()), "Cross-model recorded limits")
    _require(isinstance(m["analysis_code"], dict) and m["analysis_code"]
             and all(isinstance(k, str) and parent._hash(v) for k, v in m["analysis_code"].items()), "Cross-model source hashes")
    _same(m["source_hash_semantics"], "raw-executed-file-bytes-not-Git-blobs; no newline normalization", "Source fingerprint semantics")
    _same([m["native_evidence_reconstructed"], m["native_tokenizers_replayed"]], [False, False], "Replay scope")
    _require(type(m["native_evidence_reconstructed"]) is bool and type(m["native_tokenizers_replayed"]) is bool,
             "Replay scope types")
    cross._fingerprint(m["input_archive"])
    _same(m["expected_sha256"], m["input_archive"]["sha256"], "Cross-model expected input")
    _same(a["fingerprints"]["src/llm_kbc/rag_cross_model_diagnostics.py"]["sha256"],
          m["analysis_code"]["rag_cross_model_diagnostics.py"], "Cross-model source snapshot")
    embedded = _encoded(m["upstream_completion"])
    _same(parent._fingerprint(embedded), m["upstream_payloads"]["diagnostics/manifest.json"], "Embedded completion fingerprint")
    p = root / "embedded.json"
    p.write_bytes(embedded)
    gm, models, gold = cross._manifest({"files": {"diagnostics/manifest.json": p},
        "fingerprints": m["upstream_payloads"]}, limits)
    _same(m["model_order"], models, "Cross-model order")
    _same(m["gold_sha256"], gold, "Cross-model gold fingerprint")
    _same(gm["schema_version"], native.VERSION, "Embedded diagnostics version")
    return m, gm, models, gold


def _load_archives(inputs, pins, root, limits):
    archives = []
    specs = ((inputs.objects_archive, pins.objects, "objects", "analysis/", (*attribution.FILES, "manifest.json")),
             (inputs.coverage_archive, pins.coverage, "coverage", "coverage/", (*coverage.FILES, "manifest.json")),
             (inputs.cross_model_archive, pins.cross_model, "cross_model", "diagnostics/", (*cross.FILES, "manifest.json")))
    for path, pin, role, prefix, names in specs:
        destination = root / role
        destination.mkdir()
        a = native._unpack(Path(path), pin, destination, {prefix + n for n in names}, limits)
        archives.append({**a, "role": role})
    ob, cv, cr = archives
    xm, gm, models, gold = _cross_manifest(cr, root, limits)
    parents = gm["upstream"]
    for a, embedded, prefix in ((ob, parents[1], "analysis/"), (cv, parents[2], "coverage/")):
        _same(a["archive"], embedded["archive"], "Actual parent archive binding")
        _same(a["fingerprints"], embedded["payloads"], "Actual parent inventory binding")
        _same(native._json(a["files"][prefix + "manifest.json"].read_bytes()), embedded["completion"], "Actual parent completion")
    pm, om, cm = [p["completion"] for p in parents]
    _same(pm["inputs"]["bundle"]["sha256"], pins.bundle, "Trusted inference bundle binding")
    bundle = native._fingerprint(Path(inputs.inference_bundle), min(limits.compressed, parent.MAX_COMPRESSED))
    _same(bundle, pm["inputs"]["bundle"], "Actual inference bundle fingerprint")
    payloads = parent._bundle(Path(inputs.inference_bundle).read_bytes(),
        f"{pins.bundle}  {Path(inputs.inference_bundle).name}\n".encode(), Path(inputs.inference_bundle).name, pins.bundle)
    runs = {}
    for payload, fingerprint in payloads:
        metadata = native._json(payload["inference/predictions.jsonl.metadata.json"])
        model = metadata["model_id"]
        _require(model in models and model not in runs, "Unexpected/duplicate model archive")
        _same(fingerprint, pm["experiments"][model]["archive"], "Nested model payload provenance")
        _same(metadata["experiment_identity_sha256"], pm["experiments"][model]["experiment_identity_sha256"], "Run identity")
        completion = native._json(payload["inference/predictions.jsonl.manifest.json"])
        _same([completion["schema_version"], completion["status"], metadata["status"]],
              ["rag-inference-v1", "complete", "complete"], "Inference completion")
        for suffix in parent.rag_inference.SUFFIXES:
            _same(completion["files"]["predictions" + suffix], parent._fingerprint(payload["inference/predictions.jsonl" + suffix]), "Inference file completion")
        _same(completion["model_profile"], pm["experiments"][model]["model_profile"], "Inference model profile")
        _same(completion["packing_identity_sha256"], cm["packing_identity_sha256"], "Shared packing identity")
        profile = completion["model_profile"]
        _same(metadata["rag"]["selected_tokenizer"]["profile"], profile, "Native model profile binding")
        _same([metadata[k] for k in ("requested_revision", "resolved_revision", "loaded_model_revision")],
              [profile["revision"]] * 3, "Pinned runtime model revision")
        _same(metadata["generation"], pm["experiments"][model]["generation"], "Recorded generation binding")
        _same(metadata["source"], pm["experiments"][model]["source"], "Historical inference source binding")
        _same(metadata["output_sha256"], fingerprint["payloads"]["inference/predictions.jsonl"]["sha256"], "Prediction output fingerprint")
        _same(metadata["rag"]["packing_identity_sha256"], cm["packing_identity_sha256"], "Runtime packing identity")
        runs[model] = (payload, metadata, fingerprint)
    _same(set(runs), set(models), "Complete model archives")
    return archives, xm, gm, models, gold, runs


def _run_rows(runs, queries, models):
    """Validate raw/parsed correspondence without evaluating any prediction."""
    official, _ = parent._official()
    result = {}
    for model in models:
        payload, metadata, fingerprint = runs[model]
        parsed = parent._rows(payload["inference/predictions.jsonl"], "Predictions")
        raw = parent._rows(payload["inference/predictions.jsonl.raw.jsonl"], "Raw generations")
        _same([len(parsed), len(raw)], [len(queries)] * 2, "Complete raw/prediction coverage")
        failures = []
        for q, prediction, response in zip(queries, parsed, raw, strict=True):
            validate_prediction(prediction)
            _same([prediction[k] for k in ("SubjectEntity", "Relation")], [q[k] for k in ("SubjectEntity", "Relation")], "Prediction identity/order")
            _same([response[k] for k in ("SubjectEntity", "Relation", "input_line")],
                  [q[k] for k in ("SubjectEntity", "Relation", "input_index")], "Raw identity/order")
            _require(isinstance(response["response"], str), "Raw response type")
            try:
                values, _ = parent._parse_response(response["response"])
            except parent.InferenceError as error:
                values, status, reason = [], "parse_failed", str(error)
                failures.append({k: response[k] for k in ("input_line", "SubjectEntity", "Relation", "response") } | {"error": reason})
            else:
                status, reason = "valid", None
            _same(prediction["ObjectEntities"], values, "Original strict prediction correspondence")
            _same([response["parsing_status"], response["error"]], [status, reason], "Raw parsing/error contract")
            nodes = attribution._prediction_nodes(values, official, q["query_id"], model,
                metadata["experiment_identity_sha256"], metadata["output_sha256"])
            result[model, q["query_id"]] = (prediction, response, nodes)
        _same(parent._rows(payload["inference/predictions.jsonl.failures.jsonl"], "Failures"), failures, "Failure log")
    return result


def _recorded_attribution(row, number):
    """Validate recorded relationships, without solving or rescoring matches."""
    ng, np = len(row["gold"]), len(row["predictions"])
    official, _ = parent._official()
    if number is None:
        edges = row["compatibility_edges"]
        _require(isinstance(edges, list), "Recorded string compatibility edges")
        pairs = []
        for edge in edges:
            _same(set(edge), {"gold_group_index", "prediction_index"}, "Compatibility edge fields")
            g, p = edge["gold_group_index"], edge["prediction_index"]
            _require(type(g) is int and type(p) is int and 0 <= g < ng and 0 <= p < np, "Compatibility edge indices")
            pairs.append((g, p))
        _same(len(pairs), len(set(pairs)), "Duplicate compatibility edges")
        witness = row["witness"]
        _same(witness["role"], "non_authoritative_maximum_matching_witness", "Matching witness role")
        selected = [(v["gold_group_index"], v["prediction_index"]) for v in witness["pairs"]]
        _require(all(type(g) is int and type(p) is int and 0 <= g < ng and 0 <= p < np for g, p in selected)
                 and len(selected) == row["score"]["tp"] and len({g for g, p in selected}) == len(selected)
                 and len({p for g, p in selected}) == len(selected) and all(v in pairs for v in selected), "Recorded matching witness")
        keys = [official.normalize_string(p["value"]) for p in row["predictions"]]
        _same([p["prediction_index"] for p in row["predictions"]], list(range(np)), "String prediction indices")
        _same([p["normalized_key"] for p in row["predictions"]], keys, "String normalized prediction keys")
        _same(len(keys), len(set(keys)), "Duplicate normalized prediction nodes")
        index = {key: p for p, key in enumerate(keys)}
        expected = []
        for g, group in enumerate(row["gold"]):
            aliases = {official.normalize_string(alias) for alias in group["aliases"]}
            expected.extend((g, p) for p in sorted({index[key] for key in aliases if key in index}))
        _same(pairs, expected, "Complete normalized string compatibility edges")
        return
    for operand in (*number["gold_values"], *number["prediction_values"]):
        _same(operand, attribution._parsed(operand["text"], official)[1], "Official parsed operand/text binding")
    native._numeric_statuses(row, number, row["score"]["tp"])
    credits = {t["credited_gold_group_index"] for t in number["trace"] if t["credited_gold_group_index"] is not None}
    for name in attribution.POPULATIONS:
        rows = number["populations"][name]
        anchors = []
        for r in rows:
            _same(r["candidate_count"], len(r["candidates"]), "Numeric counterpart count")
            anchors.append(_digest(r["anchor"]))
            for value in r["metrics"].values():
                _defined(value)
            for c in r["candidates"]:
                g, p = c["gold_group_index"], c["prediction_index"]
                _require(type(g) is int and type(p) is int and 0 <= g < ng and 0 <= p < np, "Numeric counterpart identity")
                _same(c["gold_officially_matched"], g in credits, "Counterpart gold credit")
                _same(c["prediction_officially_matched"], row["predictions"][p]["status"] == "official_greedy_matched", "Counterpart prediction credit")
        _same(len(anchors), len(set(anchors)), "Duplicate numerical anchors")


def _align(archives, models, gold, runs, limits):
    ob, cv, cr = archives
    cq, units = native._coverage_queries(cv["files"]["coverage/queries.jsonl"], gold, limits)
    # Validate full metadata hashes without retaining the 430 MB query inventory.
    for row in native._rows(cv["files"]["coverage/queries.jsonl"], limits):
        q = cq[row["query_id"]]
        q["positions"] = {s: record["positions"] for s, record in row["stages"].items()}
        for u in [*(u for r in row["stages"].values() for u in r["units"]), *row["heading_title_units"]]:
            _require(isinstance(u["doc_id"], str) and u["doc_id"].strip() and type(u["page_id"]) is int
                     and u["page_id"] > 0 and isinstance(u["revision_id"], str) and u["revision_id"].strip(), "Historical evidence identity types")
            _same(u["unit_id"], "unit-" + _digest({k: v for k, v in u.items() if k != "unit_id"}), "Evidence unit metadata fingerprint")
    original_queries = list(native._rows(cr["files"]["diagnostics/queries.jsonl"], limits))
    original_groups = list(native._rows(cr["files"]["diagnostics/groups.jsonl"], limits))
    objects = native._index(native._rows(ob["files"]["analysis/objects.jsonl"], limits), lambda r: (r["model_id"], r["query_id"]), "Object model-query")
    numbers = native._index(native._rows(ob["files"]["analysis/numerical.jsonl"], limits), lambda r: (r["model_id"], r["query_id"]), "Numeric model-query")
    co = native._index(native._rows(cv["files"]["coverage/objects.jsonl"], limits), lambda r: (r["query_id"], r["gold_id"]), "Coverage gold")
    expected = {(m, qid) for m in models for qid in cq}
    _same(set(objects), expected, "Complete model-query objects")
    _same(set(numbers), {key for key in expected if cq[key[1]]["Relation"] in coverage.lexical.NUMERIC_RELATIONS}, "Complete numerical population")
    _same(set(co), {(qid, gid) for qid, q in cq.items() for gid in q["gold_ids"]}, "Complete coverage gold population")
    _same([q["query_id"] for q in original_queries], list(cq), "Cross-model ordered coverage")
    raw = _run_rows(runs, list(cq.values()), models)
    for (qid, gid), cov in co.items():
        _same([cov[k] for k in ("query_id", "SubjectEntity", "Relation")], [cq[qid][k] for k in ("query_id", "SubjectEntity", "Relation")], "Coverage gold identity")
    projected_queries, projected_objects = [], []
    for model in models:
        for qid, q in cq.items():
            row = objects[model, qid]
            _same(row["schema_version"], attribution.VERSION, "Object record version")
            _same([row[k] for k in ("SubjectEntity", "Relation", "input_index")], [q[k] for k in ("SubjectEntity", "Relation", "input_index")], "Object identity")
            prediction, response, nodes = raw[model, qid]
            _same([{k: v for k, v in p.items() if k != "status"} for p in row["predictions"]], nodes, "Prediction identities/occurrences")
            _same(row["raw_response_sha256"], hashlib.sha256(response["response"].encode()).hexdigest(), "Raw response fingerprint")
            status = "parse_failure_abstention" if response["parsing_status"] == "parse_failed" else "parsed_nonempty" if nodes else "parsed_empty"
            _same(row["parsing_status"], status, "Attribution parsing status")
            _same(row["raw_prediction_count"], len(prediction["ObjectEntities"]), "Original prediction count")
            _same([g["gold_id"] for g in row["gold"]], q["gold_ids"], "Gold identity/order")
            local = []
            for g in row["gold"]:
                cov = co[qid, g["gold_id"]]
                for k in ("gold_id", "gold_group_index", "evidence_object_index", "aliases", "aliases_sha256"):
                    _same(g[k], cov[k], "Gold alias/index binding")
                policies = {name: {**{k: p[k] for k in ("applicable", "eligible", "pattern")},
                    "stages": {s: {k: state[k] for k in ("covered", "eligible", "excluded_observation", "status")}
                               for s, state in p["stages"].items()}} for name, p in cov["policies"].items()}
                outcome = native._outcome(g["status"])
                policies = {name: {**p, "flags": native.diagnostic_flags(outcome, p)} for name, p in policies.items()}
                local.append({"schema_version": native.VERSION, "model_id": model,
                    **{k: q[k] for k in ("input_index", "SubjectEntity", "Relation", "query_id")},
                    **{k: cov[k] for k in ("gold_id", "gold_group_index", "evidence_object_index", "aliases", "aliases_sha256")},
                    "coverage_record_sha256": _digest(cov), "object_record_sha256": _digest(row),
                    "attribution_status": g["status"], "outcome": outcome, "parsing_status": status,
                    "availability": q["availability"], "source_availability": q["source_availability"]["status"], "policies": policies})
            projected_objects.extend(local)
            score = row["score"]
            if q["Relation"] in coverage.lexical.NUMERIC_RELATIONS:
                n = numbers[model, qid]
                for k in ("model_id", "query_id", "SubjectEntity", "Relation", "input_index", "raw_response_sha256", "parent_record_sha256", "parsing_status"):
                    _same(n[k], row[k], "Numeric header binding")
                _same(n["tp"], score["tp"], "Recorded numeric TP")
                _same(n["gold_statuses"], [g["status"] for g in row["gold"]], "Recorded numeric gold credit")
                _same(n["prediction_statuses"], [p["status"] for p in row["predictions"]], "Recorded numeric prediction credit")
                _same([v["text"] for v in n["gold_values"]], [g["aliases"][0] for g in row["gold"]], "Numeric first alias")
                _same([v["text"] for v in n["prediction_values"]], [p["value"] for p in row["predictions"]], "Numeric prediction text")
            _recorded_attribution(row, numbers.get((model, qid)))
            projected_queries.append({"schema_version": native.VERSION, "model_id": model,
                **{k: q[k] for k in ("input_index", "query_id", "SubjectEntity", "Relation", "gold_cardinality", "gold_ids", "source_availability", "availability")},
                "coverage_query_sha256": q["upstream_record_sha256"], "parent_record_sha256": row["parent_record_sha256"],
                "object_record_sha256": _digest(row), "parsing_status": status, "parse_error": response["error"],
                "raw_response_sha256": row["raw_response_sha256"], "score": score,
                "false_positives": score["total_pred"] - score["tp"], "false_negatives": score["total_gt"] - score["tp"],
                "prediction_attribution_references": [{k: p[k] for k in ("prediction_id", "prediction_index", "status")} for p in row["predictions"]],
                "attribution_counts": dict(sorted(Counter(o["outcome"] for o in local).items())),
                "diagnostic_counts": {p: {f: sum(o["policies"][p]["flags"][f] is True for o in local) for f in native.FLAGS} for p in cross.POLICIES}})
    groups, queries = cross.align(projected_queries, projected_objects, models, gold)
    _same(groups, original_groups, "Frozen cross-model group projection")
    _same(queries, original_queries, "Frozen cross-model query projection")
    cm = native._json(cv["files"]["coverage/manifest.json"].read_bytes())
    om = native._json(ob["files"]["analysis/manifest.json"].read_bytes())
    _same(cm["selected_query_ids"], list(cq), "Coverage manifest identity order")
    _same(om["record_counts"], {"objects": len(objects), "numerical": len(numbers)}, "Object manifest population")
    _same(cm["object_binding"]["verified_model_query_instances"], len(objects), "Coverage manifest model-query population")
    for q in queries:
        _require(q["source_availability"]["status"] in AVAILABILITY, "Unsupported source availability")
    return queries, groups, objects, numbers, co, cq, units, raw


def _observations(archive, co, cq, units, selected, limits):
    """Stream witnesses, keeping full bodies only for selected focal groups.

    All policy reference populations are verified. No original text is searched.
    """
    expected, flags, inventories = {}, {}, {}
    for qid, q in cq.items():
        rows = [co[qid, gid] for gid in q["gold_ids"]]
        inventories[qid] = coverage._alias_inventory([r["aliases"] for r in rows], q["Relation"] in coverage.lexical.NUMERIC_RELATIONS)
        for row, inventory in zip(rows, inventories[qid], strict=True):
            _same(row["alias_inventory"], inventory, "Query-wide alias ambiguity inventory")
            for policy, p in row["policies"].items():
                _require(set(p["stages"][cross.STAGES[4]]["witness_ids"]) <= set(p["stages"][cross.STAGES[3]]["witness_ids"])
                         <= set(p["stages"][cross.STAGES[2]]["witness_ids"]), "Occurrence-level passage subset")
                for stage, state in p["stages"].items():
                    refs = state["witness_ids"]
                    _require(isinstance(refs, list) and len(refs) == len(set(refs)), "Duplicate witness reference")
                    _require(state["eligible"] or not refs, "Ineligible policy witness references")
                    flags[qid, row["gold_id"], policy, stage] = [False, False, False]
                    for wid in refs:
                        expected.setdefault(wid, set()).add((qid, row["gold_id"], policy, stage))
            for primary, any_alias in (("string_primary", "string_aliases"), ("numeric_exact_primary", "numeric_exact_aliases"),
                                       ("numeric_tolerance_primary", "numeric_tolerance_aliases")):
                for stage in row["policies"][primary]["stages"]:
                    _require(set(row["policies"][primary]["stages"][stage]["witness_ids"])
                             <= set(row["policies"][any_alias]["stages"][stage]["witness_ids"]), "Primary occurrence containment")
    focal = {(c["query_id"], c["gold_id"]) for c in selected if c["gold_id"] is not None}
    query_only = {c["query_id"] for c in selected if c["gold_id"] is None}
    retained, previews, counts, seen = {}, defaultdict(list), Counter(), set()
    for line, w in enumerate(native._rows(archive["files"]["coverage/witnesses.jsonl"], limits), 1):
        wid, uid, qid, gid = w["witness_id"], w["unit_id"], w["query_id"], w["gold_id"]
        _require(wid not in seen and wid in expected, "Duplicate/orphan witness")
        seen.add(wid)
        _same(wid, "witness-" + _digest({k: v for k, v in w.items() if k not in ("witness_id", "stages", "stage_positions")}), "Witness identity")
        _require((qid, gid) in co and uid in units, "Witness group/unit identity")
        _same({k: w.get(k) for k in ("doc_id", "page_id", "revision_id", "text_sha256", "passage_id")},
              {k: units[uid][k] for k in ("doc_id", "page_id", "revision_id", "text_sha256", "passage_id")}, "Witness source provenance")
        _require(isinstance(w["stages"], list) and w["stages"] and len(w["stages"]) == len(set(w["stages"])), "Witness stage population")
        _same(set(w["stages"]), {r[3] for r in expected[wid]}, "Witness stage references")
        _require(type(w["alias_index"]) is int and 0 <= w["alias_index"] < len(co[qid, gid]["aliases"]), "Witness alias index")
        alias = inventories[qid][co[qid, gid]["gold_group_index"]][w["alias_index"]]
        _require(alias["eligible"], "Unsupported witness alias")
        _same(w["ambiguity_reasons"], alias["ambiguity_reasons"], "Witness ambiguity reasons")
        _require(type(w["start"]) is int and type(w["end"]) is int and type(w["normalized_text_length"]) is int
                 and 0 <= w["start"] < w["end"] <= w["normalized_text_length"], "Witness normalized offsets")
        native._witness_annotations(w, units[uid])
        if w["matching_policy"] != "string":
            _numeric_witness(w, alias)
        _same(w["stage_positions"], {s: cq[qid]["positions"][s][w["passage_id"]] for s in w["stages"]
              if s in cross.STAGES and w["passage_id"] in cq[qid]["positions"][s]}, "Frozen witness ranks/positions")
        for q, g, policy, stage in expected[wid]:
            _same((q, g), (qid, gid), "Witness query/gold reference")
            _require(uid in cq[qid]["memberships"][stage], "Witness stage/unit membership")
            _require(not policy.endswith("primary") or w["alias_index"] == 0, "Primary witness alias")
            wanted = "string" if policy.startswith("string") else "numeric_tolerance" if "tolerance" in policy else "numeric_exact"
            _same(w["matching_policy"], wanted, "Witness matching policy")
            if wanted == "string":
                _same(w["matched_text"], alias["normalized_alias"], "Witness normalized alias identity")
            f = flags[qid, gid, policy, stage]
            f[0] |= not w["ambiguity_reasons"] and not w["exclusion_reasons"]
            f[1] |= bool(w["ambiguity_reasons"]) and not w["exclusion_reasons"]
            f[2] |= bool(w["exclusion_reasons"])
        counts[qid] += 1
        item = {**w, "artifact_reference": _ref(archive, "coverage/witnesses.jsonl", w, line=line),
                "excerpt_representation": "normalized_unicode_text; offsets_not_original_source"}
        if (qid, gid) in focal:
            retained[wid] = item
        elif qid in query_only:
            previews[qid].append(item)
            previews[qid] = sorted(previews[qid], key=lambda w: w["witness_id"])[:EXCERPTS]
    _same(seen, set(expected), "Complete witness coverage")
    for (qid, gid, policy, stage), (covered, ambiguous, excluded) in flags.items():
        state = co[qid, gid]["policies"][policy]["stages"][stage]
        status = "covered" if covered else "ambiguous_only" if ambiguous else "absent"
        _same(state["covered"], covered, "Witness-derived coverage")
        _same(state["excluded_observation"], excluded, "Witness-derived exclusions")
        if state["eligible"]:
            _same(state["status"], status, "Witness-derived observation state")
    return retained, previews, counts


def _numeric_witness(witness, alias):
    """Validate one recorded mention/alias relationship, never search evidence."""
    observed = coverage._numeric(witness["matched_text"])
    gold = coverage._numeric(alias["alias"])
    _require(observed is not None and gold is not None, "Eligible numerical witness operands")
    _same(witness["numeric_value"], str(observed), "Numerical witness normalized value")
    _same(witness["absolute_distance_fraction"], str(abs(Fraction(observed) - Fraction(gold))),
          "Numerical witness absolute distance")
    _require(coverage.numeric_match(observed, gold, tolerance=witness["matching_policy"] == "numeric_tolerance"),
             "Numerical witness policy/alias relationship")


def _enrich(selected, catalogue, queries, groups, objects, numbers, co, cq, units, raw, archives, witnesses, previews, counts, limits, runs, bundle_fp):
    qi, gi = {q["query_id"]: q for q in queries}, {g["gold_id"]: g for g in groups}
    selected_qids = {c["query_id"] for c in selected}
    records = {}
    # A second streaming pass retains original metadata only for selected queries.
    for row in native._rows(archives[1]["files"]["coverage/queries.jsonl"], limits):
        if row["query_id"] in selected_qids:
            records[row["query_id"]] = row
    result = []
    for c in selected:
        qid, gid = c["query_id"], c["gold_id"]
        q, inventory = qi[qid], records[qid]
        group = gi[gid] if gid is not None else None
        ws = sorted((w for w in witnesses.values() if (w["query_id"], w["gold_id"]) == (qid, gid)), key=lambda w: w["witness_id"]) if gid else previews[qid]
        source_units = {u["unit_id"]: u for stage in inventory["stages"].values() for u in stage["units"]}
        source_units.update({u["unit_id"]: u for u in inventory["heading_title_units"]})
        for w in ws:
            for stage, position in w["stage_positions"].items():
                _require(stage in inventory["stages"], "Witness position channel")
                _same(position, inventory["stages"][stage]["positions"][w["passage_id"]], "Witness frozen rank/packed position")
        model_rows = []
        for model_record in q["models"]:
            model = model_record["model_id"]
            row, (prediction, response, _) = objects[model, qid], raw[model, qid]
            provenance = runs[model][2]
            def reference(member, value):
                return {"archive_role": "inference_bundle", "archive": bundle_fp,
                        "nested_archive_name": provenance["archive_name"], "nested_archive": provenance["archive"],
                        "member": member, "file": provenance["payloads"][member], "input_line": q["input_index"], "record_sha256": _digest(value)}
            model_rows.append({**model_record, "predictions": prediction["ObjectEntities"], "raw_response": response["response"],
                "focal_outcome": group["model_outcomes"][[m["model_id"] for m in q["models"]].index(model)] if group else None,
                "parsing_error_category": "strict_parse_failure" if response["parsing_status"] == "parse_failed" else None,
                "attribution": {k: row[k] for k in ("attribution_policy", "compatibility_edges", "witness", "predictions")},
                "raw_record_reference": reference("inference/predictions.jsonl.raw.jsonl", response),
                "prediction_record_reference": reference("inference/predictions.jsonl", prediction),
                "object_record_reference": _ref(archives[0], "analysis/objects.jsonl", row, model_id=model, query_id=qid),
                "numerical": numbers.get((model, qid)),
                "numerical_record_reference": _ref(archives[0], "analysis/numerical.jsonl", numbers[model, qid], model_id=model, query_id=qid) if (model, qid) in numbers else None})
        case_id = _digest({"policy_version": POLICY_VERSION, "slot": c["slot"], "query_id": qid, "gold_id": gid, "model_id": c["model_id"]})
        memberships = sorted((v for v in catalogue if v["query_id"] == qid), key=lambda v: (v["slot"], v["gold_id"] or "", v["model_id"] or ""))
        result.append({"schema_version": VERSION, "case_id": case_id, "category": c["slot"][0], "slot": c["slot"],
            "selection": c, "eligible_memberships": memberships,
            "query": {k: q[k] for k in ("query_id", "input_index", "SubjectEntity", "Relation", "gold_cardinality")},
            "focal_gold": {k: group[k] for k in ("gold_id", "gold_group_index", "evidence_object_index", "aliases", "aliases_sha256")} if group else None,
            "focal_model": c["model_id"], "models": model_rows,
            "coverage": co[qid, gid] if gid else None,
            "source_availability": q["source_availability"], "evidence_availability": q["availability"],
            "stage_inventories": {s: {"unit_ids": sorted(cq[qid]["memberships"][s]), "positions": inventory["stages"][s]["positions"]} for s in cross.STAGES},
            "evidence_units": [source_units[uid] for uid in sorted({w["unit_id"] for w in ws})],
            "witnesses": ws, "witness_inventory_count": len(ws) if gid else counts[qid],
            "gold_inventory_reference": _ref(archives[2], "diagnostics/groups.jsonl", query_id=qid, gold_ids=q["gold_ids"]),
            "query_inventory_reference": _ref(archives[1], "coverage/queries.jsonl", inventory, query_id=qid),
            "witness_inventory_reference": _ref(archives[1], "coverage/witnesses.jsonl", query_id=qid, gold_id=gid),
            "evidence_completeness": {"bounded_normalized_witness_excerpts": True, "full_historical_text": False,
                "full_cleaned_sections": False, "full_passage_text": False, "full_packed_messages": False, "native_tokenizer_replay": False},
            "limitations": LIMITATIONS})
    return result


def render(cases):
    """Escape untrusted source/model text; annotations are never generated here."""
    lines = ["# Retrospective Standard RAG casebook", "", "Stratified illustrations, not causal explanations or a representative sample.", ""]
    for case in cases:
        q = case["query"]
        lines += [f"## {case['slot']} — {case['case_id']}", "", "<pre>Subject: " + html.escape(q['SubjectEntity'])
                  + "\nRelation: " + html.escape(q['Relation']) + f"; gold groups: {q['gold_cardinality']}</pre>", "",
                  "Full historical text and packed messages are unavailable; excerpts below are normalized text.", ""]
        for model in case["models"]:
            lines += [f"<h3>{html.escape(model['model_id'])}</h3>", "", f"TP={model['score']['tp']}, FP={model['false_positives']}, FN={model['false_negatives']}; {model['parsing_status']}",
                      "", "Original raw response:", "<pre>" + html.escape(model["raw_response"]) + "</pre>", ""]
        for w in case["witnesses"][:EXCERPTS]:
            lines += [f"Normalized witness {w['witness_id']}; stages: {', '.join(w['stages'])}",
                      "<pre>" + html.escape(w["excerpt"]) + "</pre>", ""]
        lines += [f"Displayed excerpts: {min(EXCERPTS, len(case['witnesses']))}; omitted: {case['witness_inventory_count'] - min(EXCERPTS, len(case['witnesses']))}.",
                  "Complete references and provenance are in cases.jsonl and the pinned witness inventory.", ""]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _build(inputs, pins, limits):
    _require(isinstance(inputs, Inputs) and isinstance(pins, Pins) and isinstance(limits, Limits), "Explicit Inputs/Pins/Limits required")
    _require(all(type(v) is int and v > 0 for v in asdict(limits).values()), "Positive resource limits required")
    before, code = native._checkpoint(inputs, pins, limits), native._code()
    with tempfile.TemporaryDirectory(prefix="rag-casebook-") as temporary:
        archives, xm, gm, models, gold, runs = _load_archives(inputs, pins, Path(temporary), limits)
        queries, groups, objects, numbers, co, cq, units, raw = _align(archives, models, gold, runs, limits)
        pm = gm["upstream"][0]["completion"]
        _same([pm["unique_dataset_queries"], pm["model_query_instances"], pm["expected_inputs"]["records_per_model"]],
              [len(queries), len(objects), len(queries)], "Parent manifest cohort population")
        catalogue = candidates(queries, groups, list(numbers.values()), models)
        selected, accounting = select(catalogue, models)
        witnesses, previews, counts = _observations(archives[1], co, cq, units, selected, limits)
        cases = _enrich(selected, catalogue, queries, groups, objects, numbers, co, cq, units, raw, archives,
                        witnesses, previews, counts, limits, runs, before["inference_bundle"])
        contents = {"cases.jsonl": b"".join(_encoded(c) for c in cases), "casebook.md": render(cases)}
        _require(all(len(b) <= limits.member for b in contents.values()), "Casebook output resource limit")
        manifest = {"schema_version": VERSION, "status": "complete", "scope": "retrospective_validation_casebook",
            "selection_policy": POLICY_VERSION, "selection_seed": SEED, "slot_order": slots(models),
            "selection_key_contract": "SHA256(canonical UTF-8/LF JSON of policy_version,seed,slot_id,query_id,gold_id,model_id)",
            "model_order": models, "gold_sha256": gold, "inputs": before, "pins": asdict(pins),
            "candidate_accounting": accounting, "case_count": len(cases), "excerpt_limit": EXCERPTS,
            "cohort": {"unique_queries": len(queries), "unique_gold_groups": len(groups),
                       "model_query_instances": len(objects), "model_gold_instances": len(groups) * len(models),
                       "empty_gold_queries": sum(q["gold_cardinality"] == 0 for q in queries)},
            "upstream_manifest_fingerprints": {a["role"]: a["fingerprints"][prefix + "manifest.json"]
                for a, prefix in zip(archives, ("analysis/", "coverage/", "diagnostics/"), strict=True)},
            "analysis_code": code, "environment": {"python": platform.python_version()},
            "verification_scope": "trusted-archive-case-selection-and-presentation-reconstruction; no upstream rescoring or native replay",
            "limitations": LIMITATIONS, "outputs": {n: parent._fingerprint(b) for n, b in contents.items()}}
    _same(native._checkpoint(inputs, pins, limits), before, "Inputs changed during construction")
    _same(native._code(), code, "Source changed during construction")
    return contents, manifest


def analyze(inputs, output, *, pins=Pins(), limits=Limits()):
    return native._guard(_analyze, inputs, Path(output), pins, limits)


def _analyze(inputs, output, pins, limits):
    output = native._safe(output)
    _require(not output.exists() and output.parent.is_dir(), "Fresh output destination required; refusing overwrite")
    contents, manifest = _build(inputs, pins, limits)
    output.mkdir()
    for name, data in contents.items():
        native.corpus._publish(output / name, data)
    for name in FILES:
        _same(native._fingerprint(output / name, limits.member), manifest["outputs"][name], "Published payload changed")
    _same(native._checkpoint(inputs, pins, limits), manifest["inputs"], "Inputs changed before completion")
    _same(native._code(), manifest["analysis_code"], "Code changed before completion")
    native.corpus._publish(output / "manifest.json", _encoded(manifest))
    return manifest


def verify(inputs, output, *, pins=Pins(), limits=Limits()):
    return native._guard(_verify, inputs, Path(output), pins, limits)


def _verify(inputs, output, pins, limits):
    output = native._safe(output)
    _require(output.is_dir() and {p.name for p in output.iterdir()} == {*FILES, "manifest.json"}, "Incomplete/unexpected casebook inventory")
    contents, manifest = _build(inputs, pins, limits)
    for name, data in {**contents, "manifest.json": _encoded(manifest)}.items():
        _same(native._fingerprint(output / name, limits.member), parent._fingerprint(data), "Semantic reconstruction mismatch: " + name)
    _same(native._checkpoint(inputs, pins, limits), manifest["inputs"], "Inputs changed during verification")
    _same(native._code(), manifest["analysis_code"], "Source changed during verification")
    return {"verification": manifest["verification_scope"], "manifest": manifest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("objects", "coverage", "cross-model", "bundle"):
        parser.add_argument("--" + role, required=True, type=Path)
        parser.add_argument("--" + role + "-sha256", required=True, help="Independently trusted SHA256, not a freshly calculated trust substitute")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    inputs = Inputs(args.objects, args.coverage, args.cross_model, args.bundle)
    pins = Pins(args.objects_sha256, args.coverage_sha256, args.cross_model_sha256, args.bundle_sha256)
    try:
        (verify if args.verify else analyze)(inputs, args.output, pins=pins)
    except CasebookError as error:
        parser.error(str(error))
    print("Verified casebook" if args.verify else "Completed retrospective casebook")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
