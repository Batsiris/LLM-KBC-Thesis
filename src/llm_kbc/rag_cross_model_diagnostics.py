"""Deterministic retrospective cross-model diagnostics on a pinned RAG-06.5 archive.

Consumes recorded credit and mention observations, never predictions or evidence
text. No matching, scoring, retrieval, tokenizer or inference is executed here.
"""

import argparse
import hashlib
import itertools
import math
import platform
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from . import rag_retrieval_generation_diagnostics as upstream

VERSION = "rag-cross-model-diagnostics-v1"
ARCHIVE_SHA256 = "3d7c2ace88c36bd44f5d43da08a56d91cc5584b63ca7a1ebb3e97e5503cbb537"
FILES = ("groups.jsonl", "queries.jsonl", "summary.json")
STAGES, POLICIES = upstream.STAGES, upstream.POLICIES
Limits = upstream.Limits
DiagnosticError = upstream.DiagnosticError
_require, _same = upstream._require, upstream._same
_digest, _count = upstream._digest, upstream._count
_encoded = upstream.corpus._json_bytes
POLICY = {
    "correctness": "recorded-definite-M-unmatched-U-ambiguous-A-v1",
    "oracle": "observed-coverage-common-four-model-resolved-cohort-v1",
    "evidence": "frozen-six-policies-five-stages-shared-group-once-v1",
    "rates": "micro-and-positive-denominator-query-macro-v1",
    "ordering": "upstream-model-order,input-index,gold-group-index; subsets-by-mask",
    "verification": "pinned-archive-semantic-reconstruction-v1",
}
LIMITATIONS = [
    "Retrospective observational validation analysis, with validation-selection bias; no causal inference.",
    "Shared evidence is dependent across models, not four independent observations.",
    "Relation and high gold cardinality are confounded, particularly awardWonBy.",
    "Official numerical credit quirks are inherited; no independent factual correctness verification.",
    "Lexical/numerical mention coverage is not entailment, factual support or inferability.",
    "No false-positive candidate overlap analysis or native evidence/tokenizer/inference replay.",
    "Historical inference working_tree_dirty causes remain unresolved.",
    "Oracle is gold-aware observed coverage, not an executable ensemble, official merged recall, precision/F1, guaranteed routing gain or universal future upper bound.",
    "Ambiguity bounds need not be jointly attainable across groups or models.",
    "Immutable inputs required; checkpoints do not eliminate filesystem races or change-and-restore attacks.",
    "Executed raw source-byte hashes are distinct from Git blob hashes; no line-ending normalization is performed.",
    "Disk fingerprints do not attest already-loaded Python code; immutable execution-source copies and separate fresh generation, verification and replay processes are required.",
]


def _fingerprint(value):
    _require(isinstance(value, dict) and set(value) == {"sha256", "bytes"}
             and upstream.parent._hash(value["sha256"]), "Invalid fingerprint")
    _count(value["bytes"])


def _manifest(archive, limits):
    """Dedicated RAG-06.5 schema validator, including embedded parent bindings.

    The other three archives are NOT opened. Their recorded manifests and
    payload inventories are bound by the independently trusted outer archive.
    This is archive-level validation, not a second native upstream replay.
    """
    path = archive["files"]["diagnostics/manifest.json"]
    _require(path.stat().st_size <= limits.metadata, "Oversized manifest")
    m = upstream._json(path.read_bytes())
    fields = {"schema_version", "status", "scope", "policy", "limits", "trusted_archive_sha256", "inputs",
              "upstream", "analysis_code", "environment", "verification_scope", "native_evidence_reconstructed",
              "native_tokenizers_replayed", "outputs", "limitations"}
    # The supported v1 producer has no optional root or environment fields.
    _require(isinstance(m, dict) and set(m) == fields, "Upstream manifest field inventory")
    _require(all(isinstance(m[k], dict) for k in ("policy", "limits", "trusted_archive_sha256", "inputs",
                 "analysis_code", "environment", "outputs")), "Upstream manifest object types")
    _require(all(type(m[k]) is bool for k in ("native_evidence_reconstructed", "native_tokenizers_replayed")),
             "Upstream replay boolean types")
    _require(isinstance(m["limitations"], list) and m["limitations"]
             and all(isinstance(v, str) and v.strip() for v in m["limitations"]), "Upstream limitations")
    _same([m["schema_version"], m["status"], m["scope"]],
          [upstream.VERSION, "complete", "retrospective_validation_only"], "Upstream completion/schema")
    _same(m["policy"], upstream.POLICY, "Upstream policy")
    _same(m["verification_scope"], upstream.POLICY["verification"], "Upstream verification scope")
    _same([m["native_evidence_reconstructed"], m["native_tokenizers_replayed"]], [False, False], "Replay scope")
    _same(m["outputs"], {n: archive["fingerprints"]["diagnostics/" + n] for n in upstream.FILES}, "Output fingerprints")
    for fp in (*m["outputs"].values(), *m["inputs"].values()):
        _fingerprint(fp)
    code = m["analysis_code"]
    _require(isinstance(code, dict) and code and all(isinstance(k, str) and upstream.parent._hash(v)
             for k, v in code.items()), "Invalid upstream executed-source fingerprints")
    source = "src/llm_kbc/rag_retrieval_generation_diagnostics.py"
    _same(archive["fingerprints"][source]["sha256"], code[Path(source).name], "Archived source binding")
    _require(set(m["environment"]) == {"python"} and isinstance(m["environment"]["python"], str)
             and m["environment"]["python"].strip(), "Upstream environment")
    _require(isinstance(m["limits"], dict) and set(m["limits"]) == set(asdict(Limits()))
             and all(type(v) is int and v > 0 for v in m["limits"].values()), "Upstream limits")
    entries = m["upstream"]
    _require(isinstance(entries, list) and len(entries) == 3, "Three recorded upstream bindings required")
    stubs, completions = [], []
    specs = ((upstream.parent.VERSION, "analysis/", upstream.parent.OUTPUTS),
             (upstream.attribution.VERSION, "analysis/", upstream.attribution.FILES),
             (upstream.coverage.VERSION, "coverage/", upstream.coverage.FILES))
    for entry, (version, prefix, files) in zip(entries, specs, strict=True):
        _same(set(entry), {"archive", "payloads", "completion"}, "Upstream binding fields")
        _fingerprint(entry["archive"])
        _require(isinstance(entry["payloads"], dict) and entry["payloads"], "Upstream inventory")
        for name, fp in entry["payloads"].items():
            upstream._name(name)
            _fingerprint(fp)
        completion = entry["completion"]
        # All three upstream writers use this exact canonical UTF-8/LF encoding.
        # Bind both bytes and SHA256, independently of the parent's output map.
        encoded = _encoded(completion)
        _same(entry["payloads"][prefix + "manifest.json"],
              {"sha256": hashlib.sha256(encoded).hexdigest(), "bytes": len(encoded)}, "Parent completion fingerprint")
        _same([completion["schema_version"], completion["status"]], [version, "complete"], "Recorded parent completion")
        _same(completion["outputs"], {n: entry["payloads"][prefix + n] for n in files}, "Recorded parent outputs")
        _same(completion["analysis_code"]["files_sha256"] != {}, True, "Parent source inventory")
        _require(all(upstream.parent._hash(v) for v in completion["analysis_code"]["files_sha256"].values())
                 and re.fullmatch(r"[0-9a-f]{40}", completion["analysis_code"]["git_head"]), "Parent source provenance")
        stubs.append({"archive": entry["archive"], "fingerprints": entry["payloads"]})
        completions.append(completion)
    _same(m["inputs"], dict(zip(("prediction_archive", "object_archive", "coverage_archive"),
                                (s["archive"] for s in stubs), strict=True)), "Recorded input binding")
    _same(m["trusted_archive_sha256"], dict(zip(("prediction", "objects", "coverage"),
                (s["archive"]["sha256"] for s in stubs), strict=True)), "Recorded trusted pins")
    models, gold_sha = upstream._bindings(*stubs, *completions)
    _require(len(models) == 4, "Exactly four ordered models required")
    return m, models, gold_sha


def _availability(value):
    _require(isinstance(value, dict) and set(value) == set(STAGES), "Availability inventory")
    _require(all(v in ("verified_empty", "verified_nonempty") for v in value.values()),
             "Unverifiable required evidence")
    _require(not (value[STAGES[3]] == "verified_empty" and value[STAGES[4]] == "verified_nonempty")
             and not (value[STAGES[2]] == "verified_empty" and value[STAGES[3]] == "verified_nonempty"),
             "Availability subset contradiction")


def _policies(record, relation, availability, aliases):
    _same(set(record), set(POLICIES), "Coverage policy inventory")
    numeric = relation in upstream.coverage.lexical.NUMERIC_RELATIONS
    inventory = upstream.coverage._alias_inventory([aliases], numeric)[0]
    result = {}
    for name in POLICIES:
        p = record[name]
        _same(set(p), {"applicable", "eligible", "pattern", "stages", "flags"}, "Policy fields")
        _require(type(p["applicable"]) is bool and type(p["eligible"]) is bool, "Policy boolean type")
        applicable = name.startswith("numeric") == numeric
        _same(p["applicable"], applicable, "Relation/policy applicability")
        selected = inventory[:1] if name.endswith("primary") else inventory
        _same(p["eligible"], applicable and any(a["eligible"] for a in selected), "Policy/alias eligibility contradiction")
        _same(set(p["stages"]), {*STAGES, "heading_title_observations"}, "Policy stage inventory")
        pattern = ""
        for stage, observation in p["stages"].items():
            _same(set(observation), {"covered", "eligible", "excluded_observation", "status"}, "Observation fields")
            _require(all(type(observation[k]) is bool for k in ("covered", "eligible", "excluded_observation")),
                     "Observation boolean type")
            _same(observation["eligible"], p["eligible"], "Stage eligibility")
            allowed = ("covered", "ambiguous_only", "absent") if p["eligible"] else (
                "unsupported",) if applicable else ("not_applicable",)
            _require(observation["status"] in allowed, "Observation status")
            _same(observation["covered"], observation["status"] == "covered", "Coverage/status contradiction")
            _require(p["eligible"] or not observation["excluded_observation"], "Ineligible policy has observations")
            if stage in STAGES:
                _require(availability[stage] != "verified_empty" or (observation["status"] not in ("covered", "ambiguous_only")
                         and not observation["excluded_observation"]),
                         "Mention in verified-empty evidence")
        for stage in STAGES:
            pattern += str(int(p["stages"][stage]["covered"]))
        _same(p["pattern"], pattern if p["eligible"] else None, "Coverage pattern")
        for a, b in zip(STAGES[2:], STAGES[3:]):
            _require(not p["stages"][b]["covered"] or p["stages"][a]["covered"], "Coverage subset gain")
            observed = ("covered", "ambiguous_only")
            _require(p["stages"][b]["status"] not in observed or p["stages"][a]["status"] in observed,
                     "Observation subset gain")
            _require(not p["stages"][b]["excluded_observation"] or p["stages"][a]["excluded_observation"],
                     "Excluded observation subset gain")
        result[name] = {k: v for k, v in p.items() if k != "flags"}
    primary_pairs = (("string_primary", "string_aliases"),
                     ("numeric_exact_primary", "numeric_exact_aliases"),
                     ("numeric_tolerance_primary", "numeric_tolerance_aliases"))
    # Upstream filters eligible aliases, matches by normalized string/Decimal
    # key, and unions ambiguity reasons for equal keys. Alias indices or policy
    # identifiers can differ without changing these analytical observations.
    def keys(items):
        return {upstream.coverage._numeric(a["alias"]) if numeric else a["normalized_alias"] for a in items if a["eligible"]}
    primary_keys, all_keys = keys(inventory[:1]), keys(inventory)
    equivalent = primary_keys == all_keys
    for primary, any_alias in primary_pairs:
        if equivalent:
            _same(result[primary], result[any_alias], "Equivalent alias selection contradiction")
    numeric_pairs = (("numeric_exact_primary", "numeric_tolerance_primary"),
                     ("numeric_exact_aliases", "numeric_tolerance_aliases"))
    for exact, tolerance in numeric_pairs:
        _same([result[exact][k] for k in ("applicable", "eligible")],
              [result[tolerance][k] for k in ("applicable", "eligible")], "Numerical policy eligibility contradiction")
        selected_keys = primary_keys if exact.endswith("primary") else all_keys
        if numeric and selected_keys <= {0}:
            _same(result[exact], result[tolerance], "Zero-target exact/tolerance contradiction")
    for narrow, broad in (*primary_pairs, *numeric_pairs):
        for stage in (*STAGES, "heading_title_observations"):
            a, b = result[narrow]["stages"][stage], result[broad]["stages"][stage]
            _require(not a["covered"] or b["covered"], "Cross-policy coverage contradiction")
            _require(a["status"] not in ("covered", "ambiguous_only") or b["status"] in ("covered", "ambiguous_only"),
                     "Cross-policy observation contradiction")
            _require(not a["excluded_observation"] or b["excluded_observation"], "Cross-policy exclusion contradiction")
    return result


def align(queries, objects, models, gold_sha):
    """Validate complete model-major records, then project shared groups once.

    No first-model record is trusted without validating it and comparing every
    other model. Outcome-dependent flags are checked but excluded from shared
    evidence equality. Counts are consumed, not rescored.
    """
    _require(isinstance(models, list) and len(models) == len(set(models)) == 4
             and all(isinstance(m, str) and m for m in models), "Four unique ordered models required")
    _require(upstream.parent._hash(gold_sha), "Gold fingerprint")
    qi, oi, shared, group_shared = {}, {}, {}, {}
    order, object_order = [], []
    for q in queries:
        _same(set(q), {"schema_version", "model_id", "input_index", "query_id", "SubjectEntity", "Relation", "gold_cardinality",
            "gold_ids", "source_availability", "availability", "coverage_query_sha256", "parent_record_sha256", "object_record_sha256",
            "parsing_status", "parse_error", "raw_response_sha256", "score", "false_positives", "false_negatives",
            "prediction_attribution_references", "attribution_counts", "diagnostic_counts"}, "Query field inventory")
        _same(q["schema_version"], upstream.VERSION, "Query schema")
        model, qid = q["model_id"], q["query_id"]
        _require(model in models and (model, qid) not in qi, "Unexpected/duplicate model-query")
        _count(q["input_index"])
        _require(q["input_index"] > 0, "One-based input index")
        upstream.coverage._validate_record({"SubjectEntity": q["SubjectEntity"], "Relation": q["Relation"], "ObjectEntities": []}, "Query identity")
        _same(qid, upstream._query_id(gold_sha, q), "Query identity fingerprint")
        n = _count(q["gold_cardinality"])
        _require(isinstance(q["gold_ids"], list), "Gold identity list")
        _same(len(q["gold_ids"]), n, "Gold identity cardinality")
        _same(q["gold_ids"], [upstream.attribution.gold_identity(gold_sha, q["SubjectEntity"], q["Relation"], i)
                             for i in range(n)], "Gold identity order")
        _availability(q["availability"])
        _require(isinstance(q["source_availability"], dict) and isinstance(q["source_availability"]["status"], str)
                 and q["source_availability"]["status"], "Source availability")
        for field in ("coverage_query_sha256", "parent_record_sha256", "object_record_sha256", "raw_response_sha256"):
            _require(upstream.parent._hash(q[field]), "Query provenance hash")
        score = q["score"]
        _same(set(score), {"SubjectEntity", "Relation", "p", "r", "f1", "tp", "total_gt", "total_pred"}, "Score field inventory")
        _same([score["SubjectEntity"], score["Relation"]], [q["SubjectEntity"], q["Relation"]], "Score identity")
        tp, p = _count(score["tp"]), _count(score["total_pred"])
        _count(score["total_gt"])
        _require(score["total_gt"] == n and tp <= min(n, p), "Official count reconciliation")
        for metric in ("p", "r", "f1"):
            _require(type(score[metric]) in (int, float) and math.isfinite(score[metric]) and 0 <= score[metric] <= 1,
                     "Official metric type/range")
        _count(q["false_positives"])
        _count(q["false_negatives"])
        _same([q["false_positives"], q["false_negatives"]], [p - tp, n - tp], "Official FP/FN")
        status = q["parsing_status"]
        _require(status in upstream.parent.PARSING, "Parsing status")
        _same(status == "parsed_nonempty", p > 0, "Parsing/prediction contradiction")
        _require(isinstance(q["parse_error"], str) and bool(q["parse_error"]) if status == "parse_failure_abstention"
                 else q["parse_error"] is None, "Parsing error contract")
        refs = q["prediction_attribution_references"]
        _require(isinstance(refs, list) and len(refs) == p, "Prediction reference count")
        numeric = q["Relation"] in upstream.coverage.lexical.NUMERIC_RELATIONS
        allowed = ("official_greedy_matched", "official_greedy_unmatched") if numeric else upstream.attribution.STATUSES
        for i, ref in enumerate(refs):
            _same(set(ref), {"prediction_index", "prediction_id", "status"}, "Prediction reference fields")
            _count(ref["prediction_index"])
            _require(ref["prediction_index"] == i and upstream.parent._hash(ref["prediction_id"])
                     and ref["status"] in allowed, "Prediction reference contract")
        _require(len({r["prediction_id"] for r in refs}) == p, "Duplicate prediction references")
        credited = Counter(upstream._outcome(r["status"]) for r in refs)
        _require(credited["matched"] <= tp <= credited["matched"] + credited["ambiguous"], "Prediction attribution/TP reconciliation")
        counts = q["attribution_counts"]
        _require(set(counts) <= {"matched", "unmatched", "ambiguous"}, "Attribution count keys")
        for value in counts.values():
            _count(value)
        _require(sum(counts.values()) == n and counts.get("matched", 0) <= tp <= counts.get("matched", 0) + counts.get("ambiguous", 0),
                 "Query attribution/TP reconciliation")
        base = {k: q[k] for k in ("input_index", "query_id", "SubjectEntity", "Relation", "gold_cardinality", "gold_ids",
                                  "availability", "source_availability", "coverage_query_sha256")}
        if qid in shared:
            _same(base, shared[qid], "Conflicting shared query evidence")
        else:
            shared[qid] = base
        qi[model, qid] = q
        order.append((model, qid))
    unique = sorted(shared.values(), key=lambda q: q["input_index"])
    _require(unique, "Empty query population")
    _same([q["input_index"] for q in unique], list(range(1, len(unique) + 1)), "Ordered query coverage")
    expected = [(m, q["query_id"]) for m in models for q in unique]
    _same(order, expected, "Model-major complete ordered query population")
    for o in objects:
        _same(set(o), {"schema_version", "model_id", "input_index", "SubjectEntity", "Relation", "query_id", "gold_id",
            "gold_group_index", "evidence_object_index", "aliases", "aliases_sha256", "attribution_status", "outcome", "parsing_status",
            "availability", "source_availability", "object_record_sha256", "coverage_record_sha256", "policies"}, "Object field inventory")
        _same(o["schema_version"], upstream.VERSION, "Object schema")
        model, qid, gid = o["model_id"], o["query_id"], o["gold_id"]
        _require((model, qid) in qi and (model, qid, gid) not in oi, "Unexpected/duplicate model-gold row")
        q = qi[model, qid]
        index = _count(o["gold_group_index"])
        _count(o["evidence_object_index"])
        _require(index < q["gold_cardinality"] and q["gold_ids"][index] == gid
                 and o["evidence_object_index"] == index + 1, "Gold index/identity")
        for field in ("input_index", "SubjectEntity", "Relation", "parsing_status", "availability", "object_record_sha256"):
            _same(o[field], q[field], "Object/query binding: " + field)
        _same(o["source_availability"], q["source_availability"]["status"], "Object availability binding")
        _require(upstream.parent._hash(o["coverage_record_sha256"]), "Coverage object provenance")
        aliases = o["aliases"]
        _require(isinstance(aliases, list) and aliases and all(isinstance(a, str) and a.strip() for a in aliases), "Invalid aliases")
        _same(o["aliases_sha256"], _digest(aliases), "Ordered alias hash")
        numeric = o["Relation"] in upstream.coverage.lexical.NUMERIC_RELATIONS
        allowed = ("official_greedy_matched", "official_greedy_unmatched") if numeric else upstream.attribution.STATUSES
        _require(o["attribution_status"] in allowed, "Attribution status/type")
        _same(o["outcome"], upstream._outcome(o["attribution_status"]), "Outcome/status contradiction")
        policies = _policies(o["policies"], o["Relation"], o["availability"], aliases)
        for name in POLICIES:
            _same(o["policies"][name]["flags"], upstream.diagnostic_flags(o["outcome"], o["policies"][name]), "Outcome-dependent flags")
        base = {**{k: o[k] for k in ("input_index", "SubjectEntity", "Relation", "query_id", "gold_id", "gold_group_index",
                "evidence_object_index", "aliases", "aliases_sha256", "availability", "source_availability", "coverage_record_sha256")},
                "policies": policies}
        if (qid, gid) in group_shared:
            _same(base, group_shared[qid, gid], "Conflicting shared gold evidence")
        else:
            group_shared[qid, gid] = base
        oi[model, qid, gid] = o
        object_order.append((model, qid, gid))
    _same(object_order, [(m, q["query_id"], g) for m in models for q in unique for g in q["gold_ids"]],
          "Complete model-gold population/order")
    groups, output_queries = [], []
    for q in unique:
        qid, local = q["query_id"], []
        model_records = []
        for m in models:
            record = qi[m, qid]
            rows = [oi[m, qid, gid] for gid in q["gold_ids"]]
            _same(dict(Counter(o["outcome"] for o in rows)), {k: v for k, v in record["attribution_counts"].items() if v}, "Object attribution accounting")
            counts = {name: {f: sum(o["policies"][name]["flags"][f] is True for o in rows) for f in upstream.FLAGS} for name in POLICIES}
            _same(record["diagnostic_counts"], counts, "Diagnostic count reconciliation")
            model_records.append({"model_id": m, **{k: record[k] for k in ("score", "false_positives", "false_negatives", "parsing_status", "parse_error",
                "raw_response_sha256", "parent_record_sha256", "object_record_sha256", "prediction_attribution_references", "attribution_counts")},
                "primary_category": upstream.parent.classify(q["gold_cardinality"], record["score"]["total_pred"], record["score"]["tp"])})
        for gid in q["gold_ids"]:
            vector = [dict(matched="M", unmatched="U", ambiguous="A")[oi[m, qid, gid]["outcome"]] for m in models]
            resolved = "A" not in vector
            mcount, acount = vector.count("M"), vector.count("A")
            g = {"schema_version": VERSION, **group_shared[qid, gid], "model_outcomes": vector,
                "correctness_pattern": "".join(vector), "definite_matched_models": mcount,
                "possible_matched_models": [mcount, mcount + acount], "fully_resolved": resolved,
                "shared_success": mcount == 4 if resolved else None, "shared_failure": mcount == 0 if resolved else None,
                "exclusive_success": models[vector.index("M")] if resolved and mcount == 1 else None,
                "exclusive_failure": models[vector.index("U")] if resolved and mcount == 3 else None}
            groups.append(g)
            local.append(g)
        categories = [r["primary_category"] for r in model_records]
        parsing = [r["parsing_status"] for r in model_records]
        complete = [q["gold_cardinality"] > 0 and r["score"]["tp"] == q["gold_cardinality"] == r["score"]["total_pred"] for r in model_records]
        # A known M/U disagreement is definite; A otherwise prevents agreement.
        disagreement = any("M" in g["model_outcomes"] and "U" in g["model_outcomes"] for g in local)
        agreement = None if not local else False if disagreement else None if any(not g["fully_resolved"] for g in local) else True
        output_queries.append({"schema_version": VERSION, **q, "gold_cardinality_bin": upstream.parent.cardinality_bin(q["gold_cardinality"]),
            "models": model_records, "parsing_profile": parsing, "category_profile": categories,
            "category_agreement": len(set(categories)) == 1, "parsing_agreement": len(set(parsing)) == 1,
            "gold_outcome_agreement": agreement, "complete_answer_success": complete,
            "shared_complete_nonempty": all(complete),
            "shared_incorrect_abstention": q["gold_cardinality"] > 0 and all(r["score"]["total_pred"] == 0 for r in model_records),
            "parse_failure_models": [m for m, status in zip(models, parsing, strict=True) if status == "parse_failure_abstention"],
            "empty_gold_scoring_abstentions": [m for m, r in zip(models, model_records, strict=True) if q["gold_cardinality"] == 0 and r["score"]["total_pred"] == 0],
            "group_pattern_counts": dict(sorted(Counter(g["correctness_pattern"] for g in local).items()))})
    return groups, output_queries


def rate(rows, numerator, denominator=lambda r: True):
    """Object rates; query-macro is a mean of within-query eligible fractions."""
    counts = defaultdict(lambda: [0, 0])
    n = d = 0
    for r in rows:
        if denominator(r):
            hit = int(bool(numerator(r)))
            n += hit
            d += 1
            counts[r["query_id"]][0] += hit
            counts[r["query_id"]][1] += 1
    return {"numerator": n, "denominator": d, "micro": n / d if d else None,
            "query_macro": float(sum((Fraction(a, b) for a, b in counts.values()), Fraction()) / len(counts)) if counts else None,
            "contributing_queries": len(counts)}


def _pairs(groups, models):
    result = []
    for i, j in itertools.combinations(range(4), 2):
        cohorts = {}
        for label, rows in (("pair_resolved", [g for g in groups if "A" not in (g["model_outcomes"][i], g["model_outcomes"][j])]),
                            ("common_resolved", [g for g in groups if g["fully_resolved"]])):
            counts = Counter(g["model_outcomes"][i] + g["model_outcomes"][j] for g in rows)
            union = counts["UU"] + counts["MU"] + counts["UM"]
            cohorts[label] = {"counts": {p: counts[p] for p in ("MM", "MU", "UM", "UU")},
                "denominator": len(rows), "excluded_groups": len(groups) - len(rows),
                "excluded_ambiguous": sum("A" in (g["model_outcomes"][i], g["model_outcomes"][j]) for g in groups),
                "left_only_success": rate(rows, lambda g: g["model_outcomes"][i] + g["model_outcomes"][j] == "MU"),
                "right_only_success": rate(rows, lambda g: g["model_outcomes"][i] + g["model_outcomes"][j] == "UM"),
                "failure_intersection": counts["UU"], "failure_union": union,
                "failure_jaccard": {**rate(rows, lambda g: g["model_outcomes"][i] + g["model_outcomes"][j] == "UU",
                    lambda g: g["model_outcomes"][i] + g["model_outcomes"][j] != "MM"),
                    "value": counts["UU"] / union if union else None}}
        result.append({"models": [models[i], models[j]], **cohorts})
    return result


def _oracles(groups, models):
    resolved = [g for g in groups if g["fully_resolved"]]
    indices = {mask: [i for i in range(4) if mask & (1 << i)] for mask in range(1, 16)}
    def covered(g, mask, possible=False):
        return any(g["model_outcomes"][i] in (("M", "A") if possible else ("M",)) for i in indices[mask])
    rates = {mask: rate(resolved, lambda g: covered(g, mask)) for mask in indices}
    def difference(a, b):
        _same(a["denominator"], b["denominator"], "Oracle denominator")
        return {"count": a["numerator"] - b["numerator"], "micro": a["micro"] - b["micro"] if a["micro"] is not None else None,
                "query_macro": a["query_macro"] - b["query_macro"] if a["query_macro"] is not None else None}
    subsets = []
    for mask, selected in indices.items():
        best = max(selected, key=lambda i: (rates[1 << i]["numerator"], -i))
        marginal = []
        for i in range(4):
            if i not in selected:
                _require(rates[mask | (1 << i)]["numerator"] >= rates[mask]["numerator"], "Oracle subset monotonicity")
                marginal.append({"added_model": models[i], **difference(rates[mask | (1 << i)], rates[mask])})
        best_macro = max((rates[1 << i]["query_macro"] for i in selected), default=None) if resolved else None
        subsets.append({"mask": mask, "models": [models[i] for i in selected], "common_resolved": rates[mask],
            "gain_over_individuals": {models[i]: difference(rates[mask], rates[1 << i]) for i in range(4)},
            "best_individual_within_subset": models[best], "gain_over_best_individual": difference(rates[mask], rates[1 << best]),
            "query_macro_gain_over_best_query_macro": rates[mask]["query_macro"] - best_macro if best_macro is not None else None,
            "ambiguity_bounds_full_cohort": {"lower": rate(groups, lambda g: covered(g, mask)),
                                              "upper": rate(groups, lambda g: covered(g, mask, True))},
            "marginal_additions": marginal})
    best = max(range(4), key=lambda i: (rates[1 << i]["numerator"], -i))
    return {"subsets": subsets, "fully_resolved_groups": len(resolved), "excluded_ambiguous_groups": len(groups) - len(resolved),
            "all_model_gain_over_best_individual": {"best_model": models[best], **difference(rates[15], rates[1 << best])},
            "exclusive_contributions": {models[i]: difference(rates[15], rates[15 ^ (1 << i)]) for i in range(4)},
            "marginal_from_empty": {models[i]: rates[1 << i] for i in range(4)}}


def _evidence(groups, models):
    result = {}
    for policy in POLICIES:
        output = {"stages": {}}
        for stage in STAGES:
            def observed(g):
                return g["policies"][policy]["stages"][stage]
            slices = {}
            for label, rows in (("cohort", groups), ("evidence_available", [g for g in groups if g["availability"][stage] == "verified_nonempty"])):
                eligible = [g for g in rows if g["policies"][policy]["eligible"]]
                resolved = [g for g in eligible if g["fully_resolved"]]
                # All 16 zero-filled correctness bins live at cohort level.
                # Conditional tables need only patterns present in this cohort;
                # repeating inapplicable zero cells greatly inflates artifacts.
                patterns = sorted({g["correctness_pattern"] for g in eligible})
                statuses = ("covered", "ambiguous_only", "absent", "unsupported", "not_applicable")
                by_status = {s: [g for g in rows if observed(g)["status"] == s] for s in statuses}
                conditioning = {}
                for s in ("covered", "ambiguous_only", "absent", "no_unambiguous"):
                    selected = [g for g in resolved if observed(g)["status"] in (("ambiguous_only", "absent") if s == "no_unambiguous" else (s,))]
                    conditioning[s] = {"shared_failure": rate(selected, lambda g: g["shared_failure"]),
                        "shared_success": rate(selected, lambda g: g["shared_success"]),
                        "exclusive_success": {m: rate(selected, lambda g, m=m: g["exclusive_success"] == m) for m in models},
                        "excluded_ambiguous_attribution": sum(not g["fully_resolved"] for g in eligible if observed(g)["status"] in
                            (("ambiguous_only", "absent") if s == "no_unambiguous" else (s,)))}
                slices[label] = {"accounting": {s: len(by_status[s]) for s in statuses},
                    "coverage": rate(eligible, lambda g: observed(g)["covered"]),
                    "coverage_given_pattern": {p: rate(eligible, lambda g: observed(g)["covered"], lambda g, p=p: g["correctness_pattern"] == p) for p in patterns},
                    "pattern_given_status": {s: {p: rate(by_status[s], lambda g, p=p: g["correctness_pattern"] == p)
                        for p in sorted({g["correctness_pattern"] for g in by_status[s]})} for s in statuses},
                    "coverage_given_matched_model_count": {str(k): rate(resolved, lambda g: observed(g)["covered"], lambda g, k=k: g["definite_matched_models"] == k) for k in range(5)},
                    "outcomes_given_coverage": conditioning}
            output["stages"][stage] = slices
        failures = [g for g in groups if g["shared_failure"] is True and g["policies"][policy]["eligible"]]
        output["shared_failure_coverage_patterns"] = {p: rate(failures, lambda g, p=p: g["policies"][policy]["pattern"] == p)
            for p in sorted({g["policies"][policy]["pattern"] for g in failures})}
        result[policy] = output
    return result


def _cohort(groups, queries, models, *, evidence=True):
    resolved = [g for g in groups if g["fully_resolved"]]
    patterns = ["".join(p) for p in itertools.product("MU", repeat=4)]
    qsummary = {
        "queries": len(queries), "empty_gold_queries": sum(q["gold_cardinality"] == 0 for q in queries),
        "shared_complete_nonempty": rate(queries, lambda q: q["shared_complete_nonempty"], lambda q: q["gold_cardinality"] > 0),
        "shared_incorrect_abstention": rate(queries, lambda q: q["shared_incorrect_abstention"], lambda q: q["gold_cardinality"] > 0),
        "category_agreement": rate(queries, lambda q: q["category_agreement"]),
        "category_disagreement": rate(queries, lambda q: not q["category_agreement"]),
        "parsing_agreement": rate(queries, lambda q: q["parsing_agreement"]),
        "parsing_disagreement": rate(queries, lambda q: not q["parsing_agreement"]),
        "gold_outcome_agreement": rate(queries, lambda q: q["gold_outcome_agreement"], lambda q: q["gold_outcome_agreement"] is not None),
        "gold_outcome_disagreement": rate(queries, lambda q: q["gold_outcome_agreement"] is False, lambda q: q["gold_outcome_agreement"] is not None),
        "gold_outcome_unresolved_queries": sum(q["gold_cardinality"] > 0 and q["gold_outcome_agreement"] is None for q in queries),
        "parsing_failure_overlap": {str(k): sum(len(q["parse_failure_models"]) == k for q in queries) for k in range(5)},
        "models": {m: {"complete_nonempty": rate(queries, lambda q: q["complete_answer_success"][i], lambda q: q["gold_cardinality"] > 0),
            "empty_gold_scoring_abstention": rate(queries, lambda q: m in q["empty_gold_scoring_abstentions"], lambda q: q["gold_cardinality"] == 0),
            "categories": {c: sum(q["category_profile"][i] == c for q in queries) for c in upstream.parent.CATEGORIES},
            "parsing": {s: sum(q["parsing_profile"][i] == s for q in queries) for s in upstream.parent.PARSING},
            "official_counts": {key: sum(q["models"][i]["score"][key] for q in queries) for key in ("tp", "total_gt", "total_pred")},
            "false_positives": sum(q["models"][i]["false_positives"] for q in queries),
            "false_negatives": sum(q["models"][i]["false_negatives"] for q in queries)} for i, m in enumerate(models)},
    }
    result = {"unique_gold_groups": len(groups), "fully_resolved_groups": len(resolved), "unresolved_groups": len(groups) - len(resolved),
        "binary_patterns": {p: rate(resolved, lambda g, p=p: g["correctness_pattern"] == p) for p in patterns},
        "unresolved_ternary_patterns": dict(sorted(Counter(g["correctness_pattern"] for g in groups if not g["fully_resolved"]).items())),
        "matched_model_counts": {str(k): rate(resolved, lambda g, k=k: g["definite_matched_models"] == k) for k in range(5)},
        "shared_success": rate(resolved, lambda g: g["shared_success"]), "shared_failure": rate(resolved, lambda g: g["shared_failure"]),
        "exclusive_success": {m: rate(resolved, lambda g, m=m: g["exclusive_success"] == m) for m in models},
        "exclusive_failure": {m: rate(resolved, lambda g, m=m: g["exclusive_failure"] == m) for m in models},
        "pairwise": _pairs(groups, models), "oracle": _oracles(groups, models), "query_level": qsummary}
    if evidence:
        result["evidence"] = _evidence(groups, models)
    return result


def summarize(groups, queries, models):
    """Shared object accounting plus descriptive strata; no significance tests."""
    def strata(key):
        labels = sorted({key(q) for q in queries})
        return {label: _cohort([g for g in groups if g["query_id"] in ids], [q for q in queries if q["query_id"] in ids], models)
                for label in labels for ids in [{q["query_id"] for q in queries if key(q) == label}]}
    result = {"schema_version": VERSION, "model_order": models, "unique_queries": len(queries), "unique_gold_groups": len(groups),
        "model_query_instances": len(queries) * 4, "model_gold_instances": len(groups) * 4,
        "overall": _cohort(groups, queries, models),
        "strata": {"relation": strata(lambda q: q["Relation"]),
            "cardinality": strata(lambda q: q["gold_cardinality_bin"]),
            "relation_cardinality": strata(lambda q: _encoded([q["Relation"], q["gold_cardinality_bin"]]).decode().strip()),
            "source_availability": strata(lambda q: q["source_availability"]["status"]),
            "evidence_availability_profile": strata(lambda q: _encoded([q["availability"][s] for s in STAGES]).decode().strip()),
            "parsing_profile": strata(lambda q: _encoded(q["parsing_profile"]).decode().strip())}}
    # This supplement is deliberately group-based: exclude numeric and awards.
    string_groups = [g for g in groups if g["Relation"] not in {*upstream.coverage.lexical.NUMERIC_RELATIONS, "awardWonBy"}]
    ids = {g["query_id"] for g in string_groups}
    result["supplementary_string_excluding_awardWonBy"] = _cohort(string_groups,
        [q for q in queries if q["query_id"] in ids or q["gold_cardinality"] == 0 and q["Relation"] not in
         {*upstream.coverage.lexical.NUMERIC_RELATIONS, "awardWonBy"}], models)
    return result


def _checkpoint(archive, expected, limits):
    _require(upstream.parent._hash(expected), "Malformed expected SHA256")
    result = upstream._fingerprint(archive, limits.compressed)
    _same(result["sha256"], expected, "Trusted archive fingerprint mismatch")
    return result


def _build(archive, expected, limits):
    _require(isinstance(limits, Limits) and all(type(v) is int and v > 0 for v in asdict(limits).values()), "Resource limits")
    snapshot, code = _checkpoint(archive, expected, limits), upstream._code()
    with tempfile.TemporaryDirectory(prefix="rag-cross-model-") as temporary:
        wanted = {"diagnostics/" + n for n in (*upstream.FILES, "manifest.json")}
        source = "src/llm_kbc/rag_retrieval_generation_diagnostics.py"
        a = upstream._unpack(archive, expected, Path(temporary), wanted, limits)
        _require(source in a["fingerprints"], "Missing source snapshot")
        manifest, models, gold_sha = _manifest(a, limits)
        queries = list(upstream._rows(a["files"]["diagnostics/queries.jsonl"], limits))
        objects = list(upstream._rows(a["files"]["diagnostics/objects.jsonl"], limits))
        groups, aligned = align(queries, objects, models, gold_sha)
        # Reconstruct the frozen aggregate from the already validated records.
        # This pure helper does not score predictions or reconstruct evidence.
        path = a["files"]["diagnostics/summary.json"]
        _require(path.stat().st_size <= limits.metadata, "Oversized upstream summary")
        _same(upstream._json(path.read_bytes()), upstream.summarize(queries, objects, models), "Upstream summary reconciliation")
        pm, om, cm = [entry["completion"] for entry in manifest["upstream"]]
        _same([pm["unique_dataset_queries"], pm["model_query_instances"], om["record_counts"]["objects"],
               cm["object_binding"]["verified_model_query_instances"]], [len(aligned), len(queries), len(queries), len(queries)], "Manifest population reconciliation")
        for completion in (pm, om):
            _count(completion["expected_inputs"]["records_per_model"])
            _same(completion["expected_inputs"]["records_per_model"], len(aligned), "Expected per-model population")
        _same(cm["selected_query_ids"], [q["query_id"] for q in aligned], "Coverage ordered identity binding")
        contents = {"groups.jsonl": b"".join(_encoded(g) for g in groups),
                    "queries.jsonl": b"".join(_encoded(q) for q in aligned),
                    "summary.json": _encoded(summarize(groups, aligned, models))}
        _require(all(len(b) <= limits.member for b in contents.values()), "Output resource limit")
        result = {"schema_version": VERSION, "status": "complete", "scope": "retrospective_validation_only", "policy": POLICY,
            "model_order": models, "gold_sha256": gold_sha, "input_archive": snapshot, "expected_sha256": expected,
            "upstream_completion": manifest, "upstream_payloads": a["fingerprints"], "limits": asdict(limits),
            "analysis_code": code, "source_hash_semantics": "raw-executed-file-bytes-not-Git-blobs; no newline normalization",
            "environment": {"python": platform.python_version()}, "verification_scope": POLICY["verification"],
            "native_evidence_reconstructed": False, "native_tokenizers_replayed": False,
            "outputs": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)} for name, data in contents.items()},
            "limitations": LIMITATIONS}
    _same(_checkpoint(archive, expected, limits), snapshot, "Archive changed during analysis")
    _same(upstream._code(), code, "Executed code changed during analysis")
    return contents, result


def analyze(archive, output, *, expected_sha256=ARCHIVE_SHA256, limits=Limits()):
    """Validate before exclusively reserving output; completion manifest last."""
    return upstream._guard(_analyze, Path(archive), Path(output), expected_sha256, limits)


def _analyze(archive, output, expected, limits):
    output = upstream._safe(output)
    _require(not output.exists() and output.parent.is_dir(), "Output must be fresh; refusing overwrite")
    contents, manifest = _build(archive, expected, limits)
    _same(_checkpoint(archive, expected, limits), manifest["input_archive"], "Archive changed before publication")
    output.mkdir()
    for name, data in contents.items():
        upstream.corpus._publish(output / name, data)
    for name in FILES:
        _same(upstream._fingerprint(output / name, limits.member), manifest["outputs"][name], "Published payload changed")
    _same(upstream._code(), manifest["analysis_code"], "Code changed during publication")
    _same(_checkpoint(archive, expected, limits), manifest["input_archive"], "Archive changed during publication")
    upstream.corpus._publish(output / "manifest.json", _encoded(manifest))
    return manifest


def verify(archive, output, *, expected_sha256=ARCHIVE_SHA256, limits=Limits()):
    """Reconstruct all outputs from the original trusted archive, not self-hashes."""
    return upstream._guard(_verify, Path(archive), Path(output), expected_sha256, limits)


def _verify(archive, output, expected, limits):
    output = upstream._safe(output)
    _require(output.is_dir() and {p.name for p in output.iterdir()} == {*FILES, "manifest.json"}, "Incomplete/unexpected output inventory")
    contents, manifest = _build(archive, expected, limits)
    for name, data in {**contents, "manifest.json": _encoded(manifest)}.items():
        _same(upstream._fingerprint(output / name, limits.member), {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)},
              "Semantic reconstruction mismatch: " + name)
    _same(_checkpoint(archive, expected, limits), manifest["input_archive"], "Archive changed during verification")
    _same(upstream._code(), manifest["analysis_code"], "Code changed during verification")
    return {"verification": POLICY["verification"], "manifest": manifest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True, help="Independently trusted archive SHA256")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify", action="store_true", help="Strict reconstruction from the original archive")
    args = parser.parse_args(argv)
    try:
        (verify if args.verify else analyze)(args.archive, args.output, expected_sha256=args.expected_sha256)
    except DiagnosticError as error:
        parser.error(str(error))
    print("Verified cross-model diagnostics" if args.verify else "Completed retrospective cross-model diagnostics")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
