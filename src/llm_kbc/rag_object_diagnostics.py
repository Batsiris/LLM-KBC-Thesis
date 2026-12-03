"""Retrospective validation object attribution; no evidence or causal analysis.

Official scores remain authoritative. String statuses quantify all maximum
matchings; numerical credit follows the unchanged, fixed-order official loop.
"""

import argparse
import math
import platform
import re
import unicodedata
from collections import Counter, deque
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from . import rag_error_analysis as parent

corpus = parent.corpus
VERSION = "rag-object-diagnostics-v1"
IDENTITY_VERSION = "lm-kbc-gold-group-v1"
FILES = ("objects.jsonl", "numerical.jsonl", "summary.json")
STATUSES = ("definitely_matched", "definitely_unmatched", "ambiguous")
METRICS = ("signed_deviation", "absolute_error", "absolute_relative_error",
           "signed_relative_deviation", "prediction_to_gold_ratio",
           "gold_to_prediction_ratio", "log_magnitude_difference")
POPULATIONS = ("official_pairs", "unmatched_gold_proximity", "unmatched_prediction_proximity")
QUANTILES = {"q25": Fraction(1, 4), "q50": Fraction(1, 2), "q75": Fraction(3, 4),
             "q90": Fraction(9, 10), "q95": Fraction(19, 20)}
AREA_FACTOR = Fraction("2.589988110336")
FACTORS = {f"power10_{k}": Fraction(10) ** k for k in range(-6, 7) if k}
FACTORS.update(square_mile_to_square_kilometre=AREA_FACTOR,
               square_kilometre_to_square_mile=1 / AREA_FACTOR)
POLICY = {
    "string": "official-normalization-hopcroft-karp-alternating-reachability-v1",
    "numeric_credit": "official-float-first-alias-ordered-greedy-v1",
    "distance": "exact-rational-arithmetic-on-parsed-binary64; log10-binary64-v1",
    "nearest": "all-finite-counterparts; exact-absolute-distance; all-ties-original-order-v1",
    "ties": "aggregate-only-identical-defined-metrics-v1",
    "quantiles": "type7-exact-rational-interpolation-of-published-finite-values-v1",
    "scale_window": "1/100", "scale_formula": "abs((p/g)/factor-1)<=1/100",
    "factors": {k: {"numerator": str(v.numerator), "denominator": str(v.denominator),
                    "relations": ["hasArea"] if k.startswith("square_") else ["hasArea", "hasCapacity"]}
                for k, v in FACTORS.items()},
    "unit_reference": "https://www.nist.gov/pml/us-surveyfoot/revised-unit-conversion-factors",
    "evidence_stages_reserved": ["historical_raw", "cleaned_sections", "eligible_passages",
                                 "frozen_retrieved", "shared_packed"],
}
LIMITATIONS = [
    "RAG-06.2: " + limitation if "no assignment witnesses are produced" in limitation else limitation
    for limitation in parent.LIMITATIONS
] + [
    "RAG-06.3 produces deterministic, non-authoritative maximum-matching witnesses, separate from invariant matched-status attribution.",
    "Numerical proximity and scale flags do not create credit or establish unit errors.",
    "High cardinality and awardWonBy are confounded in this validation set.",
    "No evidence coverage or causal retrieval/generation attribution is implemented.",
]


@dataclass(frozen=True)
class Expectations:
    """Explicit pins; alternative values are for synthetic library fixtures only."""

    bundle_sha256: str = parent.BUNDLE_SHA256
    gold_sha256: str = parent.GOLD_SHA256
    archive_sha256: str = "2724f21cea2b3694a96aa0a1cbd74ce723e7e26e871d61df4119305c1d52c1aa"
    parent_queries_sha256: str = "aab74ec0780e9eaf3d8ce1a4440c7cf2efe2fab864bc360577261e7b1947c76f"
    parent_summary_sha256: str = "019c619d8a6144d861190e135b55c5edf3ba572f52075ca05763eae91f09bfd7"
    records_per_model: int = 475


class DiagnosticError(ValueError):
    """Incomplete, incompatible or contradictory diagnostic inputs/outputs."""


def _require(condition, message):
    if not condition:
        raise DiagnosticError(message)


def _same(actual, expected, message):
    _require(corpus._json_bytes(actual) == corpus._json_bytes(expected), message)


def _guard(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except DiagnosticError:
        raise
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError,
            EOFError, OverflowError, RecursionError, parent.tarfile.TarError, parent.zlib.error) as error:
        raise DiagnosticError(f"Invalid/incomplete diagnostic input or publication: {error}") from error


def _digest(value):
    return corpus._sha256(corpus._json_bytes(value))


def gold_identity(gold_sha256, subject, relation, group_index):
    """Identify a dataset group, not a resolved real-world entity. Never normalize."""
    _require(parent._hash(gold_sha256) and type(group_index) is int and group_index >= 0,
             "Invalid gold identity fingerprint/index")
    _require(all(isinstance(x, str) and x.strip() for x in (subject, relation)), "Invalid gold identity strings")
    return _digest({"identity_schema": IDENTITY_VERSION, "domain": "gold_group",
                    "benchmark": "lm-kbc-2026", "split": "val", "gold_sha256": gold_sha256,
                    "SubjectEntity": subject, "Relation": relation, "gold_group_index": group_index})


def _prediction_nodes(values, official, query_id, model, run_id, prediction_hash):
    nodes, seen = [], {}
    for i, value in enumerate(values):
        key = official.normalize_string(value)
        if key not in seen:
            j = len(nodes)
            seen[key] = j
            nodes.append({"prediction_index": j, "first_occurrence_index": i, "value": value,
                "normalized_key": key, "occurrences": [],
                "prediction_id": _digest({"identity_schema": VERSION, "domain": "prediction",
                    "query_id": query_id, "model_id": model, "run_id": run_id,
                    "prediction_sha256": prediction_hash, "retained_index": j, "normalized_key": key})})
        nodes[seen[key]]["occurrences"].append({"occurrence_index": i, "value": value})
    return nodes


def maximum_matching(adjacency, prediction_count):
    """Deterministic iterative Hopcroft–Karp; indices, not insertion/hash order.

    Left partition is gold. BFS builds shortest augmenting-path layers; iterative
    DFS avoids recursion limits on large synthetic alias graphs.
    """
    _require(type(prediction_count) is int and prediction_count >= 0, "Invalid prediction count")
    adj = [sorted(set(row)) for row in adjacency]
    _require(all(type(p) is int and 0 <= p < prediction_count for row in adj for p in row), "Invalid graph edge")
    gold_match, pred_match = [-1] * len(adj), [-1] * prediction_count
    while True:
        dist = [-1] * len(adj)
        queue = deque()
        for g in range(len(adj)):
            if gold_match[g] < 0:
                dist[g] = 0
                queue.append(g)
        shortest = math.inf
        while queue:
            g = queue.popleft()
            if dist[g] >= shortest:
                continue
            for p in adj[g]:
                mate = pred_match[p]
                if mate < 0:
                    shortest = dist[g] + 1
                elif dist[mate] < 0:
                    dist[mate] = dist[g] + 1
                    queue.append(mate)
        if shortest == math.inf:
            return gold_match, pred_match
        cursor = [0] * len(adj)
        for root in range(len(adj)):
            if gold_match[root] >= 0:
                continue
            stack, path = [root], []
            while stack:
                g = stack[-1]
                advanced = False
                while cursor[g] < len(adj[g]):
                    p = adj[g][cursor[g]]
                    cursor[g] += 1
                    mate = pred_match[p]
                    if mate < 0 and dist[g] + 1 == shortest:
                        for left, right in zip(stack, [*path, p], strict=True):
                            gold_match[left], pred_match[right] = right, left
                        stack.clear()
                        advanced = True
                        break
                    if mate >= 0 and dist[mate] == dist[g] + 1:
                        stack.append(mate)
                        path.append(p)
                        advanced = True
                        break
                if not advanced:
                    dist[g] = -1
                    stack.pop()
                    if path:
                        path.pop()


def string_attribution(groups, values, official):
    """Return compatibility, a separate witness, and invariant node statuses."""
    index = {}
    for p, value in enumerate(values):
        key = official.normalize_string(value)
        _require(key not in index, "String attribution requires retained unique predictions")
        index[key] = p
    adj = [sorted({index[k] for a in aliases if (k := official.normalize_string(a)) in index})
           for aliases in groups]
    gm, pm = maximum_matching(adj, len(values))
    size = len(groups) + len(values)
    directed, reverse = [[] for _ in range(size)], [[] for _ in range(size)]
    degree = [0] * len(values)
    for g, neighbors in enumerate(adj):
        for p in neighbors:
            degree[p] += 1
            a, b = (len(groups) + p, g) if gm[g] == p else (g, len(groups) + p)
            directed[a].append(b)
            reverse[b].append(a)

    def reachable(graph, roots):
        seen = set(roots)
        queue = deque(sorted(seen))
        while queue:
            for node in graph[queue.popleft()]:
                if node not in seen:
                    seen.add(node)
                    queue.append(node)
        return seen

    left = reachable(directed, [g for g, p in enumerate(gm) if p < 0])
    right = reachable(reverse, [len(groups) + p for p, g in enumerate(pm) if g < 0])
    gs = [STATUSES[1] if not adj[g] else STATUSES[2] if g in left else STATUSES[0] for g in range(len(groups))]
    ps = [STATUSES[1] if not degree[p] else STATUSES[2] if len(groups) + p in right else STATUSES[0] for p in range(len(values))]
    witness = [{"gold_group_index": g, "prediction_index": p} for g, p in enumerate(gm) if p >= 0]
    k = len(witness)
    for statuses in (gs, ps):
        counts = Counter(statuses)
        _require(counts[STATUSES[0]] <= k <= counts[STATUSES[0]] + counts[STATUSES[2]], "Attribution count contradiction")
    return {"compatibility_edges": [{"gold_group_index": g, "prediction_index": p}
                                     for g, row in enumerate(adj) for p in row],
            "gold_statuses": gs, "prediction_statuses": ps,
            "witness": {"role": "non_authoritative_maximum_matching_witness", "pairs": witness}, "tp": k}


def _parsed(text, official):
    value = official.try_parse_number(text)
    if value is None:
        kind = "unparseable"
    elif math.isnan(value):
        kind = "nan"
    elif math.isinf(value):
        kind = "positive_infinity" if value > 0 else "negative_infinity"
    elif value == 0:
        kind = "negative_zero" if math.copysign(1, value) < 0 else "positive_zero"
    else:
        kind = "finite"
    finite = value is not None and math.isfinite(value)
    return value, {"text": text, "classification": kind, "value": value if finite else None,
                   "float_hex": value.hex() if finite else None}


def _metric(value):
    if isinstance(value, str):
        return {"value": None, "reason": value}
    try:
        converted = float(value)
    except OverflowError:
        return {"value": None, "reason": "arithmetic_overflow"}
    if not math.isfinite(converted):
        return {"value": None, "reason": "arithmetic_overflow"}
    if converted == 0 and value != 0:
        return {"value": None, "reason": "arithmetic_underflow"}
    return {"value": converted, "reason": None}


def _distance_values(gold, prediction):
    if gold is None or prediction is None:
        return dict.fromkeys(METRICS, "unparseable_input")
    if not math.isfinite(gold) or not math.isfinite(prediction):
        return dict.fromkeys(METRICS, "nonfinite_input")
    g, p = Fraction(gold), Fraction(prediction)
    delta = p - g
    return dict(zip(METRICS, (delta, abs(delta), abs(delta) / abs(g) if g else "zero_gold",
        delta / abs(g) if g else "zero_gold", p / g if g else "zero_gold",
        g / p if p else "zero_prediction",
        math.log10(abs(prediction)) - math.log10(abs(gold)) if p and g else "zero_log_domain"), strict=True))


def _scale(gold, prediction, relation):
    if gold is None or prediction is None:
        reason = "unparseable_input"
    elif not math.isfinite(gold) or not math.isfinite(prediction):
        reason = "nonfinite_input"
    elif gold <= 0 or prediction <= 0:
        reason = "nonpositive_input"
    else:
        ratio = Fraction(prediction) / Fraction(gold)
        flags = [name for name, factor in FACTORS.items()
                 if relation in POLICY["factors"][name]["relations"] and abs(ratio / factor - 1) <= Fraction(1, 100)]
        return {"eligible": True, "reason": None, "factors": flags}
    return {"eligible": False, "reason": reason, "factors": []}


def numeric_trace(groups, values, official):
    """Follow actual upstream skips/comparisons, ending each scan at first credit."""
    gold = [_parsed(a[0], official) for a in groups]
    predictions = [_parsed(p, official) for p in values]
    matched, credited, trace = set(), set(), []
    for p, (number, _) in enumerate(predictions):
        examined, credit = [], None
        if number is not None:
            for g, (target, _) in enumerate(gold):
                item = {"gold_group_index": g}
                if g in matched:
                    item["skip_reason"] = "already_credited"
                elif target is None:
                    item["skip_reason"] = "unparseable_first_alias"
                elif target == 0:
                    item["skip_reason"] = "zero_gold"
                else:
                    quotient = abs(number - target) / target
                    ok = quotient <= parent.TOLERANCE
                    item.update(skip_reason=None, official_comparison={"value": quotient if math.isfinite(quotient) else None,
                        "nonfinite": None if math.isfinite(quotient) else "nan" if math.isnan(quotient) else
                        "positive_infinity" if quotient > 0 else "negative_infinity", "within_tolerance": ok})
                    if ok:
                        matched.add(g)
                        credited.add(p)
                        credit = g
                examined.append(item)
                if credit is not None:
                    break
        trace.append({"prediction_index": p, "examined_gold": examined, "credited_gold_group_index": credit,
                      "skip_reason": "unparseable_prediction" if number is None else None})
    return gold, predictions, matched, credited, trace


def _population_row(anchor, candidates, reason=None):
    """Aggregate each metric once per anchor only when defined and tie-invariant."""
    metrics = {}
    for key in METRICS:
        if not candidates:
            metrics[key] = _metric(reason)
            continue
        values = [c["_values"][key] for c in candidates]
        if len(values) > 1 and (any(isinstance(v, str) for v in values) or any(v != values[0] for v in values)):
            metrics[key] = _metric("tie_undefined" if any(isinstance(v, str) for v in values) else "tie_disagreement")
        else:
            metrics[key] = _metric(values[0])
    eligible = [c["scale"] for c in candidates if c["scale"]["eligible"]]
    any_flags = set().union(*(set(c["factors"]) for c in eligible))
    all_flags = set.intersection(*(set(c["scale"]["factors"]) for c in candidates)) if candidates else set()
    excluded = {c["scale"]["reason"] for c in candidates if not c["scale"]["eligible"]}
    scale_reason = next(iter(excluded)) if len(excluded) == 1 else "mixed_ineligible_candidates" if excluded else None
    scale = {"any_eligible": bool(eligible), "all_eligible": bool(candidates) and len(eligible) == len(candidates),
        "any_factors": [k for k in FACTORS if k in any_flags], "all_factors": [k for k in FACTORS if k in all_flags],
        "reason": reason if not candidates else scale_reason}
    return {"anchor": anchor, "candidate_count": len(candidates), "metrics": metrics, "scale": scale,
            "candidates": [{k: v for k, v in c.items() if k != "_values"} for c in candidates]}


def numerical_diagnostics(groups, values, relation, official):
    gold, preds, mg, mp, trace = numeric_trace(groups, values, official)

    def candidate(g, p):
        v = _distance_values(gold[g][0], preds[p][0])
        return {"gold_group_index": g, "prediction_index": p, "gold_officially_matched": g in mg,
                "prediction_officially_matched": p in mp, "_values": v,
                "metrics": {k: _metric(x) for k, x in v.items()}, "scale": _scale(gold[g][0], preds[p][0], relation)}

    populations = {k: [] for k in POPULATIONS}
    for entry in trace:
        if entry["credited_gold_group_index"] is not None:
            g, p = entry["credited_gold_group_index"], entry["prediction_index"]
            populations["official_pairs"].append(_population_row({"gold_group_index": g, "prediction_index": p}, [candidate(g, p)]))
    for side, anchors, counterparts, matched, population in (
            ("gold", gold, preds, mg, "unmatched_gold_proximity"),
            ("prediction", preds, gold, mp, "unmatched_prediction_proximity")):
        for i, (value, _) in enumerate(anchors):
            if i in matched:
                continue
            anchor = {"gold_group_index" if side == "gold" else "prediction_index": i}
            reason = "unparseable_anchor" if value is None else "nonfinite_anchor" if not math.isfinite(value) else None
            finite = [(j, target) for j, (target, _) in enumerate(counterparts)
                      if target is not None and math.isfinite(target)]
            candidates = []
            if reason is None and finite:
                distances = [(j, abs(Fraction(value) - Fraction(target))) for j, target in finite]
                nearest = min(d for _, d in distances)
                for j, d in distances:
                    if d == nearest:
                        candidates.append(candidate(i, j) if side == "gold" else candidate(j, i))
            elif reason is None:
                reason = "no_counterparts" if not counterparts else "no_finite_counterparts"
            populations[population].append(_population_row(anchor, candidates, reason))
    return {"gold_values": [d for _, d in gold], "prediction_values": [d for _, d in preds],
            "trace": trace, "gold_statuses": ["official_greedy_matched" if i in mg else "official_greedy_unmatched" for i in range(len(gold))],
            "prediction_statuses": ["official_greedy_matched" if i in mp else "official_greedy_unmatched" for i in range(len(preds))],
            "tp": len(mg), "populations": populations}


def _quantile_metric(values, q):
    if not values:
        return _metric("empty_eligible_population")
    ordered = sorted(values)
    h = (len(ordered) - 1) * q
    low = h.numerator // h.denominator
    high = min(low + 1, len(ordered) - 1)
    weight = h - low
    return _metric(Fraction(ordered[low]) * (1 - weight) + Fraction(ordered[high]) * weight)


def _quantile(values, q):
    return _quantile_metric(values, q)["value"]


def _population_summary(rows, relation):
    result = {"population_size": len(rows), "metrics": {}, "scale": {}}
    for name in METRICS:
        values = [r["metrics"][name]["value"] for r in rows if r["metrics"][name]["reason"] is None]
        reasons = Counter(r["metrics"][name]["reason"] for r in rows if r["metrics"][name]["reason"] is not None)
        packed = {k: _quantile_metric(values, q) for k, q in QUANTILES.items()}
        qs = {k: p["value"] for k, p in packed.items()}
        result["metrics"][name] = {"total": len(rows), "eligible": len(values), "excluded_by_reason": dict(sorted(reasons.items())),
            "median": qs["q50"], **qs, "statistic_reasons": {"median": packed["q50"]["reason"],
                                                            **{k: p["reason"] for k, p in packed.items()}}}
    for mode in ("any", "all"):
        eligible = [r for r in rows if r["scale"][mode + "_eligible"]]
        excluded = Counter(r["scale"]["reason"] for r in rows if not r["scale"][mode + "_eligible"])
        result["scale"][mode] = {"total": len(rows), "eligible": len(eligible),
            "excluded_by_reason": dict(sorted(excluded.items())),
            "factors": {k: {"count": sum(k in r["scale"][mode + "_factors"] for r in eligible),
                             "denominator": len(eligible)} for k in FACTORS
                        if relation in POLICY["factors"][k]["relations"]}}
    return result


def _attribution_counts(rows):
    scores = [r["score"] for r in rows]
    return {"model_query_instances": len(rows), "gold_group_instances": sum(s["total_gt"] for s in scores),
        "retained_predictions": sum(s["total_pred"] for s in scores), "tp": sum(s["tp"] for s in scores),
        "fp": sum(s["total_pred"] - s["tp"] for s in scores), "fn": sum(s["total_gt"] - s["tp"] for s in scores),
        "gold_statuses": dict(sorted(Counter(g["status"] for r in rows for g in r["gold"]).items())),
        "prediction_statuses": dict(sorted(Counter(p["status"] for r in rows for p in r["predictions"]).items())),
        "parsing_statuses": dict(sorted(Counter(r["parsing_status"] for r in rows).items()))}


def _summary(objects, numerical, models):
    return {"schema_version": VERSION, "scope": "retrospective_validation_only",
        "unique_queries": len({r["query_id"] for r in objects}),
        "unique_gold_group_ids": len({g["gold_id"] for r in objects for g in r["gold"]}),
        "attribution": _attribution_counts(objects),
        "per_model": {model: {"attribution": _attribution_counts([r for r in objects if r["model_id"] == model]),
            "numerical_relations": {relation: {population: _population_summary([item for r in numerical
                if r["model_id"] == model and r["Relation"] == relation for item in r["populations"][population]], relation)
                for population in POPULATIONS} for relation in ("hasArea", "hasCapacity")}} for model in models}}


def _read(path):
    _require(path.is_file() and path.stat().st_size <= parent.MAX_COMPRESSED, "Missing/oversized input")
    data = path.read_bytes()
    _require(len(data) <= parent.MAX_COMPRESSED, "Oversized input")
    return data


def _code():
    names = {Path(__file__).name, "rag_error_analysis.py", "candidate_audit.py", "bm25_retrieval.py", *parent.SOURCE_FILES,
             "_vendor/lm_kbc_2026/evaluate.py", "_vendor/lm_kbc_2026/LICENSE", "_vendor/lm_kbc_2026/provenance.json"}
    return {n: corpus._sha256((Path(__file__).parent / n).read_bytes()) for n in sorted(names)}


def _inputs(bundle, checksum, gold, parent_analysis, parent_archive, expected):
    _require(isinstance(expected, Expectations), "Expected explicit Expectations")
    for k, v in asdict(expected).items():
        _require(type(v) is int and v > 0 if k == "records_per_model" else parent._hash(v), "Invalid expectations")
    _require(gold.name == "val.jsonl" and gold.resolve().name == "val.jsonl", "Only pinned validation gold is supported")
    paths = {"bundle": bundle, "checksum": checksum, "gold": gold, "parent_archive": parent_archive,
             **{"parent/" + n: parent_analysis / n for n in ("queries.jsonl", "summary.json", "manifest.json")}}
    data = {k: _read(p) for k, p in paths.items()}
    for key, digest in (("gold", expected.gold_sha256), ("parent_archive", expected.archive_sha256),
                        ("parent/queries.jsonl", expected.parent_queries_sha256),
                        ("parent/summary.json", expected.parent_summary_sha256)):
        _require(corpus._sha256(data[key]) == digest, f"Input fingerprint mismatch: {key}")
    archived = parent._archive(data["parent_archive"], "Pinned parent archive")
    snapshots = ("src/llm_kbc/rag_error_analysis.py", "tests/test_rag_error_analysis.py", "docs/rag_error_analysis.md")
    inventory = {"SHA256SUMS", "SOURCE_GIT_REVISION.txt", "provenance.json", "verification.json",
                 *("analysis/" + n for n in ("queries.jsonl", "summary.json", "manifest.json")),
                 *("source_snapshot/" + n for n in snapshots)}
    _same(sorted(archived), sorted(inventory), "Unexpected parent archive inventory")
    _same(parent._checksums(archived["SHA256SUMS"], "Parent checksums"),
          {n: corpus._sha256(b) for n, b in archived.items() if n != "SHA256SUMS"}, "Parent payload checksum mismatch")
    for n in ("queries.jsonl", "summary.json", "manifest.json"):
        _require(archived["analysis/" + n] == data["parent/" + n], "Parent differs from pinned archive: " + n)
    root = Path(__file__).resolve().parents[2]
    for n in snapshots:
        _require((root / n).read_bytes() == archived["source_snapshot/" + n], "Frozen parent source mismatch")
    completed = parent._object(data["parent/manifest.json"], "Parent completion")
    _same([completed[k] for k in ("schema_version", "policy_version", "status", "scope")],
          [parent.VERSION, parent.POLICY, "complete", "retrospective_validation_only"], "Parent completion version/status")
    _same(completed["outputs"], {n: parent._fingerprint(data["parent/" + n]) for n in ("queries.jsonl", "summary.json")},
          "Parent completion output fingerprints")
    _require(archived["SOURCE_GIT_REVISION.txt"] == (completed["analysis_code"]["git_head"] + "\n").encode("ascii"),
             "Parent execution revision mismatch")
    code = _code()
    _same(completed["analysis_code"]["files_sha256"], {n: code[n] for n in ("rag_error_analysis.py", *parent.SOURCE_FILES)},
          "Parent analysis source fingerprints")
    provenance = parent._object(archived["provenance.json"], "Archive provenance")
    _same(provenance["source_git_revision"], completed["analysis_code"]["git_head"], "Archive execution provenance")
    _require(provenance["analysis_source_uncommitted_at_execution"] is True, "Missing historical uncommitted-source limitation")
    _same(completed["inputs"], {k: parent._fingerprint(data[k]) for k in ("bundle", "checksum", "gold")}, "Parent input bindings")
    _same(completed["expected_inputs"], {"bundle_sha256": expected.bundle_sha256, "gold_sha256": expected.gold_sha256,
        "records_per_model": expected.records_per_model, "experiment_source_commit": parent.SOURCE_COMMIT,
        "packing_identity_sha256": parent.PACKING_ID, "tolerance": parent.TOLERANCE}, "Parent expectations")
    archives = parent._bundle(data["bundle"], data["checksum"], bundle.name, expected.bundle_sha256)
    return paths, data, completed, archives


def _build(*, bundle, checksum, gold, parent_analysis, parent_archive, expected):
    paths, data, completed, archives = _inputs(bundle, checksum, gold, parent_analysis, parent_archive, expected)
    official, evaluator = parent._official()
    labels = [parent._validate_record(r, "Validation gold") for r in parent._rows(data["gold"], "Validation gold")]
    _require(len(labels) == expected.records_per_model and all(r["Relation"] in official.RELATION_TYPE for r in labels),
             "Gold count/relation mismatch")
    parent._identities(labels, "Gold")
    hashes, roster = parent._experiment_sources()
    profiles = {p["model"]: p for p in roster}
    runs, common = {}, None
    for payload, fingerprints in archives:
        model, old_rows, provenance, shared = parent._validate_run(payload, labels, expected.gold_sha256, official,
                                                               evaluator, hashes, profiles)
        _require(model not in runs, "Duplicate model")
        if common is not None:
            _same(shared, common, "Cross-model evidence bindings")
        common = shared
        predictions = parent._rows(payload["inference/predictions.jsonl"], "Predictions")
        meta = parent._object(payload["inference/predictions.jsonl.metadata.json"], "Metadata")
        runs[model] = (old_rows, predictions, meta, {**provenance, "archive": fingerprints})
    _same(sorted(runs), sorted(profiles), "Model roster mismatch")
    models = list(profiles)
    old_rows = [r for model in models for r in runs[model][0]]
    _require(data["parent/queries.jsonl"] == b"".join(corpus._json_bytes(r) for r in old_rows), "Parent query semantics mismatch")
    _require(data["parent/summary.json"] == corpus._json_bytes(parent._summary(old_rows, models, official)), "Parent summary semantics mismatch")
    _same(completed["experiments"], {m: runs[m][3] for m in models}, "Parent experiment bindings")
    _same(completed["model_order"], models, "Parent model order")
    _same(completed["evaluator"], evaluator, "Parent evaluator")
    _same([completed["unique_dataset_queries"], completed["model_query_instances"]],
          [len(labels), len(old_rows)], "Parent coverage")
    objects, numerical = [], []
    for model in models:
        previous, predictions, metadata, _ = runs[model]
        for i, (label, prediction, prior) in enumerate(zip(labels, predictions, previous, strict=True), 1):
            subject, relation = label["SubjectEntity"], label["Relation"]
            query_id = _digest({"identity_schema": IDENTITY_VERSION, "domain": "query", "benchmark": "lm-kbc-2026",
                "split": "val", "gold_sha256": expected.gold_sha256, "SubjectEntity": subject, "Relation": relation})
            gs = [{"gold_group_index": j, "evidence_object_index": j + 1,
                "gold_id": gold_identity(expected.gold_sha256, subject, relation, j), "aliases": aliases,
                "aliases_sha256": _digest(aliases)} for j, aliases in enumerate(label["ObjectEntities"])]
            ps = _prediction_nodes(prediction["ObjectEntities"], official, query_id, model,
                                   metadata["experiment_identity_sha256"], metadata["output_sha256"])
            header = {"schema_version": VERSION, "model_id": model, "input_index": i, "query_id": query_id,
                      "SubjectEntity": subject, "Relation": relation, "parsing_status": prior["parsing_status"],
                      "raw_response_sha256": prior["raw_response_sha256"], "parent_record_sha256": _digest(prior)}
            values = [p["value"] for p in ps]
            if official.RELATION_TYPE[relation] == "numeric":
                result = numerical_diagnostics(label["ObjectEntities"], values, relation, official)
                numerical.append({**header, **result})
                edges, witness, kind = None, None, POLICY["numeric_credit"]
            else:
                result = string_attribution(label["ObjectEntities"], values, official)
                edges, witness, kind = result["compatibility_edges"], result["witness"], POLICY["string"]
            score = prior["score"]
            _same([len(gs), len(ps), result["tp"]], [score["total_gt"], score["total_pred"], score["tp"]],
                  "Diagnostic attribution disagrees with official G/P/TP (and FP/FN)")
            for g, status in zip(gs, result["gold_statuses"], strict=True):
                g["status"] = status
            for p, status in zip(ps, result["prediction_statuses"], strict=True):
                p["status"] = status
            objects.append({**header, "score": score, "gold": gs, "predictions": ps,
                "raw_prediction_count": len(prediction["ObjectEntities"]), "attribution_policy": kind,
                "compatibility_edges": edges, "witness": witness})
    summary = _summary(objects, numerical, models)
    contents = {"objects.jsonl": b"".join(corpus._json_bytes(r) for r in objects),
                "numerical.jsonl": b"".join(corpus._json_bytes(r) for r in numerical), "summary.json": corpus._json_bytes(summary)}
    _require(all(len(b) <= parent.MAX_COMPRESSED for b in contents.values()), "Output exceeds the reader's 64 MiB per-file limit")
    manifest = {"schema_version": VERSION, "status": "complete", "scope": "retrospective_validation_only",
        "artifact_role": "gold_aware_object_diagnostics_not_runtime_features", "policy": POLICY,
        "identity_schema": IDENTITY_VERSION, "expected_inputs": asdict(expected),
        "inputs": {k: parent._fingerprint(v) for k, v in data.items()},
        "parent_execution_git_head": completed["analysis_code"]["git_head"],
        "model_order": models, "record_counts": {"objects": len(objects), "numerical": len(numerical)},
        "evaluator": evaluator, "official_tolerance": parent.TOLERANCE,
        "historical_inference_source_commit": parent.SOURCE_COMMIT, "packing_identity_sha256": parent.PACKING_ID,
        "experiments": {m: {"experiment_identity_sha256": runs[m][2]["experiment_identity_sha256"],
            "prediction_file": runs[m][3]["archive"]["payloads"]["inference/predictions.jsonl"],
            "model_profile": profiles[m], "parent_experiment_sha256": _digest(completed["experiments"][m])} for m in models},
        "historical_working_tree_dirty": {m: runs[m][2]["source"]["working_tree_dirty"] for m in models},
        "analysis_code": {"git_head": parent._git("rev-parse", "HEAD").decode().strip(), "files_sha256": _code()},
        "environment": {"python": platform.python_version(), "pandas": official.pd.__version__, "unicode": unicodedata.unidata_version},
        "limitations": LIMITATIONS, "outputs": {k: parent._fingerprint(v) for k, v in contents.items()}}
    return contents, manifest, paths, data


def _arguments(bundle, checksum, gold, parent_analysis, parent_archive, expected):
    return {"bundle": Path(bundle), "checksum": Path(checksum), "gold": Path(gold),
            "parent_analysis": Path(parent_analysis), "parent_archive": Path(parent_archive), "expected": expected}


def analyze(*, bundle, checksum, gold, parent_analysis, parent_archive, output, expected=Expectations()):
    """Validate/attribute in memory, then reserve a new output directory and publish."""
    return _guard(_analyze, Path(output), _arguments(bundle, checksum, gold, parent_analysis, parent_archive, expected))


def _analyze(output, arguments):
    _require(not output.exists() and not output.is_symlink() and output.parent.is_dir(), "Output must be new; refusing overwrite")
    _require(not any(p.is_symlink() for p in (output, *output.absolute().parents)), "Output must not traverse symlinks")
    for protected in (arguments["parent_analysis"], arguments["gold"].parent):
        _require(not output.resolve().is_relative_to(protected.resolve()), "Output must be separate from protected inputs")
    contents, manifest, paths, data = _build(**arguments)
    _require(all(_read(p) == data[k] for k, p in paths.items()), "Inputs changed before publication")
    _same(_code(), manifest["analysis_code"]["files_sha256"], "Code changed before publication")
    output.mkdir()
    for name, content in contents.items():
        corpus._publish(output / name, content)
    corpus._publish(output / "manifest.json", corpus._json_bytes(manifest))
    return manifest


def verify(*, bundle, checksum, gold, parent_analysis, parent_archive, output, expected=Expectations()):
    """Strictly reconstruct semantics from pinned original inputs, not just hashes."""
    return _guard(_verify, Path(output), _arguments(bundle, checksum, gold, parent_analysis, parent_archive, expected))


def _verify(output, arguments):
    _require(output.is_dir() and not output.is_symlink() and
             {p.name for p in output.iterdir()} == {*FILES, "manifest.json"} and
             all(p.is_file() and not p.is_symlink() for p in output.iterdir()), "Incomplete/unexpected diagnostic file inventory")
    manifest = parent._object(_read(output / "manifest.json"), "Object diagnostic completion")
    contents, reconstructed, paths, data = _build(**arguments)
    # A subsequent commit may contain identical code. Execution HEAD is historical
    # metadata, not reconstructed historical authenticity; code hashes must match.
    head = manifest["analysis_code"]["git_head"]
    _require(isinstance(head, str) and re.fullmatch(r"[0-9a-f]{40}", head), "Invalid execution Git revision")
    parent._git("cat-file", "-e", head + "^{commit}")
    reconstructed["analysis_code"]["git_head"] = head
    _same(manifest, reconstructed, "Completion/provenance/summary fingerprint semantics mismatch")
    for name, expected_bytes in contents.items():
        _require(_read(output / name) == expected_bytes, "Diagnostic semantic reconstruction mismatch: " + name)
    _require(all(_read(p) == data[k] for k, p in paths.items()), "Inputs changed during verification")
    return {"verification": "original-input-semantic-reconstruction", "manifest": manifest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "checksum", "gold", "parent-analysis", "parent-archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Reconstruct completed output semantics; never publish")
    args = vars(parser.parse_args(argv))
    function = verify if args.pop("verify") else analyze
    try:
        function(**args)
    except (DiagnosticError, ModuleNotFoundError) as error:
        parser.error(str(error))
    print("Strict semantic verification complete" if function is verify else "Object diagnostics complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
