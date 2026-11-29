"""Offline, gold-aware mention diagnostics; never imported by retrieval/inference."""

import argparse
import math
import re
import sys
import unicodedata
from collections import Counter
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote

from . import bm25_retrieval as bm25
from . import evidence_corpus as corpus
from . import rag_query, rag_retrieval
from .dataset_inspector import _validate_record
from .wikipedia_collect import _json_object, _timestamp


VERSION = "rag-evidence-coverage-v3"
TRAIN_SHA256 = "ad37cd30d1ff4b9f1ef2579b25e64093b202c40da11e8c412e13386f1e5d332e"
PILOT_RETRIEVAL_SHA256 = "301217ec43e722cb399a96714ef94092043908643e0a0dd8e38fbfab8ae3adb1"
STAGES = ("raw", "processed", "retrieved")
VIEWS = ("primary", "aliases")
FILES = ("queries.jsonl", "summary.json", "report.md")
NUMERIC_RELATIONS = frozenset({"hasArea", "hasCapacity"})
# Deliberately small, explicit heuristic, not a complete English ambiguity model.
COMMON_WORDS = frozenset("a an the and or as at by for from in is it may of on to us will reading march".split())
POLICY = {
    "version": VERSION, "text_normalization": "NFKC-casefold-whitespace-v1",
    "boundaries": "Unicode-letter-mark-number-underscore-v1",
    "numeric": "exact-Decimal-context-exclusions-v3",
    "numeric_fragment_blockers": ".,+/*^\u2212\u2013\u2014\u2044\u2215\u00d7\u00f7\u00b7",
    "adjacent_whitespace_separated_numeric_fragments": "reject_without_interpretation",
    "numeric_context": "exclude-URL-spans-and-spaced-numeric-expressions-v1",
    "numeric_relations": sorted(NUMERIC_RELATIONS), "relative_tolerance": None,
    "ambiguity": "shared-normalized-alias; <=3-alphanumerics; uppercase-code<=5; fixed-common-words",
    "common_words": sorted(COMMON_WORDS), "ambiguous_matches_count_as_covered": False,
    "ambiguity_equivalence": "union-reasons-within-object-normalized-alias-groups-v1",
    "excluded_matches_count_as_covered": False,
    "context_characters": 80, "offsets": "normalized-text-Unicode-codepoints-half-open",
    "excerpt_validation": "source-length-reason-bounds-and-overlap-v1",
    "raw_scope": "query-selected-collected-documents-including-zero-passage-articles",
}
_UNSIGNED = r"(?:[0-9]+|[1-9][0-9]{0,2}(?:,[0-9]{3})+)(?:\.[0-9]+)?"
NUMBER = re.compile(r"[+-]?" + _UNSIGNED)
NUMBER_CANDIDATE = re.compile(r"[+-]?[0-9][0-9,.]*")
_ATOM = r"[+\-\u2212]?\s*" + _UNSIGNED + r"(?:\s*e\s*[+\-]?\s*[0-9]+)?(?![0-9,.])"
_EXPRESSION = re.compile(r"(?<![0-9,.])" + _ATOM + r"(?:\s*(?:\*\*|[+\-/*:^x\u2212\u2013\u2014\u2044\u2215\u00d7\u00f7\u00b7])\s*" + _ATOM + r")+")
# Keep conservative scientific-like rejection even for unsupported mantissas
# such as "5. e3"; recognizing that syntax never parses/evaluates its value.
_SCIENTIFIC = re.compile(r"[0-9][0-9,.]*\s*e\s*[+\-]?\s*[0-9]+")
_EXPRESSION_CHARACTERS = frozenset("0123456789.,+-/*:^xe \u2212\u2013\u2014\u2044\u2215\u00d7\u00f7\u00b7")
_URL = re.compile(r"(?:https?://|ftp://|//|www\.)[^\s<>\"{}|]+")
_URL_END = re.compile(r"[\s<>\"{}|]")
EXCLUSIONS = frozenset({"url_component", "numeric_expression_component", "embedded_numeric_token",
    "unsupported_numeric_boundary", "ambiguous_space_grouping", "separated_sign"})


class CoverageError(ValueError):
    """Invalid gold alignment, evidence, or diagnostic artifact."""


def normalize(text):
    """Conservative compatibility/case/whitespace normalization, retaining accents."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def number(text):
    """Exact decimal parsing, deliberately distinct from official float/tolerance scoring."""
    return Decimal(text.replace(",", "")) if NUMBER.fullmatch(text) else None


def _word(char):
    return bool(char) and (char == "_" or unicodedata.category(char)[0] in "LMN")


def _numeric_observations(text):
    """Yield exact numeric tokens and exclusions, without interpreting expressions.

    Malformed numeric fragments are never split/repaired into guessed values.
    Valid tokens inside unsupported contexts remain auditable observations.
    """
    urls = [m.span() for m in _URL.finditer(text)]
    expressions = [m.span() for pattern in (_EXPRESSION, _SCIENTIFIC) for m in pattern.finditer(text)]
    for match in NUMBER_CANDIDATE.finditer(text):
        start, end = match.span()
        token = match.group()
        delimited = (token[-1:] in {".", ","} and number(token[:-1]) is not None
            and (end == len(text) or not _word(text[end]) and text[end] not in ".,"))
        if delimited:
            token, end = token[:-1], end - 1
        value = number(token)
        if value is None:
            continue
        reasons = set()
        if any(low <= start < high for low, high in urls):
            reasons.add("url_component")
        if any(low <= start < high for low, high in expressions):
            reasons.add("numeric_expression_component")
        left, right = text[start - 1:start] if start else "", text[match.end():match.end() + 1]
        forbidden = POLICY["numeric_fragment_blockers"]
        if _word(left) or _word(right):
            reasons.add("embedded_numeric_token")
        if left and left in forbidden or right and right in forbidden:
            reasons.add("unsupported_numeric_boundary")
        # A hyphen followed by a word can delimit ordinary prose, e.g. 5556-seat.
        if right == "-" and not _word(text[match.end() + 1:match.end() + 2]):
            reasons.add("unsupported_numeric_boundary")
        if re.search(r"[+\-\u2212]\s+$", text[:start]):
            reasons.add("separated_sign")
        previous = re.search(r"[0-9]\s+$", text[:start])
        if ((previous and not any(low <= previous.start() < high for low, high in urls))
                or not delimited and re.match(r"\s+[0-9]", text[match.end():])):
            reasons.add("ambiguous_space_grouping")
        yield start, end, value, sorted(reasons)


def _text_spans(text, alias):
    for match in re.finditer(r"(?=" + re.escape(alias) + r")", text):
        start, end = match.start(), match.start() + len(alias)
        if not _word(text[start - 1:start] if start else "") and not _word(text[end:end + 1]):
            yield start, end


def _numeric_reason_bounds(text, start, end, *, left_complete, right_complete):
    """Return exclusions proved by the excerpt and exclusions it cannot disprove.

    Clipping can hide URL prefixes or part of a numeric expression. Immediate
    boundaries/signs stay observable. No outside text or number is reconstructed.
    """
    local = next(reasons for low, high, value, reasons in _numeric_observations(text)
                 if (low, high) == (start, end))
    dependent = {"url_component", "numeric_expression_component", "ambiguous_space_grouping"}
    required = set(local) - dependent
    possible = set(required)

    def include(reason, proven, unknown=False):
        if proven:
            required.add(reason)
        if proven or unknown:
            possible.add(reason)

    def url_membership(position):
        if any(m.start() <= position < m.end() for m in _URL.finditer(text)):
            return True
        if left_complete or _URL_END.search(text[:position]):
            return False
        return None  # An unseen URL prefix can still reach this position.

    membership = url_membership(start)
    include("url_component", membership is True, membership is None)
    previous = re.search(r"[0-9]\s+$", text[:start])
    previous_url = url_membership(previous.start()) if previous else True
    candidate_end = next(m.end() for m in NUMBER_CANDIDATE.finditer(text) if m.start() == start)
    right_group = candidate_end == end and re.match(r"\s+[0-9]", text[candidate_end:])
    include("ambiguous_space_grouping", bool(right_group or previous and previous_url is False),
            bool(previous and previous_url is None))

    spans = [m.span() for pattern in (_EXPRESSION, _SCIENTIFIC) for m in pattern.finditer(text)
             if m.start() <= start < m.end()]
    proven = any((low > 0 or left_complete) and (high < len(text) or right_complete) for low, high in spans)
    # A hard lexical barrier bounds the expression dependency. An unfinished
    # expression-character run at a clipped edge cannot be fully reclassified.
    open_left = not left_complete and all(c in _EXPRESSION_CHARACTERS for c in text[:start])
    open_right = not right_complete and all(c in _EXPRESSION_CHARACTERS for c in text[end:])
    include("numeric_expression_component", proven, bool(spans) or open_left or open_right)
    return required, possible


def _alias_key(alias, numeric):
    return number(normalize(alias)) if numeric else normalize(alias)


def _ambiguity(alias, key, shared, numeric):
    reasons = []
    if shared[key] > 1:
        reasons.append("shared_by_gold_objects")
    if not numeric:
        compact = "".join(c for c in key if c.isalnum())
        if len(compact) <= 3:
            reasons.append("short_alias")
        if alias.isupper() and len(compact) <= 5:
            reasons.append("short_uppercase_code")
        if key in COMMON_WORDS:
            reasons.append("common_word")
    return reasons


def _inventories(groups, numeric):
    shared = Counter(key for aliases in groups
        for key in {_alias_key(a, numeric) for a in aliases} if key is not None)
    inventories = []
    for aliases in groups:
        reasons = {}
        for alias in aliases:
            key = _alias_key(alias, numeric)
            reasons.setdefault(key, set()).update(_ambiguity(alias, key, shared, numeric))
        inventories.append([{"alias": alias, "normalized_alias": normalize(alias),
            "numeric_value": str(_alias_key(alias, True)) if numeric and _alias_key(alias, True) is not None else None,
            "unsupported_numeric_alias": numeric and _alias_key(alias, True) is None,
            "ambiguity_reasons": sorted(reasons[_alias_key(alias, numeric)])} for alias in dict.fromkeys(aliases)])
    return inventories


def _stage_state(witnesses):
    return {"covered": any(not w["ambiguity_reasons"] and not w["exclusion_reasons"] for w in witnesses),
        "ambiguous_observation": any(w["ambiguity_reasons"] for w in witnesses),
        "excluded_observation": any(w["exclusion_reasons"] for w in witnesses), "witnesses": witnesses}


def _patterns(states):
    flags = [states[s]["covered"] for s in STAGES]
    patterns = []
    if flags[2]: patterns.append("mentioned_in_retrieved")
    if flags[1] and not flags[2]: patterns.append("processed_not_retrieved")
    if flags[0] and not flags[1]: patterns.append("raw_not_processed")
    if not any(flags): patterns.append("absent_from_all_unambiguous_matches")
    if (flags[1] and not flags[0]) or (flags[2] and not flags[1]): patterns.append("non_monotonic")
    if not any(flags) and any(states[s]["ambiguous_observation"] for s in STAGES): patterns.append("ambiguous_only")
    if not any(flags) and any(states[s]["excluded_observation"] for s in STAGES): patterns.append("excluded_only")
    return patterns


def match_objects(groups, relation, evidence):
    """Object-level, independent stage states with all candidate match witnesses.

    Evidence is an ordered mapping stage -> source records. Text is normalized
    independently per record: no cross-passage matching or stage-subset assumptions.
    """
    numeric = relation in NUMERIC_RELATIONS
    inventories = _inventories(groups, numeric)
    prepared = {stage: [(row, text, list(_numeric_observations(text)) if numeric else [],
        corpus._sha256(text.encode("utf-8"))) for row in evidence[stage] for text in [normalize(row["text"])]] for stage in STAGES}
    objects = []
    for ordinal, aliases in enumerate(groups, 1):
        result = {"object_index": ordinal, "primary_label_proxy": aliases[0], "aliases": aliases, "views": {}}
        result["alias_inventory"] = inventories[ordinal - 1]
        by_alias = {item["alias"]: item for item in result["alias_inventory"]}
        for view in VIEWS:
            states = {}
            for stage in STAGES:
                witnesses = []
                for alias in dict.fromkeys(aliases[:1] if view == "primary" else aliases):
                    key = _alias_key(alias, numeric)
                    if key is None or key == "":
                        continue
                    reasons = by_alias[alias]["ambiguity_reasons"]
                    for row, text, numbers, text_hash in prepared[stage]:
                        spans = ((start, end, excluded) for start, end, value, excluded in numbers if value == key) if numeric else (
                            (start, end, []) for start, end in _text_spans(text, key))
                        for start, end, excluded in spans:
                            low, high = max(0, start - 80), min(len(text), end + 80)
                            witnesses.append({**{k: v for k, v in row.items() if k != "text"},
                                "alias": alias, "matched_text": text[start:end],
                                "numeric_value": str(key) if numeric else None,
                                "ambiguity_reasons": reasons, "exclusion_reasons": excluded, "evidence_stage": stage,
                                "start": start, "end": end,
                                "excerpt_start": low, "excerpt": text[low:high],
                                "normalized_text_sha256": text_hash, "normalized_text_length": len(text)})
                states[stage] = _stage_state(witnesses)
            result["views"][view] = {"stages": states, "candidate_diagnostic_patterns": _patterns(states)}
        objects.append(result)
    return objects


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _metrics(rows, view):
    nonempty = [r for r in rows if r["gold_object_count"]]
    total = sum(r["gold_object_count"] for r in rows)
    result = {"query_count": len(rows), "total_gold_objects": total,
        "nonempty_gold_queries": len(nonempty), "excluded_empty_gold_queries": len(rows) - len(nonempty), "stages": {}}
    for stage in STAGES:
        counts = [sum(o["views"][view]["stages"][stage]["covered"] for o in r["objects"]) for r in nonempty]
        ambiguous = [o["views"][view]["stages"][stage] for r in rows for o in r["objects"]]
        result["stages"][stage] = {"covered_gold_objects": sum(counts), "total_gold_objects": total,
            "micro_mention_coverage": _ratio(sum(counts), total),
            "macro_mention_coverage": _ratio(sum(n / r["gold_object_count"] for n, r in zip(counts, nonempty)), len(nonempty)),
            "queries_with_any_coverage": sum(n > 0 for n in counts),
            "queries_with_complete_coverage": sum(n == r["gold_object_count"] for n, r in zip(counts, nonempty)),
            "objects_with_ambiguous_observations": sum(s["ambiguous_observation"] for s in ambiguous),
            "ambiguous_only_objects": sum(s["ambiguous_observation"] and not s["covered"] for s in ambiguous),
            "ambiguous_witness_count": sum(bool(w["ambiguity_reasons"]) for s in ambiguous for w in s["witnesses"]),
            "objects_with_excluded_observations": sum(s["excluded_observation"] for s in ambiguous),
            "excluded_only_objects": sum(s["excluded_observation"] and not s["covered"] for s in ambiguous),
            "excluded_witness_count": sum(bool(w["exclusion_reasons"]) for s in ambiguous for w in s["witnesses"])}
    result["transitions"] = {}
    for before, after in zip(STAGES, STAGES[1:]):
        counts = Counter((o["views"][view]["stages"][before]["covered"],
                          o["views"][view]["stages"][after]["covered"]) for r in rows for o in r["objects"])
        result["transitions"][before + "_to_" + after] = {
            "matched_to_matched": counts[True, True], "matched_to_unmatched": counts[True, False],
            "unmatched_to_matched": counts[False, True], "unmatched_to_unmatched": counts[False, False],
            "conditional_retention": _ratio(counts[True, True], counts[True, True] + counts[True, False])}
    result["patterns"] = dict(sorted(Counter(p for r in rows for o in r["objects"]
        for p in o["views"][view]["candidate_diagnostic_patterns"]).items()))
    return result


def summarize(rows):
    return {"schema_version": VERSION, "metric_role": "lexical_mentions_not_semantic_support_or_official_scores",
        "overall": {v: _metrics(rows, v) for v in VIEWS},
        "per_relation": {rel: {v: _metrics([r for r in rows if r["Relation"] == rel], v) for v in VIEWS}
                         for rel in sorted({r["Relation"] for r in rows})}}


def _gold(path, expected):
    if not bm25._hash(expected):
        raise CoverageError("Expected training SHA256 must contain 64 lowercase hex characters")
    path = Path(path)
    if path.name != "train.jsonl" or path.resolve().name != "train.jsonl":
        raise CoverageError("Only an explicitly pinned train.jsonl is supported, never val/test labels")
    data = path.read_bytes()
    if corpus._sha256(data) != expected:
        raise CoverageError("Training dataset SHA256 mismatch")
    rows, seen, normalized = {}, set(), set()
    for line, row in enumerate(bm25._rows(data, str(path)), 1):
        _validate_record(row, f"{path}:{line}")
        for text in (row["SubjectEntity"], row["Relation"], *(a for group in row["ObjectEntities"] for a in group)):
            corpus._string(text, "gold string", f"{path}:{line}")
        key = row["SubjectEntity"], row["Relation"]
        nkey = normalize(key[0]), key[1]
        if key in seen or nkey in normalized:
            raise CoverageError(f"{path}:{line}: duplicate/ambiguous gold subject-relation identity")
        seen.add(key)
        normalized.add(nkey)
        if key[1] not in bm25.QUERIES:
            raise CoverageError(f"{path}:{line}: unsupported LM-KBC relation")
        rows[key] = row
    if not rows:
        raise CoverageError("Training dataset is empty")
    return rows, data


def _evidence(pool, hits, documents, metadata):
    raw_ids = [doc_id for doc_id, doc in documents.items()
        if metadata[doc_id]["page_id"] in pool.availability["candidate_page_ids"]]
    raw = []
    for doc_id in raw_ids:
        doc = documents[doc_id]
        raw.append({"doc_id": doc_id, "text": doc.text, "article_title": doc.title,
            "source_url": doc.source_url, "revision_id": doc.revision_id,
            "revision_timestamp": metadata[doc_id]["revision_timestamp"],
            "retrieved_at": doc.retrieved_at, "language": doc.language,
            "license": metadata[doc_id]["license"],
            "attribution_history_url": metadata[doc_id]["attribution_history_url"],
            "content_sha256": doc.content_sha256, "page_id": metadata[doc_id]["page_id"],
            "source_spans": [{"start": 0, "end": len(doc.text)}], "alignment": "whole_original_document"})
    return {"raw": raw, "processed": list(pool.passages), "retrieved": hits}


def _pilot_counts():
    return dict(training_records=477, queries=18, gold_objects=297, gold_aliases=3762,
        empty_gold=5, documents=82, passages=2430, retrieved=17, hits=85, unresolved=1,
        queries_per_relation={r: 3 for r in sorted(bm25.QUERIES)})


def _verify_pilot(rows, gold, pools, retrieval, corpus_count, passage_count, retrieval_hash):
    actual = {"training_records": len(gold), "queries": len(rows), "gold_objects": sum(r["gold_object_count"] for r in rows),
        "gold_aliases": sum(len(o["aliases"]) for r in rows for o in r["objects"]),
        "empty_gold": sum(r["gold_object_count"] == 0 for r in rows), "documents": corpus_count,
        "passages": passage_count, "retrieved": sum(r["status"] == "retrieved" for r in retrieval),
        "hits": sum(len(r["hits"]) for r in retrieval),
        "unresolved": sum(p.availability["status"] == "unresolved_discovery" for p in pools),
        "queries_per_relation": dict(sorted(Counter(r["Relation"] for r in rows).items()))}
    expected = _pilot_counts()
    if actual != expected or retrieval_hash != PILOT_RETRIEVAL_SHA256:
        raise CoverageError(f"Pilot verification mismatch: observed {actual}; retrieval SHA256 {retrieval_hash}")
    return actual


def _report(summary):
    lines = ["# Offline evidence mention coverage", "", "Post-hoc training-label diagnostic; no semantic support or official benchmark score is established.", "",
        "Ambiguous aliases are excluded from covered counts and retained as flagged witnesses.", "",
        "| View | Stage | Objects | Micro mention coverage | Macro mention coverage |", "|---|---|---:|---:|---:|"]
    for view in VIEWS:
        for stage, metrics in summary["overall"][view]["stages"].items():
            lines.append(f"| {view} | {stage} | {metrics['covered_gold_objects']}/{metrics['total_gold_objects']} | "
                f"{metrics['micro_mention_coverage']} | {metrics['macro_mention_coverage']} |")
    lines += ["", "## Relation-level mention coverage", "",
        "| Relation | View | Stage | Covered/total objects | Micro | Macro |", "|---|---|---|---:|---:|---:|"]
    for relation, views in summary["per_relation"].items():
        for view, metrics in views.items():
            for stage in STAGES:
                m = metrics["stages"][stage]
                lines.append(f"| {relation} | {view} | {stage} | {m['covered_gold_objects']}/{m['total_gold_objects']} | "
                    f"{m['micro_mention_coverage']} | {m['macro_mention_coverage']} |")
    for view in VIEWS:
        metrics = summary["overall"][view]
        lines += ["", f"{view}: {metrics['excluded_empty_gold_queries']} empty-gold queries excluded from positive-object denominators.",
            f"Candidate diagnostic patterns (overlapping, not proven causes): {metrics['patterns']}.",
            f"Stage transitions and conditional retention: {metrics['transitions']}."]
    lines += ["", "See summary.json for per-relation metrics, transitions and empty-gold denominators; queries.jsonl retains every witness, ambiguity and preprocessing event.",
        "", "Candidate explanations: raw-only mentions may reflect representation/cleaning differences; pool-only mentions may reflect ranking limits. Absence is not proof of source incompleteness or a negative fact.",
        "Numeric equality does not establish units, entity identity or relation support. Raw wikitext can contain metadata, references and unsupported templates.", ""]
    return "\n".join(lines).encode("utf-8")


def diagnose(*, train_path, retrieval_path, output_dir, assembly_dir, discovery_path, discovery_cache_dir,
             store_dir=None, revision_cache_dir=None, expected_train_sha256=TRAIN_SHA256, verify_pilot=False):
    """Read validated archives, align exact training identities, publish diagnostics last."""
    output = Path(output_dir)
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise CoverageError("Output directory must be new and its parent must exist")
    store = Path(store_dir) if store_dir is not None else Path(assembly_dir).parent / "wikipedia_articles"
    cache = Path(revision_cache_dir) if revision_cache_dir is not None else store / "cache"
    protected = [Path(assembly_dir), Path(discovery_cache_dir), Path(train_path).parent, store, cache]
    if any(output.resolve().is_relative_to(p.resolve()) for p in protected):
        raise CoverageError("Diagnostic outputs must be separate from source artifacts and training data")
    gold, gold_data = _gold(train_path, expected_train_sha256)
    options = dict(assembly_dir=assembly_dir, discovery_path=discovery_path, discovery_cache_dir=discovery_cache_dir,
        store_dir=store_dir, revision_cache_dir=revision_cache_dir)
    retrieval, manifest = rag_retrieval.load_retrieval(retrieval_path, **options)
    pools, upstream = rag_retrieval.load_evidence_pools(**options)
    if upstream != manifest["inputs"]:
        raise CoverageError("Upstream artifacts changed between retrieval and pool validation")
    root = Path(assembly_dir)
    source_bytes = {name: corpus._input_bytes(root / name) for name in ("corpus.jsonl", "corpus.jsonl.collection.json", "passages.jsonl.diagnostics.jsonl")}
    for name, data in source_bytes.items():
        if corpus._sha256(data) != upstream["files"]["assembly/" + name]["sha256"]:
            raise CoverageError("Assembly changed while reading diagnostic sources")
    documents = {d.doc_id: d for d in corpus._documents(source_bytes["corpus.jsonl"], "validated assembly", allow_duplicate_content=True)}
    metadata = {r["doc_id"]: r for r in _json_object(source_bytes["corpus.jsonl.collection.json"], "collection report")["records"]}
    diagnostics = {r["doc_id"]: r for r in bm25._rows(source_bytes["passages.jsonl.diagnostics.jsonl"], "diagnostics")}
    rows, identities = [], set()
    if len(pools) != len(retrieval):
        raise CoverageError("Incomplete retrieval coverage")
    for pool, record in zip(pools, retrieval, strict=True):
        query = pool.query_provenance
        key = query["subject"], query["relation_id"]
        if query["relation_namespace"] != rag_query.LM_KBC_2026_NAMESPACE or key not in gold or key in identities:
            raise CoverageError(f"Query {pool.input_index}: no unique exact LM-KBC training identity alignment")
        identities.add(key)
        if (record["input_index"] != pool.input_index or record["evidence_pool_sha256"] != pool.evidence_pool_sha256
                or record["query_provenance"] != query):
            raise CoverageError("Retrieval identity/pool provenance mismatch")
        evidence = _evidence(pool, record["hits"], documents, metadata)
        objects = match_objects(gold[key]["ObjectEntities"], key[1], evidence)
        row = {"schema_version": VERSION, "input_index": pool.input_index, "SubjectEntity": key[0], "Relation": key[1],
            "query_provenance": query, "discovery_status": pool.availability["status"], "retrieval_status": record["status"],
            "availability": pool.availability, "evidence_pool_sha256": pool.evidence_pool_sha256,
            "raw_document_ids": [r["doc_id"] for r in evidence["raw"]], "gold_object_count": len(objects), "objects": objects,
            "preprocessing_diagnostics": [diagnostics[r["doc_id"]] for r in evidence["raw"]]}
        row["mention_coverage"] = {v: _metrics([row], v) for v in VIEWS}
        rows.append(row)
    retrieval_data = Path(retrieval_path).read_bytes()
    if corpus._sha256(retrieval_data) != manifest["output"]["sha256"]:
        raise CoverageError("Retrieval changed during diagnostics")
    pilot = None
    if verify_pilot:
        if expected_train_sha256 != TRAIN_SHA256:
            raise CoverageError("Pilot verification requires the established production training SHA256")
        pilot = _verify_pilot(rows, gold, pools, retrieval, len(documents),
            len(bm25._rows(corpus._input_bytes(root / "passages.jsonl"), "passages")),
            corpus._sha256(retrieval_data))
    summary = summarize(rows)
    data = {"queries.jsonl": b"".join(corpus._json_bytes(r) for r in rows),
        "summary.json": corpus._json_bytes(summary), "report.md": _report(summary)}
    completed = {"schema_version": VERSION, "status": "complete", "artifact_role": "gold_aware_offline_diagnostics_only",
        "matching_policy": POLICY, "unicode_version": unicodedata.unidata_version, "python_version": sys.version.split()[0],
        "implementation_sha256": {Path(__file__).name: corpus._sha256(Path(__file__).read_bytes())},
        "inputs": {"train_sha256": corpus._sha256(gold_data), "retrieval": manifest["output"],
            "retrieval_manifest_sha256": corpus._sha256(Path(str(retrieval_path) + ".manifest.json").read_bytes()), "upstream": upstream},
        "query_count": len(rows), "pilot_verification": pilot,
        "outputs": {name: {"sha256": corpus._sha256(content), "bytes": len(content)} for name, content in data.items()}}
    # Revalidate archives before publishing any gold-bearing output.
    checked, checked_manifest = rag_retrieval.load_retrieval(retrieval_path, **options)
    if checked != retrieval or checked_manifest != manifest or Path(train_path).read_bytes() != gold_data:
        raise CoverageError("Inputs changed before diagnostic publication")
    _validate_manifest(completed)
    _validate_records(rows, completed)
    output.mkdir()
    for name, content in data.items():
        corpus._publish(output / name, content)
    corpus._publish(output / "manifest.json", corpus._json_bytes(completed))
    return completed


def _require(condition, message):
    if not condition:
        raise CoverageError(message)


def _keys(value, fields, name):
    _require(isinstance(value, dict) and set(value) == set(fields), f"Invalid {name} fields")


def _integer(value, name, minimum=0):
    _require(type(value) is int and value >= minimum, f"Invalid integer {name}")


def _hash(value, name):
    _require(bm25._hash(value), f"Invalid SHA256 {name}")


def _same(value, expected, name):
    # Canonical equality also distinguishes bool/int and int/float JSON scalars.
    _require(corpus._json_bytes(value) == corpus._json_bytes(expected), f"Inconsistent {name}")


def _fingerprint(value, name):
    _keys(value, ("sha256", "bytes"), name)
    _hash(value["sha256"], name)
    _integer(value["bytes"], name + " bytes")


def _identities(value, name, *, pages=False):
    _require(isinstance(value, list), f"Invalid {name}")
    for identity in value:
        if pages:
            _integer(identity, name, 1)
        else:
            _require(isinstance(identity, str) and identity.startswith("doc-"), f"Invalid {name}")
            _hash(identity[4:], name)
    _require(len(value) == len(set(value)), f"Duplicate {name}")


def _validate_manifest(manifest):
    _keys(manifest, ("schema_version", "status", "artifact_role", "matching_policy", "unicode_version",
        "python_version", "implementation_sha256", "inputs", "query_count", "pilot_verification", "outputs"), "manifest")
    _same({k: manifest[k] for k in ("schema_version", "status", "artifact_role", "matching_policy", "unicode_version")},
        {"schema_version": VERSION, "status": "complete", "artifact_role": "gold_aware_offline_diagnostics_only",
         "matching_policy": POLICY, "unicode_version": unicodedata.unidata_version}, "manifest policy/version")
    _require(isinstance(manifest["python_version"], str) and re.fullmatch(r"\d+\.\d+\.\d+", manifest["python_version"]), "Invalid Python version")
    _keys(manifest["implementation_sha256"], (Path(__file__).name,), "implementation fingerprints")
    _hash(manifest["implementation_sha256"][Path(__file__).name], "implementation")
    _integer(manifest["query_count"], "query_count")
    _keys(manifest["outputs"], FILES, "outputs")
    for name in FILES:
        _fingerprint(manifest["outputs"][name], name)
    inputs = manifest["inputs"]
    _keys(inputs, ("train_sha256", "retrieval", "retrieval_manifest_sha256", "upstream"), "inputs")
    _hash(inputs["train_sha256"], "training input")
    _hash(inputs["retrieval_manifest_sha256"], "retrieval manifest input")
    _fingerprint(inputs["retrieval"], "retrieval input")
    upstream = inputs["upstream"]
    _keys(upstream, ("files", "assembly_policy", "historical_cutoff", "discovery_policy", "search_index_scope"), "upstream")
    files = {"assembly/" + name for name in (*rag_retrieval.assembly.OUTPUT_FILES, "manifest.json")}
    files.update({"discovery/records", "discovery/articles", "discovery/manifest"})
    _keys(upstream["files"], files, "upstream files")
    for name, value in upstream["files"].items():
        _fingerprint(value, name)
    _require(upstream["assembly_policy"] == rag_retrieval.assembly.VERSION, "Unsupported assembly policy")
    _require(upstream["discovery_policy"] in (rag_retrieval.discovery.POLICY_VERSION,
        rag_retrieval.assembly.discovery_v2.POLICY_VERSION), "Unsupported discovery policy")
    _require(upstream["search_index_scope"] == rag_retrieval.discovery.SEARCH_SCOPE, "Invalid search index scope")
    _timestamp(upstream["historical_cutoff"])


def _availability(row):
    value = row["availability"]
    _keys(value, ("input_index", "query_record_sha256", "status", "candidate_page_ids", "available_article_ids",
        "unavailable_article_ids", "eligible_document_ids", "eligible_passage_count", "article_outcomes"), "availability")
    _integer(value["input_index"], "availability input_index", 1)
    _require(value["input_index"] == row["input_index"], "Availability index mismatch")
    _hash(value["query_record_sha256"], "query record")
    for field in ("candidate_page_ids", "available_article_ids", "unavailable_article_ids"):
        _identities(value[field], field, pages=True)
    _identities(value["eligible_document_ids"], "eligible documents")
    _integer(value["eligible_passage_count"], "eligible_passage_count")
    outcomes = value["article_outcomes"]
    _require(isinstance(outcomes, list), "Invalid article outcomes")
    for outcome in outcomes:
        _keys(outcome, ("page_id", "outcome", "reason"), "article outcome")
        _integer(outcome["page_id"], "page_id", 1)
        _require(isinstance(outcome["outcome"], str) and outcome["outcome"] in
            {"usable", "zero_passages", "unavailable", "excluded"}, "Invalid article outcome")
        if outcome["outcome"] == "usable":
            _require(outcome["reason"] is None, "Usable article has a failure reason")
        else:
            corpus._string(outcome["reason"], "reason", "article outcome")
    _require([o["page_id"] for o in outcomes] == value["candidate_page_ids"], "Article outcome coverage mismatch")
    available = [o["page_id"] for o in outcomes if o["outcome"] == "usable"]
    _same(value["available_article_ids"], available, "available articles")
    _same(value["unavailable_article_ids"], [i for i in value["candidate_page_ids"] if i not in available], "unavailable articles")
    _require(len(value["eligible_document_ids"]) == len(available), "Eligible document count mismatch")
    _require(set(value["eligible_document_ids"]) <= set(row["raw_document_ids"]), "Eligible documents outside raw sources")
    _require(len(row["raw_document_ids"]) == sum(o["outcome"] in {"usable", "zero_passages"} for o in outcomes), "Raw document coverage mismatch")
    status = ("unresolved_discovery" if not outcomes else "resolved_no_usable_evidence" if not available
              else "partial_candidate_availability" if value["unavailable_article_ids"] else "full_candidate_availability")
    _require(value["status"] == row["discovery_status"] == status, "Discovery status mismatch")
    possible = (("unresolved_discovery",) if not outcomes else ("no_usable_evidence",) if not available else ("retrieved", "no_hits"))
    _require(row["retrieval_status"] in possible, "Retrieval status contradicts evidence availability")
    _require(bool(available) == bool(value["eligible_passage_count"]), "Eligible passage count contradicts article outcomes")


_SOURCE = {"doc_id", "article_title", "source_url", "revision_id", "revision_timestamp", "retrieved_at", "language"}
_PASSAGE = _SOURCE | {"section_index", "word_start", "word_end", "configuration", "passage_id",
    "content_sha256", "section_path", "heading_level", "source_spans", "alignment"}
_RAW = _SOURCE | {"license", "attribution_history_url", "content_sha256", "page_id", "source_spans", "alignment"}
_HIT = _PASSAGE | {"page_id", "license", "attribution_history_url", "parent_content_sha256", "rank", "score", "source"}
_MATCH = {"alias", "matched_text", "numeric_value", "ambiguity_reasons", "exclusion_reasons", "evidence_stage",
    "start", "end", "excerpt_start", "excerpt", "normalized_text_sha256", "normalized_text_length"}


def _span(value, *, lines):
    _keys(value, ("start", "end", "start_line", "end_line") if lines else ("start", "end"), "source span")
    for field in value:
        _integer(value[field], field, 1 if field.endswith("line") else 0)
    _require(value["end"] >= value["start"], "Invalid source span interval")
    if lines:
        _require(value["end_line"] >= value["start_line"], "Invalid source line interval")


def _normalized_excerpt(text, *, left_complete, right_complete):
    """Check observable normalization, allowing clipped canonical edge clusters."""
    _require(text.casefold() == text and not any(c.isspace() and c != " " for c in text)
        and "  " not in text, "Excerpt contradicts case/whitespace normalization")
    _require(not left_complete or not text.startswith(" "), "Unexpected leading source whitespace")
    _require(not right_complete or not text.endswith(" "), "Unexpected trailing source whitespace")

    def normalized_fragment(value):
        if not value.strip(" "):
            return value
        return (" " if value.startswith(" ") else "") + normalize(value) + (" " if value.endswith(" ") else "")

    expected = normalized_fragment(text)
    _require(unicodedata.normalize("NFD", text) == unicodedata.normalize("NFD", expected),
             "Excerpt contradicts compatibility normalization")
    # Casefolding can expose decomposed clusters. A cut through one such cluster
    # need not itself be a fixed point of NFKC+casefold (e.g. part of Greek iota
    # with dialytika/tonos). Only the two potentially cut clusters are exempt.
    starters = [i for i, char in enumerate(text) if not unicodedata.combining(char)]
    low = 0 if left_complete else next((i for i in starters if i > 0), len(text))
    high = len(text) if right_complete else (starters[-1] if starters else 0)
    core = text[low:high]
    _require(core == normalized_fragment(core), "Excerpt contradicts internal normalization")


def _check_overlaps(excerpts):
    """Compare each interval with the prior furthest-reaching interval, not all pairs."""
    for intervals in excerpts.values():
        frontier_start, frontier_end, frontier_text = 0, 0, ""
        for start, text in sorted(intervals):
            end = start + len(text)
            if start < frontier_end:
                overlap = min(frontier_end, end) - start
                _require(text[:overlap] == frontier_text[start - frontier_start:start - frontier_start + overlap],
                         "Contradictory overlapping normalized excerpts")
            if end > frontier_end:
                frontier_start, frontier_end, frontier_text = start, end, text


def _witness(w, stage, alias, row, cutoff, documents, passages, ranks, excerpts):
    """Check locally available provenance/offsets, not unseen original source bytes."""
    fields = _RAW if stage == "raw" else _HIT if stage == "retrieved" else _PASSAGE
    _keys(w, fields | _MATCH, "witness")
    _require(w["evidence_stage"] == stage and w["alias"] == alias["alias"], "Witness stage/alias mismatch")
    _require(w["doc_id"] in row["raw_document_ids"], "Witness outside query raw sources")
    if stage != "raw":
        _require(w["doc_id"] in row["availability"]["eligible_document_ids"], "Witness outside eligible pool")
    for field in ("article_title", "source_url", "revision_id", "language", "matched_text", "excerpt"):
        corpus._string(w[field], field, "witness")
    _require(w["language"] == "en" and re.fullmatch(r"[1-9][0-9]*", w["revision_id"]), "Invalid historical Wikipedia identity")
    _require(w["source_url"] == f"https://en.wikipedia.org/w/index.php?oldid={w['revision_id']}", "Witness revision URL mismatch")
    _require(_timestamp(w["revision_timestamp"]) <= cutoff, "Witness revision exceeds cutoff")
    _timestamp(w["retrieved_at"])
    _hash(w["content_sha256"], "witness content")
    _hash(w["normalized_text_sha256"], "normalized witness text")
    source = {key: w[key] for key in _SOURCE}
    recorded = documents.setdefault(w["doc_id"], {})
    for key, value in source.items():
        if key in recorded:
            _same(value, recorded[key], "document/revision provenance")
        recorded[key] = value
    _require(isinstance(w["source_spans"], list) and w["source_spans"], "Missing source spans")
    for span in w["source_spans"]:
        _span(span, lines=stage != "raw")
    if stage == "raw":
        _require(len(w["source_spans"]) == 1 and w["source_spans"][0]["start"] == 0
            and w["source_spans"][0]["end"] > 0 and w["alignment"] == "whole_original_document", "Invalid raw source alignment")
        source.update(raw_length=w["source_spans"][0]["end"], raw_normalized_sha256=w["normalized_text_sha256"],
                      raw_normalized_length=w["normalized_text_length"])
    else:
        for field in ("section_index", "word_start", "word_end", "heading_level"):
            _integer(w[field], field)
        _require(w["word_end"] > w["word_start"] and w["heading_level"] <= 6, "Invalid passage window/heading")
        _require(isinstance(w["section_path"], list), "Invalid section path")
        for heading in w["section_path"]:
            corpus._string(heading, "heading", "witness")
        config = w["configuration"]
        _keys(config, ("version", "parser", "chunk_words", "overlap_words"), "passage configuration")
        expected = rag_retrieval.assembly.preprocessing._configuration(config["chunk_words"], config["overlap_words"],
            preprocessing_version=config["version"])
        _same(config, expected, "passage configuration")
        _require(w["word_end"] - w["word_start"] <= config["chunk_words"]
            and w["word_start"] % (config["chunk_words"] - config["overlap_words"]) == 0, "Invalid passage chunk window")
        identity = {key: w[key] for key in ("doc_id", "section_index", "word_start", "word_end", "configuration", "content_sha256")}
        _require(w["passage_id"] == "passage-" + corpus._sha256(corpus._json_bytes(identity)), "Passage identity mismatch")
        _require(w["alignment"] == "enclosing_top_level_nodes_not_exact_cleaned_spans", "Invalid passage alignment")
        passage = {key: w[key] for key in _PASSAGE | {"normalized_text_sha256", "normalized_text_length"}}
        if w["passage_id"] in passages:
            _same(passage, passages[w["passage_id"]], "passage provenance")
        passages[w["passage_id"]] = passage
    if stage != "processed":
        _integer(w["page_id"], "page_id", 1)
        _require(w["page_id"] in row["availability"]["candidate_page_ids"], "Witness page outside query selection")
        if stage == "retrieved":
            _require(w["source"] == "encyclopedia" and row["retrieval_status"] == "retrieved", "Invalid retrieved source/status")
            _integer(w["rank"], "rank", 1)
            _require(w["rank"] <= row["availability"]["eligible_passage_count"], "Rank exceeds eligible passage count")
            _require(type(w["score"]) in (int, float) and math.isfinite(w["score"]) and w["score"] > 0, "Invalid retrieval score")
            ranked = w["passage_id"], w["score"]
            if w["rank"] in ranks:
                _same(ranked, ranks[w["rank"]], "retrieval rank")
            ranks[w["rank"]] = ranked
            doc_pairs = dict(zip(row["availability"]["eligible_document_ids"], row["availability"]["available_article_ids"], strict=True))
            _require(doc_pairs[w["doc_id"]] == w["page_id"], "Retrieved page/document mismatch")
        rights = w["license"]
        _require(isinstance(rights, dict), "Invalid license")
        for field in ("text", "url"):
            corpus._string(rights.get(field), "license " + field, "witness")
        _require(w["attribution_history_url"] == "https://en.wikipedia.org/w/index.php?title="
            + quote(w["article_title"], safe="") + "&action=history", "Invalid attribution URL")
        parent_hash = w["content_sha256"] if stage == "raw" else w["parent_content_sha256"]
        _hash(parent_hash, "parent content")
        identity = {"source": "encyclopedia", "source_url": w["source_url"], "language": w["language"],
            "revision_id": w["revision_id"], "content_sha256": parent_hash}
        _require(w["doc_id"] == "doc-" + corpus._sha256(corpus._json_bytes(identity)), "Parent document identity mismatch")
        source.update(page_id=w["page_id"], license=rights, attribution_history_url=w["attribution_history_url"],
            parent_content_sha256=parent_hash)
    for key, value in source.items():
        if key in recorded:
            _same(value, recorded[key], "document/source attribution")
        recorded[key] = value
    for field in ("start", "end", "excerpt_start", "normalized_text_length"):
        _integer(w[field], field)
    _require(w["end"] - w["start"] == len(w["matched_text"]) and w["end"] > w["start"], "Invalid match offsets")
    _require(w["excerpt_start"] == max(0, w["start"] - 80), "Invalid context start")
    low, high = w["start"] - w["excerpt_start"], w["end"] - w["excerpt_start"]
    length = w["normalized_text_length"]
    _require(length >= w["end"] and len(w["excerpt"]) == min(length, w["end"] + 80) - w["excerpt_start"]
        and w["excerpt"][low:high] == w["matched_text"], "Invalid bounded match context")
    left_complete = w["excerpt_start"] == 0
    right_complete = w["excerpt_start"] + len(w["excerpt"]) == length
    _normalized_excerpt(w["excerpt"], left_complete=left_complete, right_complete=right_complete)
    if left_complete and right_complete:
        _require(corpus._sha256(w["excerpt"].encode("utf-8")) == w["normalized_text_sha256"], "Complete normalized text hash mismatch")
    key = ("raw", w["doc_id"]) if stage == "raw" else ("passage", w["passage_id"])
    excerpts.setdefault(key, set()).add((w["excerpt_start"], w["excerpt"]))
    _same(w["ambiguity_reasons"], alias["ambiguity_reasons"], "alias ambiguity")
    _require(isinstance(w["exclusion_reasons"], list) and all(isinstance(x, str) for x in w["exclusion_reasons"])
        and w["exclusion_reasons"] == sorted(set(w["exclusion_reasons"]))
        and set(w["exclusion_reasons"]) <= EXCLUSIONS, "Invalid numeric exclusion reasons")
    if row["Relation"] in NUMERIC_RELATIONS:
        _require(alias["numeric_value"] is not None and w["numeric_value"] == alias["numeric_value"]
            and number(w["matched_text"]) == Decimal(alias["numeric_value"]), "Numeric witness value mismatch")
        local = [value for start, end, value, reasons in _numeric_observations(w["excerpt"])
                 if start == low and end == high]
        _require(len(local) == 1 and local[0] == Decimal(alias["numeric_value"]), "Numeric token contradicts visible context")
        required, possible = _numeric_reason_bounds(w["excerpt"], low, high,
            left_complete=left_complete, right_complete=right_complete)
        _require(required <= set(w["exclusion_reasons"]) <= possible, "Numeric witness contradicts visible context")
    else:
        _require(w["numeric_value"] is None and not w["exclusion_reasons"]
            and w["matched_text"] == alias["normalized_alias"], "Textual witness value mismatch")
        _require((low, high) in _text_spans(w["excerpt"], alias["normalized_alias"]), "Text witness contradicts visible boundaries")


def _validate_records(rows, manifest):
    _require(len(rows) == manifest["query_count"], "Diagnostic query count mismatch")
    seen, documents, passages, excerpts = set(), {}, {}, {}
    cutoff = _timestamp(manifest["inputs"]["upstream"]["historical_cutoff"])
    for index, row in enumerate(rows, 1):
        _keys(row, ("schema_version", "input_index", "SubjectEntity", "Relation", "query_provenance", "discovery_status",
            "retrieval_status", "availability", "evidence_pool_sha256", "raw_document_ids", "gold_object_count",
            "objects", "preprocessing_diagnostics", "mention_coverage"), "query record")
        _integer(row["input_index"], "input_index", 1)
        _require(row["input_index"] == index and row["schema_version"] == VERSION, "Diagnostic query order/version mismatch")
        query = row["query_provenance"]
        _require(isinstance(query, dict), "Invalid query provenance")
        expected = rag_query.build_query({key: query.get(key) for key in
            ("subject", "relation_id", "relation_namespace", "relation_description")})
        _same(query, expected, "query provenance")
        _require(query["subject"] == row["SubjectEntity"] and query["relation_id"] == row["Relation"]
            and query["relation_namespace"] == rag_query.LM_KBC_2026_NAMESPACE and row["Relation"] in bm25.QUERIES,
            "Query identity/namespace mismatch")
        identity = normalize(row["SubjectEntity"]), row["Relation"]
        _require(identity not in seen, "Duplicate diagnostic query identity")
        seen.add(identity)
        _hash(row["evidence_pool_sha256"], "evidence pool")
        _identities(row["raw_document_ids"], "raw documents")
        _require(row["raw_document_ids"] == sorted(row["raw_document_ids"]), "Noncanonical raw document order")
        _availability(row)
        objects = row["objects"]
        _require(isinstance(objects, list), "Invalid gold objects")
        _integer(row["gold_object_count"], "gold_object_count")
        _require(row["gold_object_count"] == len(objects), "Gold object count mismatch")
        for ordinal, obj in enumerate(objects, 1):
            _keys(obj, ("object_index", "primary_label_proxy", "aliases", "views", "alias_inventory"), "gold object")
            _integer(obj["object_index"], "object_index", 1)
            _require(obj["object_index"] == ordinal, "Gold object order mismatch")
        groups = [obj["aliases"] for obj in objects]
        _validate_record({"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"], "ObjectEntities": groups}, "diagnostic gold")
        for group in groups:
            for alias in group:
                corpus._string(alias, "alias", "diagnostic gold")
        inventories = _inventories(groups, row["Relation"] in NUMERIC_RELATIONS)
        ranks = {}
        for obj, inventory in zip(objects, inventories, strict=True):
            _require(obj["primary_label_proxy"] == obj["aliases"][0], "Primary-label proxy mismatch")
            _same(obj["alias_inventory"], inventory, "alias inventory")
            _keys(obj["views"], VIEWS, "matching views")
            for view in VIEWS:
                data = obj["views"][view]
                _keys(data, ("stages", "candidate_diagnostic_patterns"), "matching view")
                _keys(data["stages"], STAGES, "evidence stages")
                allowed = inventory[:1] if view == "primary" else inventory
                by_alias = {item["alias"]: item for item in allowed}
                for stage in STAGES:
                    state = data["stages"][stage]
                    _keys(state, ("covered", "ambiguous_observation", "excluded_observation", "witnesses"), "coverage state")
                    _require(all(type(state[key]) is bool for key in ("covered", "ambiguous_observation", "excluded_observation")), "Coverage flags must be Boolean")
                    _require(isinstance(state["witnesses"], list), "Invalid witnesses")
                    order, signatures = [], set()
                    for w in state["witnesses"]:
                        _require(isinstance(w, dict) and isinstance(w.get("alias"), str) and w["alias"] in by_alias, "Witness alias outside matching view")
                        _witness(w, stage, by_alias[w["alias"]], row, cutoff, documents, passages, ranks, excerpts)
                        source_id = w["doc_id"] if stage == "raw" else w["passage_id"]
                        signature = w["alias"], source_id, w["start"], w["end"]
                        _require(signature not in signatures, "Duplicate witness")
                        signatures.add(signature)
                        order.append((list(by_alias).index(w["alias"]), w["rank"] if stage == "retrieved" else source_id, w["start"], w["end"]))
                    _require(order == sorted(order), "Noncanonical witness order")
                    if stage == "retrieved":
                        processed = {(p["alias"], p["passage_id"], p["start"], p["end"]): p
                                     for p in data["stages"]["processed"]["witnesses"]}
                        for w in state["witnesses"]:
                            counterpart = {k: w[k] for k in _PASSAGE | _MATCH}
                            counterpart["evidence_stage"] = "processed"
                            key = w["alias"], w["passage_id"], w["start"], w["end"]
                            _require(key in processed, "Retrieved witness absent from processed pool observations")
                            _same(processed[key], counterpart, "retrieved/processed witness")
                    _same(state, _stage_state(state["witnesses"]), "coverage flags/witnesses")
                states = data["stages"]
                _require(not states["retrieved"]["covered"] or states["processed"]["covered"], "Retrieved coverage exceeds processed coverage")
                _same(data["candidate_diagnostic_patterns"], _patterns(states), "diagnostic patterns")
            for stage in STAGES:
                _require(not obj["views"]["primary"]["stages"][stage]["covered"]
                    or obj["views"]["aliases"]["stages"][stage]["covered"], "Primary coverage exceeds alias-expanded coverage")
        diagnostics = row["preprocessing_diagnostics"]
        _require(isinstance(diagnostics, list) and all(isinstance(d, dict) for d in diagnostics), "Invalid preprocessing diagnostics")
        _require([d.get("doc_id") for d in diagnostics] == row["raw_document_ids"], "Diagnostic source coverage mismatch")
        for d in diagnostics:
            _require(isinstance(d.get("events"), list) and isinstance(d.get("sections"), list), "Invalid preprocessing event/section records")
            for passage in passages.values():
                if passage["doc_id"] == d["doc_id"]:
                    _require(passage["section_index"] < len(d["sections"]), "Witness section outside diagnostics")
                    section = d["sections"][passage["section_index"]]
                    _require(isinstance(section, dict) and section.get("section_path") == passage["section_path"]
                        and type(section.get("heading_level")) is int and section["heading_level"] == passage["heading_level"],
                        "Witness section contradicts diagnostics")
        ordered = [ranks[k] for k in sorted(ranks)]
        _require(len({p for p, score in ordered}) == len(ordered)
            and ordered == sorted(ordered, key=lambda pair: (-pair[1], pair[0])), "Inconsistent retrieval rank/score ordering")
        _same(row["mention_coverage"], {v: _metrics([row], v) for v in VIEWS}, "per-query metrics")
    _check_overlaps(excerpts)
    for passage in passages.values():
        length = documents[passage["doc_id"]].get("raw_length")
        if length is not None:
            _require(all(span["end"] <= length for span in passage["source_spans"]), "Passage source span exceeds raw document")
    pilot = manifest["pilot_verification"]
    if pilot is not None:
        _require(isinstance(pilot, dict) and manifest["inputs"]["train_sha256"] == TRAIN_SHA256
            and manifest["inputs"]["retrieval"]["sha256"] == PILOT_RETRIEVAL_SHA256, "Invalid pilot provenance")
        _same(pilot, _pilot_counts(), "established pilot counts")
        observed = {"queries": len(rows),
            "gold_objects": sum(r["gold_object_count"] for r in rows),
            "gold_aliases": sum(len(o["aliases"]) for r in rows for o in r["objects"]),
            "empty_gold": sum(not r["objects"] for r in rows),
            "documents": len({d for r in rows for d in r["raw_document_ids"]}),
            "retrieved": sum(r["retrieval_status"] == "retrieved" for r in rows),
            "unresolved": sum(r["discovery_status"] == "unresolved_discovery" for r in rows),
            "queries_per_relation": dict(sorted(Counter(r["Relation"] for r in rows).items()))}
        _same(observed, {key: pilot[key] for key in observed}, "pilot verification records")


def load_diagnostics(output_dir):
    """Validate hashes and internal consistency; does not reopen upstream archives."""
    root = Path(output_dir)
    manifest = _json_object((root / "manifest.json").read_bytes(), "Diagnostic manifest")
    _validate_manifest(manifest)
    contents = {name: (root / name).read_bytes() for name in FILES}
    for name, data in contents.items():
        if manifest["outputs"][name] != {"sha256": corpus._sha256(data), "bytes": len(data)}:
            raise CoverageError(f"Diagnostic fingerprint mismatch: {name}")
    rows = bm25._rows(contents["queries.jsonl"], "diagnostic queries")
    _validate_records(rows, manifest)
    try:
        summary = summarize(rows)
        if (contents["summary.json"] != corpus._json_bytes(summary) or contents["report.md"] != _report(summary)):
            raise CoverageError("Diagnostic summary differs from query records")
    except (KeyError, TypeError) as error:
        raise CoverageError("Malformed diagnostic query records") from error
    return rows, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "retrieval", "assembly", "discovery", "discovery-cache-dir", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--store-dir", type=Path)
    parser.add_argument("--revision-cache-dir", type=Path)
    parser.add_argument("--expected-train-sha256", default=TRAIN_SHA256)
    parser.add_argument("--verify-pilot", action="store_true")
    args = vars(parser.parse_args(argv))
    for name in ("train", "retrieval", "assembly", "discovery"):
        args[name + ("_dir" if name == "assembly" else "_path")] = args.pop(name)
    try:
        manifest = diagnose(**args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Evidence coverage failed: {error}\n")
    print(f"Completed offline mention diagnostic for {manifest['query_count']} queries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
