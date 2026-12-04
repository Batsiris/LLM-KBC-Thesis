"""Retrospective five-stage validation mentions, never runtime RAG features.

No acquisition, alternative ranking, model loading or answer attribution occurs.
The CLI fixes independently supplied production pins; explicit Profile values
permit small synthetic library tests without weakening the production CLI.
"""

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from . import evidence_corpus as corpus
from . import rag_context as context
from . import rag_corpus_assembly as assembly
from . import rag_evidence_coverage as lexical
from . import rag_object_diagnostics as identities
from . import rag_retrieval as retrieval
from . import wikipedia_preprocess as preprocessing
from .dataset_inspector import _validate_record

parent = identities.parent
VERSION = "rag-validation-coverage-v1"
STAGES = ("historical_raw", "cleaned_sections", "eligible_passages", "frozen_retrieved", "shared_packed")
FILES = ("queries.jsonl", "objects.jsonl", "witnesses.jsonl", "summary.json")
POLICIES = ("string_primary", "string_aliases", "numeric_exact_primary", "numeric_exact_aliases",
            "numeric_tolerance_primary", "numeric_tolerance_aliases")
PACKAGE = Path(__file__).resolve().parent
POLICY = {
    "lexical": lexical.POLICY,
    "raw_body": "exact-disjoint-source-slices-between-top-level-headings-v1",
    "headings": "separate-observations-never-body; literal-passage-text-unchanged",
    "numeric_tolerance": "exact-rational-Decimal-values:abs(m-g)<=abs(g)/20; zero-exact-only",
    "unsupported_string": "no-Unicode-alphanumeric-character",
    "placeholder": "source-block-proven-origin; all-marker-intervals-projected; unresolved-components-retained-v3",
    "upstream": "immutable-inputs; byte-hash-checkpoints-before-after-analysis-before-completion-v1",
    "historical_sources": "stage-specific-source-bindings; one-frozen-discovery-collector-compatibility-v1",
    "denominators": "eligible-includes-ambiguous; verified-empty-included; macro-nonempty-eligible-queries",
    "offsets": "normalized-Unicode-codepoints-half-open; cleaned-to-raw-enclosing-only",
    "limits": {"file_bytes": 1024 ** 3, "inventory_entries": 200000, "numeric_characters": 4096,
               "witnesses": 2000000},
}
PINS = {
    "gold": "ba86b53ac38eb4b23b80391b291e5987ff4bbfe79827596fc09751b1bb0ce2be",
    "validation_identities": "f9ceb496f3e33423088cf8edc7387a47fe22165a915d6a70a295ca85894a3879",
    "identity_manifest": "a1fa7f2edba8aa87507aedc87bc630da0683ec99915dabb2c89b945c40cab5e3",
    "discovery": "9026687940806492424341aba0d1a995a89cf7e075e0d755bfdda5fe07c56a37",
    "discovery_manifest": "d963621d70245814bf631604f38ab6be7cb64788d12c6855832162f113f7d274",
    "corpus": "3f3b09f186c254c59a76bde6370b170a447f49ecc05f6c7a3be13132b053cfa6",
    "corpus_manifest": "dbb42ee639dca3d8d921447fce76cc53dda77e342b553bf43c374696d03ca750",
    "passages": "22321d47c56b780a627f1f2b4577f6ff572381e28d3bcfc364118635ab5a9d63",
    "passage_manifest": "5ce65ddd15a967433aebaaea1ddaaea110590faea95301d6fe789859024c6822",
    "diagnostics": "246a70cd80009be0cd630d2273ab04774fbad9133e7755a74769ac636dac1f9d",
    "assembly_manifest": "b87e27312f7d07fbd78b0cfc85887ec4cd0666f5d960fcb38ad8a80eb92d3e8b",
    "frozen_checksums": "7a1840c30d7892d54dc38505e84a2a28d24bcb3cb56077cf30f03b64bcbee81d",
    "retrieval": "1e277680ef3be16f71157b11002914ba42cd0eb98382426852bd4d4ae2946318",
    "retrieval_manifest": "92902fed6f714b92342361363bb0fbc2529a9488cb16a694d40641425befa4df",
    "contexts": "04a2a9f6ea9bbf9c43992b5b4cad688ad17e6bedf00b223d37a8282745ecabd1",
    "context_manifest": "68c3857d6ab29c6fb07c359919a24954df96626dde8f665d0154890ef4759ea6",
    "context_config": "78c921afc91d745047d8001f1991f618d06b209225ef1dade93a2903fd290e9f",
    "object_archive": "cbaa280c12769b63a36637737e8b982d1a82266c45c340309f45b6a212ce09fc",
}


# One reviewed artifact/dependency binding, not a configurable historical allowlist.
DISCOVERY_COLLECTOR_BINDING = {
    "policy": "frozen-discovery-v2-collector-compatibility-v1",
    "stage": "discovery", "schema_version": "wikipedia-article-discovery-v2",
    "manifest_sha256": "d963621d70245814bf631604f38ab6be7cb64788d12c6855832162f113f7d274",
    "helper": "wikipedia_collect.py", "source_path": "src/llm_kbc/wikipedia_collect.py",
    "recorded_sha256": "9d980c14fefc7d279987a43043a55dce5cb4418117b6009b6abc35e6d27fa872",
    "historical_source_revision": "9d2b8d11ac7ed25b32b72da307a79bd901546bcb",
    "current_source_revision": "f7db866d737a5ec8c96e4512fd274c2fb3f11836",
    "current_reference_sha256": "ad3b0c87bbe7e6ce04f66214ec2298615582dd51a401c516c32bd28196052bac",
    "justification": "Inspected discovery-reachable cache, JSON, timestamp, ID, title and exception behavior unchanged; "
                     "changed revision-availability classifier is not used by discovery.",
    "verification_scope": "This pinned discovery artifact and native offline record/article reconstruction only; "
                          "older revision identifies helper source, not the complete discovery execution commit.",
}


class CoverageError(ValueError):
    """Incomplete, unsupported or contradictory retrospective inputs."""


@dataclass(frozen=True)
class Profile:
    """Production defaults; alternatives are explicit synthetic library fixtures."""

    pins: tuple = tuple(sorted(PINS.items()))
    historical_commit: str = parent.SOURCE_COMMIT
    packing_identity: str = parent.PACKING_ID
    objects_sha256: str = "548c9e715d69be25f1727209143229b1afab9503dcfd7c7bacd5ed9df4aca6ca"
    query_count: int = 475
    inventory_entries: int = 13827


@dataclass(frozen=True)
class Inputs:
    gold: Path
    validation_identities: Path
    identity_manifest: Path
    discovery: Path
    discovery_cache_dir: Path
    assembly_dir: Path
    store_dir: Path
    revision_cache_dir: Path
    frozen_checksums: Path
    retrieval: Path
    contexts: Path
    context_config: Path
    object_archive: Path
    object_checksum: Path
    checksum_root: Path | None = None
    pilot_identities: Path | None = None


def _require(condition, message):
    if not condition:
        raise CoverageError(message)


def _same(actual, expected, message):
    _require(corpus._json_bytes(actual) == corpus._json_bytes(expected), message)


def _guard(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except CoverageError:
        raise
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, UnicodeError,
            OverflowError, RecursionError, EOFError, subprocess.SubprocessError,
            parent.tarfile.TarError, parent.zlib.error) as error:
        raise CoverageError(f"Invalid/incomplete coverage input or publication: {error}") from error


def _digest(value):
    return corpus._sha256(corpus._json_bytes(value))


def _safe(path):
    path = Path(path).absolute()
    _require(not any(p.is_symlink() for p in (path, *path.parents)), "Symlinked input/output path")
    return path


def _read(path):
    path = _safe(path)
    _require(path.is_file() and path.stat().st_size <= POLICY["limits"]["file_bytes"], "Missing/oversized file")
    data = path.read_bytes()
    _require(len(data) <= POLICY["limits"]["file_bytes"], "Oversized file")
    return data


def _fingerprint(path):
    path = _safe(path)
    _require(path.is_file() and path.stat().st_size <= POLICY["limits"]["file_bytes"], "Missing/oversized input")
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            _require(size <= POLICY["limits"]["file_bytes"], "Oversized input")
            digest.update(block)
    return {"sha256": digest.hexdigest(), "bytes": size}


def _code():
    # Deliberately cover the entire small package, including indirect helpers.
    paths = sorted(PACKAGE.rglob("*.py"))
    paths += [PACKAGE / "_vendor/lm_kbc_2026" / n for n in ("LICENSE", "provenance.json")]
    return {p.relative_to(PACKAGE).as_posix(): corpus._sha256(p.read_bytes()) for p in paths}


def _paths(inputs):
    root = inputs.assembly_dir
    return {"gold": inputs.gold, "validation_identities": inputs.validation_identities,
        "identity_manifest": inputs.identity_manifest, "discovery": inputs.discovery,
        "discovery_manifest": Path(str(inputs.discovery) + ".manifest.json"),
        "discovery_articles": Path(str(inputs.discovery) + ".articles.jsonl"),
        "frozen_checksums": inputs.frozen_checksums, "retrieval": inputs.retrieval,
        "retrieval_manifest": Path(str(inputs.retrieval) + ".manifest.json"), "contexts": inputs.contexts,
        "context_manifest": Path(str(inputs.contexts) + ".manifest.json"), "context_config": inputs.context_config,
        "object_archive": inputs.object_archive, "object_checksum": inputs.object_checksum,
        **{key: root / name for key, name in (
            ("corpus", "corpus.jsonl"), ("corpus_manifest", "corpus.jsonl.manifest.json"),
            ("collection", "corpus.jsonl.collection.json"), ("passages", "passages.jsonl"),
            ("passage_manifest", "passages.jsonl.manifest.json"), ("diagnostics", "passages.jsonl.diagnostics.jsonl"),
            ("assembly_manifest", "manifest.json"), ("query_articles", "query_articles.jsonl"),
            ("query_availability", "query_availability.jsonl"), ("articles", "articles.jsonl"))},
        **({"pilot_identities": inputs.pilot_identities} if inputs.pilot_identities else {})}


def _bound_fingerprint(path, fingerprints):
    """Hash each distinct resolved file once within a single checkpoint only."""
    path = _safe(path).resolve()
    if path not in fingerprints:
        fingerprints[path] = _fingerprint(path)
    return fingerprints[path]


def _inventory(inputs, expected, *, fingerprints=None):
    fingerprints = {} if fingerprints is None else fingerprints
    root = _safe(inputs.checksum_root or inputs.frozen_checksums.parent).resolve()
    checksums = parent._checksums(_read(inputs.frozen_checksums), "Frozen corpus inventory")
    _require(len(checksums) == expected.inventory_entries <= POLICY["limits"]["inventory_entries"],
             "Frozen inventory entry count mismatch")
    verified = {}
    for name, digest in sorted(checksums.items()):
        path = _safe(root / name)
        _require(path.resolve().is_relative_to(root), "Inventory path escapes root")
        actual = _bound_fingerprint(path, fingerprints)
        _require(actual["sha256"] == digest, f"Frozen inventory mismatch: {name}")
        verified[name] = actual
    # Native readers must not fall through to unlisted article-store evidence.
    required = [inputs.assembly_dir / name for name in (*assembly.OUTPUT_FILES, "manifest.json")]
    for directory in (inputs.store_dir, inputs.revision_cache_dir):
        _require(_safe(directory).is_dir(), "Missing evidence store/cache")
        required.extend(p for p in directory.rglob("*") if p.is_file() or p.is_symlink())
    for path in required:
        path = _safe(path).resolve()
        _require(path.is_relative_to(root) and path.relative_to(root).as_posix() in verified,
                 "Required evidence missing from frozen checksum inventory")
    return verified


def _discovery_cache(inputs, fingerprints):
    """Bind consumed envelopes to references in independently pinned discovery."""
    root = _safe(inputs.discovery_cache_dir)
    _require(root.is_dir(), "Missing discovery cache")
    result = {}
    for row in parent._rows(_read(inputs.discovery), "Discovery cache references"):
        for reference in row["api_responses"]:
            key, digest = reference["cache"]["key"], reference["cache"]["sha256"]
            _require(reference["status"] == "received" and parent._hash(key) and parent._hash(digest)
                     and key == _digest(reference["request"]), "Invalid consumed discovery cache reference")
            name = key + ".json"
            actual = _bound_fingerprint(root / name, fingerprints)
            _require(actual["sha256"] == digest, "Consumed discovery cache fingerprint mismatch: " + name)
            if name in result:
                _same(actual, result[name], "Conflicting discovery cache references")
            result[name] = actual
    return dict(sorted(result.items()))


def _snapshot(inputs, profile):
    # Never carry hash memoization across checkpoints: persistent changes must fail.
    fingerprints = {}
    before = {name: _bound_fingerprint(path, fingerprints) for name, path in _paths(inputs).items()}
    for name, digest in profile.pins:
        _require(before[name]["sha256"] == digest, "Pinned fingerprint mismatch: " + name)
    return {"inputs": before, "frozen_inventory": _inventory(inputs, profile, fingerprints=fingerprints),
            "discovery_cache": _discovery_cache(inputs, fingerprints), "code": _code()}


def _check_snapshot(inputs, profile, snapshot):
    _same(_snapshot(inputs, profile), snapshot, "Upstream input/source bindings changed")


@lru_cache(maxsize=256)
def _git_source(commit, name):
    # Git objects are immutable; current working-tree bytes are never cached.
    return parent._git("show", f"{commit}:src/llm_kbc/{name}")


def _historical_sources(manifest, commit, *, stage, discovery_path=None, discovery_cache_dir=None):
    _require(isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit), "Invalid historical commit")
    _require(stage in ("discovery", "assembly", "retrieval", "contexts"), "Unsupported historical source stage")
    recorded = ({"wikipedia_discovery.py": manifest["code_sha256"]}
                if manifest.get("schema_version") == assembly.discovery.POLICY_VERSION
                else manifest["implementation_sha256"])
    _require(isinstance(recorded, dict) and recorded, "Missing historical helper fingerprints")
    result = {}
    for name, recorded_hash in sorted(recorded.items()):
        _require(Path(name).name == name and (PACKAGE / name).is_file(), "Unsupported historical helper")
        binding = DISCOVERY_COLLECTOR_BINDING
        compatible = name == binding["helper"] and recorded_hash == binding["recorded_sha256"]
        source_revision = commit
        if compatible:
            _require(stage == binding["stage"] and manifest.get("schema_version") == binding["schema_version"]
                     and commit == binding["current_source_revision"], "Unapproved discovery collector compatibility context")
            _require(discovery_path is not None and discovery_cache_dir is not None,
                     "Discovery collector compatibility requires original artifacts and caches")
            manifest_path = Path(str(discovery_path) + ".manifest.json")
            manifest_bytes = _read(manifest_path)
            _require(corpus._sha256(manifest_bytes) == binding["manifest_sha256"],
                     "Unapproved discovery manifest fingerprint")
            _same(parent._object(manifest_bytes, "Pinned discovery manifest"), manifest,
                  "Discovery source manifest differs from pinned artifact")
            source_revision = binding["historical_source_revision"]
        historical = _git_source(source_revision, name)
        reference = _git_source(commit, name) if compatible else historical
        if compatible:
            _require(corpus._sha256(historical) == binding["recorded_sha256"]
                     and corpus._sha256(reference) == binding["current_reference_sha256"],
                     "Pinned historical/current collector Git source mismatch")
        current = (PACKAGE / name).read_bytes()
        # Git checkouts may use CRLF. Bind both exact byte representations and
        # verify equality after ONLY CRLF->LF, never arbitrary whitespace repair.
        lf = reference.replace(b"\r\n", b"\n")
        historical_lf = historical.replace(b"\r\n", b"\n")
        variants = {corpus._sha256(historical_lf), corpus._sha256(historical_lf.replace(b"\n", b"\r\n"))}
        _require(recorded_hash in variants and current.replace(b"\r\n", b"\n") == lf,
                 f"Frozen/current historical source incompatibility: {name}")
        if compatible:
            _, _, verified = _guard(assembly.discovery.load_discovery, discovery_path, cache_dir=discovery_cache_dir)
            _same(verified, manifest, "Native offline discovery verification differs from pinned manifest")
            _require(corpus._sha256(_read(manifest_path)) == binding["manifest_sha256"],
                     "Pinned discovery manifest changed during offline verification")
        result[name] = {"stage": stage, "source_path": f"src/llm_kbc/{name}",
                        "historical_source_revision": source_revision,
                        "git_blob_sha256": corpus._sha256(historical), "recorded_sha256": recorded_hash,
                        "current_source_revision": commit, "current_reference_sha256": corpus._sha256(reference),
                        "current_sha256": corpus._sha256(current),
                        "compatibility_policy": binding["policy"] if compatible else "exact-source-lf-crlf-v1",
                        **({"compatibility_binding": binding, "native_offline_discovery_verified": True} if compatible else {})}
    return result


def _gold(data):
    rows = parent._rows(data, "Validation gold")
    pairs, normalized = set(), set()
    for row in rows:
        _validate_record(row, "Validation gold")
        _require(row["Relation"] in lexical.bm25.QUERIES, "Unsupported validation relation")
        pair = row["SubjectEntity"], row["Relation"]
        key = tuple(lexical.normalize(x) for x in pair)
        _require(pair not in pairs and key not in normalized, "Duplicate validation identity")
        pairs.add(pair)
        normalized.add(key)
        for aliases in row["ObjectEntities"]:
            for alias in aliases:
                corpus._string(alias, "alias", "Validation gold")
                _require(len(alias) <= POLICY["limits"]["numeric_characters"], "Alias resource limit")
    return rows


def _identities(data):
    rows = parent._rows(data, "Identity projection")
    _require(all(set(r) == {"SubjectEntity", "Relation"} for r in rows), "Identity projection must exclude gold")
    _require(all(isinstance(r[k], str) and r[k].strip() for r in rows for k in r), "Invalid identity")
    pairs = [(r["SubjectEntity"], r["Relation"]) for r in rows]
    _require(len(set(pairs)) == len(pairs), "Duplicate projected identity")
    return rows


def _query_id(sha, row):
    return _digest({"identity_schema": identities.IDENTITY_VERSION, "domain": "query", "benchmark": "lm-kbc-2026",
        "split": "val", "gold_sha256": sha, "SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]})


def _groups(sha, row):
    return [{"gold_group_index": i, "evidence_object_index": i + 1,
        "gold_id": identities.gold_identity(sha, row["SubjectEntity"], row["Relation"], i),
        "aliases": aliases, "aliases_sha256": _digest(aliases)} for i, aliases in enumerate(row["ObjectEntities"])]


def _object_archive(inputs, expected, gold, models):
    data = _read(inputs.object_archive)
    _same(parent._checksums(_read(inputs.object_checksum), "Object archive sidecar"),
          {inputs.object_archive.name: dict(expected.pins)["object_archive"]}, "Object archive sidecar mismatch")
    payload = parent._archive(data, "Pinned object diagnostics")
    names = {"SHA256SUMS", "SOURCE_GIT_REVISION.txt", "analysis_code_fingerprints.json", "provenance.json", "verification.json",
        *("analysis/" + name for name in (*identities.FILES, "manifest.json")),
        *("source_snapshot/" + name for name in ("src/llm_kbc/rag_object_diagnostics.py",
          "tests/test_rag_object_diagnostics.py", "docs/rag_object_diagnostics.md"))}
    _same(sorted(payload), sorted(names), "Unexpected object archive inventory")
    _same(parent._checksums(payload["SHA256SUMS"], "Object payloads"),
          {n: corpus._sha256(b) for n, b in payload.items() if n != "SHA256SUMS"}, "Object archive payload corruption")
    manifest = parent._object(payload["analysis/manifest.json"], "Object completion")
    _require(manifest["schema_version"] == identities.VERSION and manifest["status"] == "complete"
             and manifest["scope"] == "retrospective_validation_only", "Incomplete object diagnostics")
    _same([manifest["identity_schema"], manifest["historical_inference_source_commit"], manifest["packing_identity_sha256"],
           manifest["inputs"]["gold"]["sha256"]],
          [identities.IDENTITY_VERSION, expected.historical_commit, expected.packing_identity, dict(expected.pins)["gold"]],
          "Archived object provenance contradiction")
    _same(manifest["outputs"], {n: parent._fingerprint(payload["analysis/" + n]) for n in identities.FILES},
          "Object completion outputs mismatch")
    _require(corpus._sha256(payload["analysis/objects.jsonl"]) == expected.objects_sha256,
             "Archived objects fingerprint mismatch")
    _same(manifest["model_order"], models, "Object model roster mismatch")
    dirty = manifest["historical_working_tree_dirty"]
    _require(isinstance(dirty, dict) and set(dirty) == set(models)
             and all(type(value) is bool for value in dirty.values()), "Invalid historical dirty-flag record")
    rows = parent._rows(payload["analysis/objects.jsonl"], "Archived objects")
    _require(len(rows) == len(models) * len(gold), "Object coverage mismatch")
    _require(manifest["record_counts"]["objects"] == len(rows), "Archived object record count mismatch")
    sha = dict(expected.pins)["gold"]
    for i, row in enumerate(rows):
        label = gold[i % len(gold)]
        _same([row["model_id"], row["input_index"], row["query_id"], row["SubjectEntity"], row["Relation"]],
              [models[i // len(gold)], i % len(gold) + 1, _query_id(sha, label), label["SubjectEntity"], label["Relation"]],
              "Archived object query identity mismatch")
        _same([{k: group[k] for k in ("gold_group_index", "evidence_object_index", "gold_id", "aliases", "aliases_sha256")}
               for group in row["gold"]], _groups(sha, label), "Archived gold identity/alias disagreement")
    return {"archive_sha256": corpus._sha256(data), "objects_sha256": expected.objects_sha256,
            "model_order": models, "verified_model_query_instances": len(rows), "historical_working_tree_dirty": dirty}


def _unit(kind, text, provenance):
    value = {"kind": kind, "text_sha256": corpus._sha256(text.encode("utf-8")), **provenance}
    return {"unit_id": "unit-" + _digest(value), **value, "text": text}


def _marker_origins(section, source, events):
    """Prove only unchanged source blocks or an entire frozen unknown() result.

    Nested/mixed rendered blocks have no exact generated-span contract. Their
    marker-shaped observations remain unresolved, not inferred from event kinds.
    """
    normalized = lexical.normalize(section["text"])
    # Discover on the complete normalized section, including markers whose
    # rendered source block cannot establish origin. Keep that uncertainty when
    # a later word window contains only a fragment of the marker.
    result = {(m.start(), m.end()): {"start": m.start(), "end": m.end(), "classification": "unresolved"}
              for m in re.finditer(r"\[unprocessed [^\]\n]+\]", normalized)}
    cursor = 0
    for rendered, span in section["parts"]:
        local = lexical.normalize(rendered)
        markers = list(re.finditer(r"\[unprocessed [^\]\n]+\]", local))
        if not markers:
            cursor += len(rendered)
            continue
        raw = source[span["start"]:span["end"]]
        proof = None
        if rendered == raw:
            proof = {"classification": "literal_historical", "source_block": span}
        else:
            for event in events.get((span["start"], span["end"]), ()):
                if (event["action"] == "unprocessed" and event["source_block"] == span
                        and event["raw_wikitext"] == raw and event["raw_sha256"] == corpus._sha256(raw.encode())
                        and rendered == f" [UNPROCESSED {event['kind']}] "):
                    proof = {"classification": "generated_preprocessing", "source_block": span,
                             "event_sha256": _digest(event)}
                    break
        if proof:
            end = len(lexical.normalize(section["text"][:cursor + len(rendered)]))
            start = end - len(local)
            # Normalization can change codepoint counts or cross block edges.
            # Enrich only exactly aligned, complete section marker intervals;
            # otherwise retain unresolved, without inventing raw source spans.
            if start >= 0 and normalized[start:end] == local:
                for marker in markers:
                    key = (start + marker.start(), start + marker.end())
                    if key in result:
                        result[key].update(proof)
        cursor += len(rendered)
    return list(result.values())


def _document_units(documents, metadata, manifest, passages, diagnostics):
    """Two independent frozen AST passes per document; reuse results per query."""
    by_doc, archived = defaultdict(list), {r["doc_id"]: r for r in diagnostics}
    for p in passages:
        by_doc[p["doc_id"]].append(p)
    result = {}
    config = manifest["configuration"]
    version = manifest["preprocessing_policy"]
    for doc in documents:
        regenerated, diagnostic = preprocessing.make_passages(doc, metadata[doc.doc_id],
            chunk_words=config["chunk_words"], overlap_words=config["overlap_words"], preprocessing_version=version)
        _same(regenerated, by_doc[doc.doc_id], "Frozen passage reconstruction mismatch")
        _same(diagnostic, archived[doc.doc_id], "Frozen preprocessing diagnostics mismatch")
        sections, events = preprocessing.clean_sections(doc.text, preprocessing_version=version)
        events_by_span = defaultdict(list)
        for event in events:
            span = event["source_block"]
            events_by_span[span["start"], span["end"]].append(event)
        base = {"doc_id": doc.doc_id, "page_id": metadata[doc.doc_id]["page_id"],
            "article_title": doc.title, "language": doc.language,
            "revision_id": doc.revision_id, "source_url": doc.source_url,
            "revision_timestamp": metadata[doc.doc_id]["revision_timestamp"], "retrieved_at": doc.retrieved_at,
            "parent_content_sha256": doc.content_sha256,
            "license": metadata[doc.doc_id]["license"], "attribution_history_url": metadata[doc.doc_id]["attribution_history_url"]}
        raw, cleaned, headings = [], [], [_unit("title_metadata", doc.title, base)]
        for i, section in enumerate(sections):
            heading = section["heading_span"]
            start = heading["end"] if heading else 0
            end = sections[i + 1]["heading_span"]["start"] if i + 1 < len(sections) else len(doc.text)
            local = {**base, "section_index": i, "section_path": section["section_path"]}
            raw.append(_unit("raw_body", doc.text[start:end], {**local, "raw_span": {"start": start, "end": end}}))
            origins = _marker_origins(section, doc.text, events_by_span)
            cleaned.append(_unit("cleaned_body", section["text"], {**local,
                "alignment": "enclosing-source-blocks-not-exact-rendered-alignment",
                "source_spans": [span for _, span in section["parts"]],
                **({"placeholder_origins": origins} if origins else {}),
                "preprocessing_event_kinds": sorted({event["kind"] for event in events})}))
            if heading:
                headings.append(_unit("raw_heading", doc.text[heading["start"]:heading["end"]],
                    {**local, "raw_span": heading}))
        result[doc.doc_id] = {"raw": raw, "cleaned": cleaned, "headings": headings, "base": base,
                              "placeholder_sections": {i: {"words": list(re.finditer(r"\S+", u["text"])),
                                  "normalized": lexical.normalize(u["text"])}
                                  for i, u in enumerate(cleaned) if u.get("placeholder_origins")},
                              "preprocessing_event_kinds": sorted({e["kind"] for e in events})}
    _require(set(archived) == set(result), "Diagnostic document coverage mismatch")
    return result


def _passage_unit(passage, document):
    section = document["cleaned"][passage["section_index"]]
    origins = []
    if section.get("placeholder_origins"):
        prepared = document["placeholder_sections"][passage["section_index"]]
        words = prepared["words"]
        end = len(lexical.normalize(section["text"][:words[passage["word_end"] - 1].end()]))
        text = lexical.normalize(passage["text"])
        start = end - len(text)
        if start >= 0 and prepared["normalized"][start:end] == text:
            origins = [{**origin, "start": max(origin["start"], start) - start,
                        "end": min(origin["end"], end) - start}
                       for origin in section["placeholder_origins"] if origin["start"] < end and start < origin["end"]]
        elif text:
            # No exact normalized projection means no literal/generated claim.
            # Conservatively annotate the window, not a fabricated source span.
            origins = [{"start": 0, "end": len(text), "classification": "unresolved",
                        "projection": "unverified-normalized-section-window"}]
    return _unit("passage_body", passage["text"], {**document["base"],
        "passage_id": passage["passage_id"], "section_path": passage["section_path"],
        "section_index": passage["section_index"], "word_start": passage["word_start"], "word_end": passage["word_end"],
        "source_spans": passage["source_spans"], "alignment": passage["alignment"],
        **({"placeholder_origins": origins} if origins else {}),
        "preprocessing_event_kinds": document["preprocessing_event_kinds"]})


def _evidence(pool, frozen, packed, documents, entries):
    selected = pool.availability["candidate_page_ids"]
    doc_ids = [entries[p]["document"]["doc_id"] for p in selected if entries[p]["outcome"] in ("usable", "zero_passages")]
    units = {p["passage_id"]: _passage_unit(p, documents[p["doc_id"]]) for p in pool.passages}
    hit_ids = [p["passage_id"] for p in frozen["hits"]]
    _require(len(set(hit_ids)) == len(hit_ids) and set(hit_ids) <= units.keys(), "Invalid frozen passage membership")
    for hit in frozen["hits"]:
        _require(hit["text"] == units[hit["passage_id"]]["text"], "Frozen passage text mismatch")
    evidence = parent._object(packed["messages"][1]["content"].encode(), "Decoded packed evidence")["evidence"]
    kept = packed["retained_passage_ids"]
    _require(kept == hit_ids[:len(kept)] and len(evidence) == len(kept), "Packed prefix membership mismatch")
    for page_id, item in zip(kept, evidence, strict=True):
        _require(item["text"] == units[page_id]["text"], "Packed passage text mismatch")
    body = {STAGES[0]: [u for d in doc_ids for u in documents[d]["raw"]],
            STAGES[1]: [u for d in doc_ids for u in documents[d]["cleaned"]],
            STAGES[2]: list(units.values()), STAGES[3]: [units[p] for p in hit_ids], STAGES[4]: [units[p] for p in kept]}
    positions = {STAGES[3]: {p["passage_id"]: {"rank": p["rank"], "score": p["score"]} for p in frozen["hits"]},
                 STAGES[4]: {p: {"packed_position": i} for i, p in enumerate(kept, 1)}}
    return body, [u for d in doc_ids for u in documents[d]["headings"]], positions


def _numeric(alias):
    _require(len(alias) <= POLICY["limits"]["numeric_characters"], "Numeric resource limit")
    return lexical.number(lexical.normalize(alias))


def numeric_match(mention, gold, *, tolerance=False):
    """Exact rational arithmetic on finite Decimal values, independent of context."""
    m, g = Fraction(mention), Fraction(gold)
    return abs(m - g) <= abs(g) / 20 if tolerance else m == g


def _alias_inventory(groups, numeric):
    inherited = lexical._inventories(groups, numeric)
    result = []
    for group, old in zip(groups, inherited, strict=True):
        lookup = {item["alias"]: item for item in old}
        result.append([{**lookup[alias], "alias_index": i,
            "eligible": (_numeric(alias) is not None if numeric else any(c.isalnum() for c in lexical.normalize(alias))),
            "ineligibility_reason": ("unsupported_numeric_grammar" if numeric and _numeric(alias) is None else
                "punctuation_only" if not numeric and not any(c.isalnum() for c in lexical.normalize(alias)) else None)}
                       for i, alias in enumerate(group)])
    return result


def _prepared(unit, cache):
    if unit["unit_id"] not in cache:
        text = lexical.normalize(unit["text"])
        cache[unit["unit_id"]] = {"text": text, "sha256": corpus._sha256(text.encode()), "spans": {},
            "markers": [(m.start(), m.end()) for m in re.finditer(r"\[unprocessed [^\]\n]+\]", text)]}
    return cache[unit["unit_id"]]


def _occurrences(unit, alias, numeric, tolerance, cache):
    prepared = _prepared(unit, cache)
    text = prepared["text"]
    key = _numeric(alias) if numeric else lexical.normalize(alias)
    lookup = (numeric, tolerance, key)
    if lookup not in prepared["spans"]:
        if numeric:
            if "numbers" not in prepared:
                _require(all(len(m.group()) <= POLICY["limits"]["numeric_characters"]
                    for m in lexical.NUMBER_CANDIDATE.finditer(text)), "Numeric fragment resource limit")
                prepared["numbers"] = list(lexical._numeric_observations(text))
            spans = [(a, b, reasons, str(value), str(abs(Fraction(value) - Fraction(key))))
                     for a, b, value, reasons in prepared["numbers"] if numeric_match(value, key, tolerance=tolerance)]
        else:
            spans = [(a, b, [], None, None) for a, b in lexical._text_spans(text, key)]
        prepared["spans"][lookup] = spans
    return prepared, prepared["spans"][lookup]


def match_query(label, sha, evidence, headings=(), *, cache=None, positions=None):
    """Pure query-local matcher. All supplied evidence must already be validated."""
    _validate_record(label, "Coverage query")
    cache = {} if cache is None else cache
    positions = {} if positions is None else positions
    numeric = label["Relation"] in lexical.NUMERIC_RELATIONS
    inventories = _alias_inventory(label["ObjectEntities"], numeric)
    query_id = _query_id(sha, label)
    objects, witnesses = [], {}
    for group, inventory in zip(_groups(sha, label), inventories, strict=True):
        obj = {"query_id": query_id, "SubjectEntity": label["SubjectEntity"], "Relation": label["Relation"],
               **group, "alias_inventory": inventory, "policies": {}}
        for policy in POLICIES:
            applies = policy.startswith("numeric") == numeric
            aliases = inventory[:1] if policy.endswith("primary") else inventory
            aliases = [a for a in aliases if a["eligible"]] if applies else []
            states = {}
            for stage, units in [*((s, evidence[s]) for s in STAGES), ("heading_title_observations", headings)]:
                refs = []
                for alias in aliases:
                    for unit in units:
                        prepared, spans = _occurrences(unit, alias["alias"], numeric, "tolerance" in policy, cache)
                        text = prepared["text"]
                        for start, end, reasons, value, distance in spans:
                            excluded = list(reasons)
                            origins = [origin for origin in unit.get("placeholder_origins", ())
                                       if origin["start"] < end and start < origin["end"]]
                            placeholder = bool(origins) or any(a < end and start < b for a, b in prepared["markers"])
                            origin = None
                            if placeholder:
                                classification = ("literal_historical" if unit["kind"] in
                                    {"raw_body", "raw_heading", "title_metadata"} else "unresolved"
                                    if not origins or any(o["classification"] == "unresolved" for o in origins)
                                    else "generated_preprocessing"
                                    if any(o["classification"] == "generated_preprocessing" for o in origins)
                                    else "literal_historical")
                                origin = {"classification": classification, "source_blocks": origins}
                                if any(o["classification"] == "generated_preprocessing" for o in origins):
                                    excluded.append("proven_generated_placeholder")
                            low, high = max(0, start - 80), min(len(text), end + 80)
                            witness = {"query_id": query_id, "gold_id": group["gold_id"], "alias_index": alias["alias_index"],
                                "matching_policy": "numeric_tolerance" if "tolerance" in policy else "numeric_exact" if numeric else "string",
                                "unit_id": unit["unit_id"], "doc_id": unit["doc_id"], "page_id": unit["page_id"],
                                "passage_id": unit.get("passage_id"),
                                "revision_id": unit["revision_id"], "text_sha256": unit["text_sha256"],
                                "normalized_text_sha256": prepared["sha256"], "normalized_text_length": len(text),
                                "start": start, "end": end, "excerpt_start": low, "excerpt": text[low:high],
                                "matched_text": text[start:end], "ambiguity_reasons": alias["ambiguity_reasons"],
                                "exclusion_reasons": sorted(set(excluded)), "numeric_value": value, "absolute_distance_fraction": distance,
                                **({"placeholder_origin": origin} if origin else {}),
                                "origin_flags": (["literal_placeholder_marker_overlap"] if placeholder else [])
                                    + (["placeholder_origin_unresolved"] if origin and origin["classification"] == "unresolved" else [])
                                    + (["document_has_preprocessing_events_no_exact_origin_claim"]
                                       if unit.get("preprocessing_event_kinds") else [])}
                            wid = "witness-" + _digest(witness)
                            if wid not in witnesses:
                                _require(len(witnesses) < POLICY["limits"]["witnesses"], "Witness resource limit")
                                witnesses[wid] = {"witness_id": wid, **witness, "stages": [], "stage_positions": {}}
                            if stage not in witnesses[wid]["stages"]:
                                witnesses[wid]["stages"].append(stage)
                            location = positions.get(stage, {}).get(unit.get("passage_id"))
                            if location is not None:
                                witnesses[wid]["stage_positions"][stage] = location
                            refs.append(wid)
                refs = list(dict.fromkeys(refs))
                observed = [witnesses[w] for w in refs]
                covered = any(not w["ambiguity_reasons"] and not w["exclusion_reasons"] for w in observed)
                ambiguous = any(w["ambiguity_reasons"] and not w["exclusion_reasons"] for w in observed)
                states[stage] = {"status": "not_applicable" if not applies else "unsupported" if not aliases else "covered" if covered else
                    "ambiguous_only" if ambiguous else "absent", "covered": covered,
                    "eligible": bool(aliases), "witness_ids": refs,
                    "excluded_observation": any(w["exclusion_reasons"] for w in observed)}
            flags = [states[s]["covered"] for s in STAGES]
            _require(not (flags[3] and not flags[2] or flags[4] and not flags[3]), "Stage 3-5 subset coverage gain")
            obj["policies"][policy] = {"applicable": applies, "eligible": bool(aliases), "stages": states,
                "pattern": "".join("1" if f else "0" for f in flags) if aliases else None}
        objects.append(obj)
    return objects, list(witnesses.values())


def _metrics(queries, objects, policy, stage, *, available_only=False):
    selected = [q for q in queries if not available_only or q["stages"][stage]["availability"] == "verified_nonempty"]
    ids = {q["query_id"] for q in selected}
    rows = [o for o in objects if o["query_id"] in ids]
    eligible = [o for o in rows if o["policies"][policy]["eligible"]]
    counts = Counter(o["policies"][policy]["stages"][stage]["status"] for o in eligible)
    by_query = defaultdict(list)
    for obj in eligible:
        by_query[obj["query_id"]].append(obj["policies"][policy]["stages"][stage]["covered"])
    return {"queries": len(selected), "empty_gold_queries": sum(q["gold_cardinality"] == 0 for q in selected),
        "gold_groups": len(rows), "eligible": len(eligible),
        "unsupported": sum(o["policies"][policy]["applicable"] for o in rows) - len(eligible),
        "not_applicable": sum(not o["policies"][policy]["applicable"] for o in rows),
        **{s: counts[s] for s in ("covered", "ambiguous_only", "absent")},
        "micro_coverage": counts["covered"] / len(eligible) if eligible else None,
        "macro_query_coverage": sum(sum(v) / len(v) for v in by_query.values()) / len(by_query) if by_query else None,
        "macro_query_denominator": len(by_query)}


def summarize(queries, objects):
    """Reconstruct all denominators from unique queries/groups, never models."""
    groups = {"overall": queries}
    for query in queries:
        relation, cardinality = query["Relation"], parent.cardinality_bin(query["gold_cardinality"])
        for key in ("relation/" + relation, "cardinality/" + cardinality, "relation_cardinality/" + relation + "/" + cardinality,
                    "source_availability/" + query["source_availability"]["status"]):
            groups.setdefault(key, []).append(query)
    result = {}
    for name, selected in sorted(groups.items()):
        qids = {q["query_id"] for q in selected}
        local = [o for o in objects if o["query_id"] in qids]
        policies = {}
        for policy in POLICIES:
            eligible = [o for o in local if o["policies"][policy]["eligible"]]
            transitions = {}
            for before, after in zip(STAGES, STAGES[1:]):
                counts = Counter((o["policies"][policy]["stages"][before]["covered"],
                                  o["policies"][policy]["stages"][after]["covered"]) for o in eligible)
                transitions[before + "->" + after] = {f"{int(a)}{int(b)}": counts[a, b] for a in (False, True) for b in (False, True)}
            policies[policy] = {"stages": {s: {"cohort": _metrics(selected, local, policy, s),
                "evidence_available": _metrics(selected, local, policy, s, available_only=True)} for s in STAGES},
                "patterns": dict(sorted(Counter(o["policies"][policy]["pattern"] for o in eligible).items())),
                "transitions": transitions}
        result[name] = policies
    return {"schema_version": VERSION, "query_count": len(queries), "gold_group_count": len(objects),
        "metric_role": "retrospective_lexical_mentions_not_relation_support_or_causal_attribution",
        "cardinality_limitation": "High cardinality and awardWonBy are confounded; joint strata are descriptive.", "groups": result}


def _build(inputs, profile):
    _require(isinstance(inputs, Inputs) and isinstance(profile, Profile), "Explicit Inputs/Profile required")
    pins = dict(profile.pins)
    _require(len(profile.pins) == len(PINS) and set(pins) == set(PINS)
             and all(parent._hash(h) for h in pins.values()), "Invalid profile pins")
    _require(type(profile.query_count) is int and profile.query_count > 0 and type(profile.inventory_entries) is int
             and profile.inventory_entries > 0 and parent._hash(profile.packing_identity)
             and parent._hash(profile.objects_sha256), "Invalid profile counts/fingerprints")
    _require(inputs.gold.name == "val.jsonl", "Only explicit validation gold is supported")
    paths = _paths(inputs)
    snapshot = _snapshot(inputs, profile)
    before, inventory, code = snapshot["inputs"], snapshot["frozen_inventory"], snapshot["code"]
    gold = _gold(_read(inputs.gold))
    projected = _identities(_read(inputs.validation_identities))
    parent._object(_read(inputs.identity_manifest), "Pinned identity manifest")
    _require(len(gold) == profile.query_count, "Validation query count mismatch")
    _same(projected, [{k: row[k] for k in ("SubjectEntity", "Relation")} for row in gold], "Validation identity order mismatch")
    options = dict(assembly_dir=inputs.assembly_dir, discovery_path=inputs.discovery,
        discovery_cache_dir=inputs.discovery_cache_dir, store_dir=inputs.store_dir, revision_cache_dir=inputs.revision_cache_dir)
    frozen, retrieval_manifest = retrieval.load_retrieval(inputs.retrieval, **options)
    pools, _ = retrieval.load_evidence_pools(**options)
    config = context.load_configuration(inputs.context_config)
    packed, packed_manifest = context.load_contexts(inputs.contexts, retrieval_path=inputs.retrieval,
        configuration=config, verify_tokenization=False, expected_count=profile.query_count, **options)
    _require(packed_manifest["packing_identity_sha256"] == profile.packing_identity, "Packing identity mismatch")
    manifest = parent._object(_read(paths["assembly_manifest"]), "Assembly manifest")
    _require("wikipedia_preprocess.py" in manifest["implementation_sha256"], "Missing frozen preprocessing fingerprint")
    discovery_manifest = parent._object(_read(paths["discovery_manifest"]), "Discovery manifest")
    historical = {name: _historical_sources(value, profile.historical_commit, stage=name,
        discovery_path=inputs.discovery, discovery_cache_dir=inputs.discovery_cache_dir) for name, value in (
        ("assembly", manifest), ("discovery", discovery_manifest),
        ("retrieval", retrieval_manifest), ("contexts", packed_manifest))}
    _require(manifest["configuration"]["cutoff"] == "2026-07-01T00:00:00Z", "Historical cutoff mismatch")
    object_binding = _object_archive(inputs, profile, gold, [p["model"] for p in config["models"]])
    documents, metadata, _ = preprocessing.load_snapshot(paths["corpus"], cache_dir=inputs.revision_cache_dir,
        allow_duplicate_content=True)
    passages = lexical.bm25._rows(_read(paths["passages"]), "Frozen passages")
    diagnostics = lexical.bm25._rows(_read(paths["diagnostics"]), "Frozen diagnostics")
    doc_units = _document_units(documents, metadata, manifest, passages, diagnostics)
    entries = {entry["page_id"]: entry for entry in manifest["articles"]}
    selected = projected if inputs.pilot_identities is None else _identities(_read(inputs.pilot_identities))
    _require(selected and all(row in projected for row in selected), "Empty/unknown pilot identities")
    selection = {(r["SubjectEntity"], r["Relation"]) for r in selected}
    queries, objects, witnesses, cache = [], [], [], {}
    _require(len(pools) == len(frozen) == len(packed) == len(gold), "Incomplete five-stage query coverage")
    for index, (label, pool, ranked, retained) in enumerate(zip(gold, pools, frozen, packed, strict=True), 1):
        q = pool.query_provenance
        _same([q["subject"], q["relation_id"], q["relation_namespace"]],
              [label["SubjectEntity"], label["Relation"], "lm-kbc-2026"], "Evidence query identity mismatch")
        if (label["SubjectEntity"], label["Relation"]) not in selection:
            continue
        body, headings, positions = _evidence(pool, ranked, retained, doc_units, entries)
        local, observations = match_query(label, pins["gold"], body, headings, cache=cache, positions=positions)
        objects.extend(local)
        witnesses.extend(observations)
        query_id = _query_id(pins["gold"], label)
        queries.append({"input_index": index, "query_id": query_id, "SubjectEntity": label["SubjectEntity"],
            "Relation": label["Relation"], "gold_cardinality": len(label["ObjectEntities"]),
            "gold_ids": [o["gold_id"] for o in local], "source_availability": pool.availability,
            "stages": {stage: {"availability": "verified_nonempty" if any(u["text"].strip() for u in units) else "verified_empty",
                "units": [{k: v for k, v in u.items() if k != "text"} for u in units],
                "positions": positions.get(stage, {})} for stage, units in body.items()},
            "heading_title_units": [{k: v for k, v in u.items() if k != "text"} for u in headings]})
        _require(len(witnesses) <= POLICY["limits"]["witnesses"], "Total witness resource limit")
    _require(len(queries) == len(selection), "Incomplete selected query coverage")
    summary = summarize(queries, objects)
    contents = {"queries.jsonl": b"".join(corpus._json_bytes(r) for r in queries),
        "objects.jsonl": b"".join(corpus._json_bytes(r) for r in objects),
        "witnesses.jsonl": b"".join(corpus._json_bytes(r) for r in witnesses), "summary.json": corpus._json_bytes(summary)}
    _require(all(len(b) <= POLICY["limits"]["file_bytes"] for b in contents.values()), "Output resource limit")
    _check_snapshot(inputs, profile, snapshot)
    completion = {"schema_version": VERSION, "status": "complete", "scope": "pilot" if inputs.pilot_identities else "full_validation",
        "policy": POLICY, "inputs": before, "frozen_inventory": inventory,
        "discovery_cache": snapshot["discovery_cache"],
        "historical_source": {"commit": profile.historical_commit,
            "commit_scope": "default-source-reference; explicit stage/helper bindings identify historical source only",
            "files": historical},
        "object_binding": object_binding, "packing_identity_sha256": profile.packing_identity,
        "verification": {"native_artifact_readers": True, "preprocessing_reconstructed": True,
            "native_tokenizers_replayed": False, "ranking_reconstruction": "integrity-only-no-alternative-retrieval"},
        "selected_query_ids": [q["query_id"] for q in queries],
        "analysis_code": {"git_head": parent._git("rev-parse", "HEAD").decode().strip(), "files_sha256": code,
            "working_tree_dirty": bool(parent._git("status", "--porcelain"))},
        "environment": {"python": platform.python_version(), "unicode": unicodedata.unidata_version,
            "parser": preprocessing.PARSER_VERSION},
        "limitations": ["Historical inference dirty-flag causes remain unverified.",
            "Lexical mentions do not establish relational support, factual correctness, inferability or causality.",
            "Raw-to-cleaned alignment is enclosing provenance, not exact rendered-source span alignment.",
            "Native model-specific tokenizer serialization was not replayed.",
            "Inputs must remain immutable through publication; hashing is not an atomic filesystem snapshot."],
        "outputs": {name: parent._fingerprint(data) for name, data in contents.items()}}
    return contents, completion


def _output(path, inputs):
    path = _safe(path)
    _require(not path.exists() and path.parent.is_dir(), "Output must be fresh with an existing parent")
    protected = [*(_safe(p) for p in _paths(inputs).values()), inputs.assembly_dir, inputs.store_dir,
                 inputs.revision_cache_dir, inputs.discovery_cache_dir]
    for item in protected:
        item = item.resolve()
        _require(not path.resolve().is_relative_to(item) and not item.is_relative_to(path.resolve()), "Output overlaps protected inputs")
    return path


def analyze(inputs, output_dir, *, profile=Profile()):
    """Validate complete frozen inputs, then publish manifest last without clobber."""
    return _guard(_analyze, inputs, Path(output_dir), profile)


def _analyze(inputs, output, profile):
    _output(output, inputs)
    contents, manifest = _build(inputs, profile)
    _output(output, inputs)
    output.mkdir()  # Exclusive claim: concurrent publishers cannot share a run.
    for name, data in contents.items():
        corpus._publish(output / name, data)
    for name, data in contents.items():
        _require(_read(output / name) == data, "Published payload changed before completion")
    _check_snapshot(inputs, profile, {"inputs": manifest["inputs"], "frozen_inventory": manifest["frozen_inventory"],
        "discovery_cache": manifest["discovery_cache"], "code": manifest["analysis_code"]["files_sha256"]})
    corpus._publish(output / "manifest.json", corpus._json_bytes(manifest))
    return manifest


def verify(inputs, output_dir, *, profile=Profile()):
    """Full semantic reconstruction from original frozen inputs, without writes."""
    return _guard(_verify, inputs, Path(output_dir), profile)


def _verify(inputs, output, profile):
    _require(_safe(output).is_dir() and {p.name for p in output.iterdir()} == {*FILES, "manifest.json"},
             "Incomplete/unexpected diagnostic file inventory")
    actual = parent._object(_read(output / "manifest.json"), "Coverage completion")
    _require(actual.get("schema_version") == VERSION and actual.get("status") == "complete", "Incomplete coverage")
    contents, expected = _build(inputs, profile)
    head = actual["analysis_code"]["git_head"]
    _require(isinstance(head, str) and re.fullmatch(r"[0-9a-f]{40}", head), "Invalid execution Git revision")
    parent._git("cat-file", "-e", head + "^{commit}")
    expected["analysis_code"]["git_head"] = head
    dirty = actual["analysis_code"]["working_tree_dirty"]
    _require(type(dirty) is bool, "Invalid diagnostic execution dirty flag")
    expected["analysis_code"]["working_tree_dirty"] = dirty
    _same(actual, expected, "Coverage completion/provenance contradiction")
    for name, data in contents.items():
        _require(_read(output / name) == data, "Semantic coverage contradiction: " + name)
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in Inputs.__dataclass_fields__:
        parser.add_argument("--" + name.replace("_", "-"), type=Path,
                            required=name not in {"checksum_root", "pilot_identities"})
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Reconstruct against original inputs without publication")
    arguments = vars(parser.parse_args(argv))
    output, checking = arguments.pop("output_dir"), arguments.pop("verify")
    try:
        result = (verify if checking else analyze)(Inputs(**arguments), output)
    except CoverageError as error:
        print(f"Coverage error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"status": result["status"], "scope": result["scope"],
                      "queries": len(result["selected_query_ids"]), "semantic_verification": checking}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
