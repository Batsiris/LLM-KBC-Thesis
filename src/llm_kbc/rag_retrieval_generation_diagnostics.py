"""Retrospective analytical joins; never runtime retrieval or causal attribution.

Only pinned analytical archives are consumed. No mention matching, official
scoring, native evidence reconstruction or tokenizer execution is performed.
"""

import argparse
import gzip
import hashlib
import json
import math
import platform
import re
import tarfile
import tempfile
import zlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from . import evidence_corpus as corpus
from . import rag_object_diagnostics as attribution
from . import rag_validation_coverage as coverage

parent = attribution.parent
VERSION = "rag-retrieval-generation-diagnostics-v1"
FILES = ("queries.jsonl", "objects.jsonl", "summary.json")
STAGES, POLICIES = coverage.STAGES, coverage.POLICIES
FLAGS = ("unmatched_without_raw", "unmatched_raw_cleaned_loss",
         "unmatched_cleaned_eligible_loss", "unmatched_eligible_retrieved_loss",
         "unmatched_retrieved_packed_loss", "unmatched_with_packed",
         "matched_with_packed", "matched_without_packed")
POLICY = {
    "flags": "nonexclusive-definite-outcome-unambiguous-coverage-v1",
    "primary": {"string": "string_aliases", "numeric": "numeric_exact_primary"},
    "policies": list(POLICIES), "stages": list(STAGES),
    "denominators": "eligible-includes-verified-empty; resolved-attribution-matching; query-macro-positive-denominators",
    "available": "relevant-stage-nonempty; both-endpoints-for-transitions",
    "verification": "pinned-analytical-archive-join-semantic-reconstruction",
    "ordering": "verified-model-order,input-index,gold-group-index",
}
LIMITATIONS = [
    "Retrospective validation associations, not causal retrieval/generation attribution.",
    "Mentions do not establish relational support, factual correctness, inferability or units.",
    "Matched answers without mentions do not establish parametric knowledge use.",
    "Historical inference dirty-flag causes remain unverified.",
    "Native evidence and tokenizer assets are not reconstructed by this analytical join.",
    "High cardinality and awardWonBy are confounded; joint strata are descriptive.",
    "Shared coverage is not four independent evidence observations; no significance testing.",
    "Gold-object coverage does not attribute evidence to false-positive predictions.",
    "Inputs must remain immutable; checkpoints do not eliminate filesystem races or change-and-restore attacks.",
]


class DiagnosticError(ValueError):
    """Malformed, incomplete, incompatible or changing analytical artifacts."""


@dataclass(frozen=True)
class Pins:
    """Trusted external archive hashes; explicit alternatives permit synthetic tests."""

    prediction: str = "2724f21cea2b3694a96aa0a1cbd74ce723e7e26e871d61df4119305c1d52c1aa"
    objects: str = "cbaa280c12769b63a36637737e8b982d1a82266c45c340309f45b6a212ce09fc"
    coverage: str = "665f508c114b9b3ffe298eaf2968832958906c7fbf1baea49e5036b456e35c3f"


@dataclass(frozen=True)
class Inputs:
    prediction_archive: Path
    object_archive: Path
    coverage_archive: Path


@dataclass(frozen=True)
class Limits:
    """Independent byte/count bounds; never truncate records or occurrences."""

    compressed: int = 1024 ** 3
    expanded: int = 2 * 1024 ** 3
    member: int = 1024 ** 3
    line: int = 16 * 1024 ** 2
    metadata: int = 32 * 1024 ** 2
    entries: int = 10000
    records: int = 2000000


def _require(condition, message):
    if not condition:
        raise DiagnosticError(message)


def _same(actual, expected, message):
    if isinstance(actual, set) and isinstance(expected, set):
        _require(actual == expected, message)
    else:
        _require(corpus._json_bytes(actual) == corpus._json_bytes(expected), message)


def _digest(value):
    return hashlib.sha256(corpus._json_bytes(value)).hexdigest()


def _safe(path):
    path = Path(path).absolute()
    _require(not any(p.is_symlink() for p in (path, *path.parents)), "Symlinked path")
    return path


def _fingerprint(path, limit):
    path = _safe(path)
    _require(path.is_file() and path.stat().st_size <= limit, "Missing/oversized file: " + str(path))
    h, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            _require(size <= limit, "File resource limit")
            h.update(block)
    return {"sha256": h.hexdigest(), "bytes": size}


def _json(data):
    value = json.loads(data.decode("utf-8"), object_pairs_hook=corpus._unique_keys,
                       parse_constant=corpus._invalid_constant)
    _require(isinstance(value, dict), "Expected JSON object")
    corpus._json_bytes(value)  # Reject overflowed floats too.
    return value


def _rows(path, limits):
    with path.open("rb") as stream:
        for index in range(limits.records + 1):
            line = stream.readline(limits.line + 1)
            if not line:
                return
            _require(index < limits.records and len(line) <= limits.line, "JSONL record/line resource limit")
            _require(line.strip(), "Blank JSONL record")
            yield _json(line)


def _name(raw, *, directory=False):
    _require(raw and not raw.startswith("/") and "\\" not in raw and ":" not in raw,
             "Unsafe archive path")
    # One conventional './' prefix is supported, but aliases collide below.
    name = raw[2:] if raw.startswith("./") else raw
    if directory:
        name = name.removesuffix("/")
        if name in ("", "."):
            return "."
    _require(name and not name.startswith("/") and "\\" not in name and ":" not in name,
             "Unsafe archive path")
    parts = name.split("/")
    _require(all(p and p not in (".", "..") and p.rstrip(" .") == p for p in parts), "Aliased archive path")
    _require(not any(ord(c) < 32 or ord(c) == 127 for c in name), "Control character in archive path")
    reserved = {"con", "prn", "aux", "nul", *[f"com{i}" for i in range(1, 10)], *[f"lpt{i}" for i in range(1, 10)]}
    _require(all(p.split(".")[0].casefold() not in reserved for p in parts), "Reserved archive path")
    return name


def _pax(data):
    """Parse bounded local PAX headers without recursive tarfile header loading."""
    fields, offset = {}, 0
    while offset < len(data):
        space = data.find(b" ", offset)
        _require(space > offset and data[offset:space].isdigit(), "Malformed PAX length")
        length = int(data[offset:space])
        end = offset + length
        _require(end <= len(data) and end > space + 2 and data[end - 1:end] == b"\n", "Malformed PAX record")
        key, separator, value = data[space + 1:end - 1].partition(b"=")
        key, value = key.decode("utf-8"), value.decode("utf-8")
        _require(separator and key not in fields and key in {"path", "mtime", "atime", "ctime"},
                 "Unsupported/duplicate PAX field")
        fields[key] = value
        offset = end
    return fields


def _unpack(path, expected, root, wanted, limits):
    """Stream/hash all members; spool only analytical members. Never extract paths.

    Headers are parsed individually so oversized or chained PAX records cannot
    allocate recursively before our bounds are checked. Links, global PAX,
    sparse files and GNU extension records are deliberately unsupported.
    """
    before = _fingerprint(path, limits.compressed)
    _require(before["sha256"] == expected, "Trusted archive fingerprint mismatch")
    fingerprints, files, seen, pending = {}, {}, set(), None
    expanded, entries = 0, 0
    with gzip.open(path, "rb") as stream:
        def read(size):
            nonlocal expanded
            _require(expanded + size <= limits.expanded, "Expanded archive resource limit")
            data = stream.read(size)
            expanded += len(data)
            _require(len(data) == size, "Truncated archive")
            return data

        while True:
            header = read(512)
            if header == bytes(512):
                _require(pending is None and read(512) == bytes(512), "Incomplete tar termination")
                while True:
                    block = stream.read(1024 * 1024)
                    if not block:
                        break
                    expanded += len(block)
                    _require(expanded <= limits.expanded and not any(block), "Trailing/oversized archive data")
                break
            entries += 1
            _require(entries <= limits.entries, "Archive entry resource limit")
            info = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
            _require(0 <= info.size <= limits.member, "Archive member resource limit")
            if info.type == tarfile.XHDTYPE:
                _require(pending is None and info.size <= min(limits.metadata, 65536), "Chained/oversized PAX metadata")
                pending = _pax(read(info.size))
                _require(not any(read((-info.size) % 512)), "Invalid tar padding")
                continue
            _require(info.type in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE), "Unsafe/unsupported archive member type")
            _name(info.name, directory=info.isdir())
            name = _name((pending or {}).get("path", info.name), directory=info.isdir())
            pending = None
            _require(name.casefold() not in seen, "Duplicate/aliased archive member")
            _require(not any(p.casefold() in {n.casefold() for n in fingerprints} for p in _parents(name)), "File/directory archive collision")
            seen.add(name.casefold())
            if info.isdir():
                _require(info.size == 0, "Nonempty directory member")
                continue
            _require(not any(p.startswith(name.casefold() + "/") for p in seen), "File/directory archive collision")
            destination = root / str(len(files)) if name in wanted or name == "SHA256SUMS" else None
            h, remaining = hashlib.sha256(), info.size
            sink = destination.open("xb") if destination else None
            try:
                while remaining:
                    block = read(min(1024 * 1024, remaining))
                    h.update(block)
                    if sink:
                        sink.write(block)
                    remaining -= len(block)
            finally:
                if sink:
                    sink.close()
            _require(not any(read((-info.size) % 512)), "Invalid tar padding")
            fingerprints[name] = {"sha256": h.hexdigest(), "bytes": info.size}
            if destination:
                files[name] = destination
    _require("SHA256SUMS" in files and wanted <= files.keys(), "Missing required archive members")
    inventory = files["SHA256SUMS"]
    _require(inventory.stat().st_size <= limits.metadata, "Oversized checksum inventory")
    checksums = {}
    for line in inventory.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        _require(match is not None, "Malformed checksum inventory")
        name = _name(match[2])
        _require(name not in checksums, "Duplicate checksum inventory member")
        checksums[name] = match[1]
    _same(checksums, {n: fp["sha256"] for n, fp in fingerprints.items() if n != "SHA256SUMS"},
          "Internal checksum inventory mismatch")
    _same(_fingerprint(path, limits.compressed), before, "Archive changed during inspection")
    return {"files": files, "fingerprints": fingerprints, "archive": before}


def _parents(name):
    parts = name.split("/")
    return ["/".join(parts[:i]) for i in range(1, len(parts))]


def _manifest(archive, prefix, version, outputs, limits):
    path = archive["files"][prefix + "manifest.json"]
    _require(path.stat().st_size <= limits.metadata, "Oversized completion manifest")
    result = _json(path.read_bytes())
    _same([result["schema_version"], result["status"]], [version, "complete"], "Unsupported/incomplete upstream manifest")
    _same(result["outputs"], {n: archive["fingerprints"][prefix + n] for n in outputs}, "Upstream analytical output fingerprints")
    code = result["analysis_code"]
    _require(re.fullmatch(r"[0-9a-f]{40}", code["git_head"]) and isinstance(code["files_sha256"], dict), "Invalid upstream code provenance")
    _require(code["files_sha256"] and all(parent._hash(h) for h in code["files_sha256"].values()), "Invalid helper fingerprints")
    return result


def _bindings(a, b, c, pm, om, cm):
    """Validate recorded shared provenance, without claiming native replay."""
    _same(pm["scope"], "retrospective_validation_only", "Parent scope")
    _same(om["scope"], pm["scope"], "Object scope")
    _same(cm["scope"], "full_validation", "A complete frozen coverage cohort is required")
    _same(pm["policy_version"], parent.POLICY, "Parent policy")
    _same(om["policy"], attribution.POLICY, "Object attribution policy")
    _same(cm["policy"], coverage.POLICY, "Coverage policy")
    _same(cm["verification"], {"native_artifact_readers": True, "native_tokenizers_replayed": False,
        "preprocessing_reconstructed": True, "ranking_reconstruction": "integrity-only-no-alternative-retrieval"},
        "Upstream coverage verification scope")
    models = pm["model_order"]
    _require(isinstance(models, list) and models and all(isinstance(m, str) and m for m in models)
             and len(set(models)) == len(models), "Invalid model roster")
    _same(om["model_order"], models, "Object model roster")
    binding = cm["object_binding"]
    _same(binding["model_order"], models, "Coverage model roster")
    gold = pm["inputs"]["gold"]
    _same(om["inputs"]["gold"], gold, "Object dataset binding")
    _same(cm["inputs"]["gold"], gold, "Coverage dataset binding")
    _require(parent._hash(gold["sha256"]), "Invalid validation fingerprint")
    _same(om["inputs"]["parent_archive"], a["archive"], "Parent archive binding")
    for name in (*parent.OUTPUTS, "manifest.json"):
        _same(om["inputs"]["parent/" + name], a["fingerprints"]["analysis/" + name], "Parent analytical binding")
    for name in ("bundle", "checksum"):
        _same(om["inputs"][name], pm["inputs"][name], "Experiment input binding")
    _same(cm["inputs"]["object_archive"], b["archive"], "Coverage object archive binding")
    _same(binding["archive_sha256"], b["archive"]["sha256"], "Coverage object archive pin")
    _same(binding["objects_sha256"], b["fingerprints"]["analysis/objects.jsonl"]["sha256"], "Coverage object payload binding")
    _same(binding["historical_working_tree_dirty"], om["historical_working_tree_dirty"], "Historical dirty flags")
    _same(sorted(om["historical_working_tree_dirty"]), sorted(models), "Dirty-flag model identities")
    _require(all(type(v) is bool for v in om["historical_working_tree_dirty"].values()), "Invalid historical dirty flags")
    _same(om["identity_schema"], attribution.IDENTITY_VERSION, "Gold identity schema")
    _same(om["evaluator"], pm["evaluator"], "Official evaluator provenance")
    provenance = _json((Path(__file__).parent / "_vendor/lm_kbc_2026/provenance.json").read_bytes())
    _same(pm["evaluator"], provenance, "Pinned official evaluator")
    _same(om["official_tolerance"], parent.TOLERANCE, "Official tolerance")
    expected = pm["expected_inputs"]
    for field, value in (("gold_sha256", gold["sha256"]), ("bundle_sha256", pm["inputs"]["bundle"]["sha256"]),
                         ("tolerance", parent.TOLERANCE)):
        _same(expected[field], value, "Parent expected input")
    _same(om["expected_inputs"]["archive_sha256"], a["archive"]["sha256"], "Expected parent pin")
    for name in ("queries", "summary"):
        _same(om["expected_inputs"]["parent_" + name + "_sha256"], pm["outputs"][name + ".jsonl" if name == "queries" else name + ".json"]["sha256"], "Expected parent payload")
    _same(om["expected_inputs"]["gold_sha256"], gold["sha256"], "Expected object gold")
    _same(om["expected_inputs"]["bundle_sha256"], expected["bundle_sha256"], "Expected experiment bundle")
    _same(om["parent_execution_git_head"], pm["analysis_code"]["git_head"], "Parent execution revision")
    _same(om["historical_inference_source_commit"], expected["experiment_source_commit"], "Historical experiment revision")
    _same(cm["historical_source"]["commit"], expected["experiment_source_commit"], "Coverage historical reference")
    _require(isinstance(expected["experiment_source_commit"], str)
             and re.fullmatch(r"[0-9a-f]{40}", expected["experiment_source_commit"]),
             "Historical source must be an immutable Git commit")
    for manifest in (om, cm):
        _same(manifest["packing_identity_sha256"], expected["packing_identity_sha256"], "Shared packing identity")
    _require(parent._hash(expected["packing_identity_sha256"]), "Invalid packing identity")
    for model in models:
        p, o = pm["experiments"][model], om["experiments"][model]
        profile = p["model_profile"]
        _same(profile["model"], model, "Model profile identity")
        _require(isinstance(profile["revision"], str) and re.fullmatch(r"[0-9a-f]{40}", profile["revision"]),
                 "Model revision must be immutable")
        if "tokenizer_revision" in profile:
            _require(isinstance(profile["tokenizer_revision"], str)
                     and re.fullmatch(r"[0-9a-f]{40}", profile["tokenizer_revision"]),
                     "Tokenizer revision must be immutable")
        _same(o["parent_experiment_sha256"], _digest(p), "Experiment provenance binding")
        for name in ("experiment_identity_sha256", "model_profile"):
            _same(o[name], p[name], "Model experiment binding")
        _same(o["prediction_file"], p["archive"]["payloads"]["inference/predictions.jsonl"], "Prediction provenance binding")
        _same(p["packing_identity_sha256"], expected["packing_identity_sha256"], "Model packing identity")
        _same(p["source"]["commit"], expected["experiment_source_commit"], "Model source revision")
        _same(p["source"]["working_tree_dirty"], om["historical_working_tree_dirty"][model], "Model historical dirty flag")
    for archive, manifest, module, prefix in ((a, pm, "rag_error_analysis.py", "source_snapshot/"),
                                             (b, om, "rag_object_diagnostics.py", "source_snapshot/"),
                                             (c, cm, "rag_validation_coverage.py", "")):
        _same(archive["fingerprints"][prefix + "src/llm_kbc/" + module]["sha256"],
              manifest["analysis_code"]["files_sha256"][module], "Archived analysis source binding")
    return models, gold["sha256"]


def _query_id(sha, row):
    return coverage._query_id(sha, row)


def _index(rows, key, location):
    result = {}
    for row in rows:
        identity = key(row)
        _require(identity not in result, "Duplicate " + location)
        result[identity] = row
    return result


def _count(value):
    _require(type(value) is int and value >= 0, "Expected nonnegative integer count")
    return value


def _outcome(status):
    if status in ("definitely_matched", "official_greedy_matched"):
        return "matched"
    if status in ("definitely_unmatched", "official_greedy_unmatched"):
        return "unmatched"
    _require(status == "ambiguous", "Unknown official attribution status")
    return "ambiguous"


def _string_statuses(row, tp):
    """Use recorded edges and the existing matcher; never rematch labels.

    Removing a vertex lowers maximum cardinality iff every maximum matching
    covers it. An incident vertex can occur in some maximum matching. This
    invariant check is independent of the recorded arbitrary witness.
    """
    ng, np = len(row["gold"]), len(row["predictions"])
    adjacency, seen = [[] for _ in range(ng)], set()
    for edge in row["compatibility_edges"]:
        g, p = edge["gold_group_index"], edge["prediction_index"]
        _require(type(g) is int and type(p) is int and 0 <= g < ng and 0 <= p < np
                 and (g, p) not in seen, "Invalid/duplicate compatibility edge")
        seen.add((g, p))
        adjacency[g].append(p)
    gm, _ = attribution.maximum_matching(adjacency, np)
    _same(sum(p >= 0 for p in gm), tp, "Compatibility maximum/official TP")
    gs = ["definitely_unmatched" if not neighbors else "definitely_matched"
          if sum(p >= 0 for p in attribution.maximum_matching(adjacency[:g] + adjacency[g + 1:], np)[0]) < tp
          else "ambiguous" for g, neighbors in enumerate(adjacency)]
    ps = ["definitely_unmatched" if not any(p in neighbors for neighbors in adjacency) else "definitely_matched"
          if sum(v >= 0 for v in attribution.maximum_matching([[v for v in neighbors if v != p]
              for neighbors in adjacency], np)[0]) < tp else "ambiguous" for p in range(np)]
    _same([g["status"] for g in row["gold"]], gs, "Gold status contradicts compatibility graph")
    _same([p["status"] for p in row["predictions"]], ps, "Prediction status contradicts compatibility graph")
    witness = row["witness"]
    _same(witness["role"], "non_authoritative_maximum_matching_witness", "Matching witness role")
    pairs = [(p["gold_group_index"], p["prediction_index"]) for p in witness["pairs"]]
    _require(all(type(g) is int and type(p) is int and 0 <= g < ng and 0 <= p < np for g, p in pairs)
             and len(pairs) == tp and len({g for g, _ in pairs}) == tp
             and len({p for _, p in pairs}) == tp and all(pair in seen for pair in pairs),
             "Invalid non-authoritative maximum matching witness")


def _recorded_number(record):
    """Decode archived binary64 operands, without parsing prediction strings."""
    _same(set(record), {"text", "classification", "value", "float_hex"}, "Numeric operand fields")
    _require(isinstance(record["text"], str), "Invalid numeric operand text")
    kind, value, hexadecimal = record["classification"], record["value"], record["float_hex"]
    if kind in ("finite", "positive_zero", "negative_zero"):
        _require(type(value) in (int, float) and math.isfinite(value) and isinstance(hexadecimal, str),
                 "Invalid finite numeric operand")
        number = float.fromhex(hexadecimal)
        _require(math.isfinite(number) and number.hex() == hexadecimal and float(value).hex() == hexadecimal,
                 "Numeric operand value/float_hex contradiction")
        expected = ("negative_zero" if math.copysign(1, number) < 0 else "positive_zero") if number == 0 else "finite"
        _same(kind, expected, "Numeric operand classification")
        return number
    _require(kind in ("unparseable", "nan", "positive_infinity", "negative_infinity")
             and value is None and hexadecimal is None, "Invalid nonfinite/unparseable numeric operand")
    return {"unparseable": None, "nan": math.nan, "positive_infinity": math.inf,
            "negative_infinity": -math.inf}[kind]


def _recorded_comparison(comparison, prediction, gold):
    """Check the archived intermediate using its operands and upstream operator.

    The signed denominator, binary64 arithmetic and NaN/infinity behavior are
    intentional. This validates the trace; it does not rescore raw predictions.
    """
    _same(set(comparison), {"value", "nonfinite", "within_tolerance"}, "Numeric comparison fields")
    _require(type(comparison["within_tolerance"]) is bool, "Invalid recorded numeric comparison")
    quotient = abs(prediction - gold) / gold
    if math.isfinite(quotient):
        value = comparison["value"]
        _require(type(value) in (int, float) and math.isfinite(value)
                 and float(value).hex() == quotient.hex() and comparison["nonfinite"] is None,
                 "Numeric comparison quotient/operand contradiction")
    else:
        expected = "nan" if math.isnan(quotient) else "positive_infinity" if quotient > 0 else "negative_infinity"
        _require(comparison["value"] is None and comparison["nonfinite"] == expected,
                 "Numeric comparison nonfinite contradiction")
    _same(comparison["within_tolerance"], quotient <= parent.TOLERANCE, "Numeric comparison tolerance contradiction")
    return comparison["within_tolerance"]


def _numeric_statuses(row, numerical, tp):
    """Reconcile recorded operands, intermediates and ordered credits, not scores."""
    ng, np = len(row["gold"]), len(row["predictions"])
    _same(row["compatibility_edges"], None, "Numeric compatibility graph")
    _same(row["witness"], None, "Numeric maximum matching witness")
    _same(len(numerical["gold_values"]), ng, "Numeric gold value count")
    _same(len(numerical["prediction_values"]), np, "Numeric prediction value count")
    _same([v["text"] for v in numerical["gold_values"]], [g["aliases"][0] for g in row["gold"]], "Numeric first aliases")
    _same([v["text"] for v in numerical["prediction_values"]], [p["value"] for p in row["predictions"]], "Numeric prediction values")
    gold_numbers = [_recorded_number(v) for v in numerical["gold_values"]]
    prediction_numbers = [_recorded_number(v) for v in numerical["prediction_values"]]
    _same([t["prediction_index"] for t in numerical["trace"]], list(range(np)), "Ordered numeric trace coverage")
    matched, credited = set(), set()
    for p, entry in enumerate(numerical["trace"]):
        unparseable = numerical["prediction_values"][p]["classification"] == "unparseable"
        _same(entry["skip_reason"], "unparseable_prediction" if unparseable else None, "Numeric prediction skip")
        credit, examined = entry["credited_gold_group_index"], entry["examined_gold"]
        _require(credit is None or type(credit) is int and 0 <= credit < ng and credit not in matched,
                 "Invalid/duplicate numeric credit")
        expected_indices = [] if unparseable else list(range(ng if credit is None else credit + 1))
        _same([e["gold_group_index"] for e in examined], expected_indices, "Numeric ordered gold scan")
        found = None
        for item in examined:
            g = item["gold_group_index"]
            value = numerical["gold_values"][g]
            reason = ("already_credited" if g in matched else "unparseable_first_alias"
                      if value["classification"] == "unparseable" else "zero_gold"
                      if value["classification"] in ("positive_zero", "negative_zero") else None)
            _same(item["skip_reason"], reason, "Numeric gold skip")
            if reason:
                _require("official_comparison" not in item, "Skipped numeric comparison")
            else:
                comparison = item["official_comparison"]
                if _recorded_comparison(comparison, prediction_numbers[p], gold_numbers[g]):
                    _require(found is None and g == credit, "Numeric credit/trace contradiction")
                    found = g
        _same(found, credit, "Numeric credit not established by trace")
        if credit is not None:
            matched.add(credit)
            credited.add(p)
    gs = ["official_greedy_matched" if g in matched else "official_greedy_unmatched" for g in range(ng)]
    ps = ["official_greedy_matched" if p in credited else "official_greedy_unmatched" for p in range(np)]
    _same(numerical["gold_statuses"], gs, "Numeric gold statuses contradict ordered credit trace")
    _same(numerical["prediction_statuses"], ps, "Numeric prediction statuses contradict ordered credit trace")
    _same([g["status"] for g in row["gold"]], gs, "Object numeric gold statuses")
    _same([p["status"] for p in row["predictions"]], ps, "Object numeric prediction statuses")
    _same(len(matched), tp, "Numeric trace/official TP")


def diagnostic_flags(outcome, policy):
    """Null means ineligible or attribution-ambiguous, never definite absence."""
    if not policy["eligible"] or outcome == "ambiguous":
        return dict.fromkeys(FLAGS)
    c = [policy["stages"][s]["covered"] for s in STAGES]
    unmatched, matched = outcome == "unmatched", outcome == "matched"
    return dict(zip(FLAGS, (unmatched and not c[0],
        *(unmatched and c[i] and not c[i + 1] for i in range(4)),
        unmatched and c[4], matched and c[4], matched and not c[4]), strict=True))


def _coverage_queries(path, sha, limits):
    queries, units = {}, {}
    for row in _rows(path, limits):
        coverage._validate_record({"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"], "ObjectEntities": []},
                                  "Coverage identity")
        _count(row["input_index"])
        qid = _query_id(sha, row)
        _same(row["query_id"], qid, "Coverage query identity")
        _require(qid not in queries, "Duplicate coverage query")
        _count(row["gold_cardinality"])
        _same(len(row["gold_ids"]), row["gold_cardinality"], "Coverage cardinality")
        _same(set(row["stages"]), set(STAGES), "Coverage stage inventory")
        stage_sets = {}
        for stage, record in [*row["stages"].items(), ("heading_title_observations", {"units": row["heading_title_units"]})]:
            if stage in STAGES:
                _require(record["availability"] in ("verified_empty", "verified_nonempty"), "Unverifiable required evidence")
            ids = set()
            kinds = ({"raw_body"} if stage == STAGES[0] else {"cleaned_body"} if stage == STAGES[1]
                     else {"raw_heading", "title_metadata"} if stage == "heading_title_observations"
                     else {"passage_body"})
            for unit in record["units"]:
                _require(unit["kind"] in kinds, "Evidence kind/channel contradiction")
                uid = unit["unit_id"]
                _require(uid not in ids, "Duplicate evidence unit")
                ids.add(uid)
                metadata = {k: unit.get(k) for k in ("kind", "doc_id", "page_id", "revision_id", "text_sha256", "passage_id",
                                                    "placeholder_origins", "preprocessing_event_kinds")}
                _require(parent._hash(metadata["text_sha256"]), "Invalid evidence text fingerprint")
                if unit["kind"] == "passage_body":
                    _require(metadata["text_sha256"] != hashlib.sha256(b"").hexdigest(),
                             "Known-empty constructed passage")
                if uid in units:
                    _same(units[uid], metadata, "Evidence unit identity/text conflict")
                units[uid] = metadata
            if stage in STAGES:
                # Raw/cleaned inventories may contain empty or whitespace-only
                # sections. Their hashes alone do not prove nonblank content.
                if not ids or all(units[u]["text_sha256"] == hashlib.sha256(b"").hexdigest() for u in ids):
                    _same(record["availability"], "verified_empty", "Empty evidence availability contradiction")
                elif stage in STAGES[2:]:
                    _same(record["availability"], "verified_nonempty", "Passage availability contradiction")
            stage_sets[stage] = ids
        _require(stage_sets[STAGES[4]] <= stage_sets[STAGES[3]] <= stage_sets[STAGES[2]], "Passage membership subset violation")
        # Keep memberships, not the 430 MB upstream inventory or article text.
        queries[qid] = {**{k: row[k] for k in ("input_index", "query_id", "SubjectEntity", "Relation", "gold_cardinality", "gold_ids", "source_availability")},
            "upstream_record_sha256": _digest(row), "memberships": stage_sets,
            "availability": {s: row["stages"][s]["availability"] for s in STAGES}}
    ordered = list(queries.values())
    _same([q["input_index"] for q in ordered], list(range(1, len(ordered) + 1)), "Ordered complete query coverage")
    _require(ordered, "Empty query cohort")
    return queries, units


def _witness_annotations(w, unit):
    """Validate recorded bounded context and origin proofs, not native evidence."""
    start, end, length = w["start"], w["end"], w["normalized_text_length"]
    low, high = start - w["excerpt_start"], end - w["excerpt_start"]
    _same(w["excerpt_start"], max(0, start - 80), "Witness excerpt start")
    _require(len(w["excerpt"]) == min(length, end + 80) - w["excerpt_start"]
             and end - start == len(w["matched_text"])
             and w["excerpt"][low:high] == w["matched_text"], "Witness bounded context")
    _require(parent._hash(w["normalized_text_sha256"]), "Normalized evidence hash")
    if w["excerpt_start"] == 0 and len(w["excerpt"]) == length:
        _same(hashlib.sha256(w["excerpt"].encode()).hexdigest(), w["normalized_text_sha256"],
              "Complete normalized evidence hash")
    origins = []
    for origin in unit["placeholder_origins"] or []:
        _require(type(origin["start"]) is int and type(origin["end"]) is int
                 and 0 <= origin["start"] < origin["end"] <= length
                 and origin["classification"] in ("unresolved", "literal_historical", "generated_preprocessing"),
                 "Invalid origin interval")
        if origin["classification"] != "unresolved":
            span = origin["source_block"]
            _require(type(span["start"]) is int and type(span["end"]) is int
                     and 0 <= span["start"] < span["end"], "Invalid origin source block")
        if origin["classification"] == "generated_preprocessing":
            _require(parent._hash(origin["event_sha256"]), "Missing generated-origin event proof")
        if origin["start"] < end and start < origin["end"]:
            origins.append(origin)
    visible_marker = any(m.start() < high and low < m.end()
                         for m in re.finditer(r"\[unprocessed [^\]\n]+\]", w["excerpt"]))
    origin = w.get("placeholder_origin")
    _require(not (origins or visible_marker) or origin is not None, "Missing placeholder origin annotation")
    flags = []
    if origin is not None:
        classification = ("literal_historical" if unit["kind"] in {"raw_body", "raw_heading", "title_metadata"}
            else "unresolved" if not origins or any(o["classification"] == "unresolved" for o in origins)
            else "generated_preprocessing" if any(o["classification"] == "generated_preprocessing" for o in origins)
            else "literal_historical")
        _same(origin, {"classification": classification, "source_blocks": origins}, "Placeholder origin contradiction")
        flags.append("literal_placeholder_marker_overlap")
        if classification == "unresolved":
            flags.append("placeholder_origin_unresolved")
    if unit["preprocessing_event_kinds"]:
        flags.append("document_has_preprocessing_events_no_exact_origin_claim")
    _same(w["origin_flags"], flags, "Origin flags contradiction")
    exclusions = w["exclusion_reasons"]
    generated = any(o["classification"] == "generated_preprocessing" for o in origins)
    _same("proven_generated_placeholder" in exclusions, generated, "Generated-origin exclusion contradiction")
    _require(isinstance(exclusions, list) and exclusions == sorted(set(exclusions))
             and set(exclusions) <= coverage.lexical.EXCLUSIONS | {"proven_generated_placeholder"},
             "Invalid observation exclusions")
    numeric_exclusions = set(exclusions) - {"proven_generated_placeholder"}
    if w["matching_policy"] == "string":
        _require(not numeric_exclusions and w["numeric_value"] is None
                 and w["absolute_distance_fraction"] is None, "String observation numeric annotations")
    else:
        _require(w["matching_policy"] in ("numeric_exact", "numeric_tolerance"), "Unknown witness policy")
        observed = [value for a, b, value, _ in coverage.lexical._numeric_observations(w["excerpt"])
                    if (a, b) == (low, high)]
        _require(len(observed) == 1 and str(observed[0]) == w["numeric_value"], "Numeric witness token")
        required, possible = coverage.lexical._numeric_reason_bounds(w["excerpt"], low, high,
            left_complete=w["excerpt_start"] == 0, right_complete=w["excerpt_start"] + len(w["excerpt"]) == length)
        _require(required <= numeric_exclusions <= possible, "Numeric context exclusions")


def _witnesses(path, queries, units, limits):
    result = {}
    for w in _rows(path, limits):
        wid = w["witness_id"]
        _require(wid not in result, "Duplicate witness")
        core = {k: v for k, v in w.items() if k not in ("witness_id", "stages", "stage_positions")}
        _same(wid, "witness-" + _digest(core), "Witness identity fingerprint")
        _require(w["query_id"] in queries, "Unexpected witness query")
        q, uid = queries[w["query_id"]], w["unit_id"]
        stages = w["stages"]
        _require(stages and len(stages) == len(set(stages)) and set(stages) <= {*STAGES, "heading_title_observations"}, "Invalid witness stages")
        _require(uid in units, "Missing witness evidence unit")
        _same({k: w.get(k) for k in ("doc_id", "page_id", "revision_id", "text_sha256", "passage_id")},
              {k: units[uid][k] for k in ("doc_id", "page_id", "revision_id", "text_sha256", "passage_id")}, "Witness evidence provenance")
        for stage in stages:
            _require(uid in q["memberships"][stage], "Witness membership")
            if stage in STAGES:
                _require(q["availability"][stage] == "verified_nonempty", "Witness availability")
        _require(type(w["start"]) is int and type(w["end"]) is int and 0 <= w["start"] < w["end"] <= w["normalized_text_length"], "Witness offsets")
        _witness_annotations(w, units[uid])
        result[wid] = {k: w[k] for k in ("query_id", "gold_id", "alias_index", "matching_policy", "stages", "ambiguity_reasons", "exclusion_reasons",
                                        "matched_text", "numeric_value", "absolute_distance_fraction")}
    return result


def _policies(obj, query, witnesses, used):
    _same(set(obj["policies"]), set(POLICIES), "Coverage policy inventory")
    numeric = query["Relation"] in coverage.lexical.NUMERIC_RELATIONS
    compact = {}
    for name, p in obj["policies"].items():
        applies = name.startswith("numeric") == numeric
        _same(p["applicable"], applies, "Matching policy applicability")
        aliases = obj["alias_inventory"][:1] if name.endswith("primary") else obj["alias_inventory"]
        _same(p["eligible"], applies and any(a["eligible"] for a in aliases), "Policy/alias eligibility contradiction")
        _same(set(p["stages"]), {*STAGES, "heading_title_observations"}, "Policy stage inventory")
        states, refs = {}, {}
        for stage, state in p["stages"].items():
            status = state["status"]
            expected = "not_applicable" if not applies else "unsupported" if not p["eligible"] else None
            _require(status == expected if expected else status in ("covered", "ambiguous_only", "absent"), "Invalid policy status")
            _same(state["eligible"], p["eligible"], "Stage eligibility")
            _same(state["covered"], status == "covered", "Coverage/status contradiction")
            _require(type(state["excluded_observation"]) is bool, "Invalid exclusion flag")
            ids = state["witness_ids"]
            _require(isinstance(ids, list) and len(ids) == len(set(ids)), "Duplicate witness reference")
            observations = []
            for wid in ids:
                _require(wid in witnesses, "Missing witness reference")
                w = witnesses[wid]
                _same([w["query_id"], w["gold_id"]], [obj["query_id"], obj["gold_id"]], "Witness object identity")
                _require(stage in w["stages"] and type(w["alias_index"]) is int and 0 <= w["alias_index"] < len(obj["aliases"]), "Witness alias/stage")
                _require(not name.endswith("primary") or w["alias_index"] == 0, "Primary policy references non-primary alias")
                alias = obj["alias_inventory"][w["alias_index"]]
                _require(alias["eligible"], "Witness references unsupported alias")
                _same(w["ambiguity_reasons"], alias["ambiguity_reasons"], "Witness/alias ambiguity contradiction")
                _same(w["matching_policy"], "string" if not numeric else "numeric_tolerance" if "tolerance" in name else "numeric_exact", "Witness matching policy")
                if numeric:
                    value, target = coverage._numeric(w["matched_text"]), coverage._numeric(alias["alias"])
                    _require(value is not None and coverage.numeric_match(value, target, tolerance="tolerance" in name),
                             "Witness/alias numerical policy contradiction")
                    _same(w["absolute_distance_fraction"], str(abs(Fraction(value) - Fraction(target))), "Numeric witness distance")
                else:
                    _same(w["matched_text"], alias["normalized_alias"], "Witness/alias normalized text")
                observations.append(w)
                used[wid].add(stage)
            covered = any(not w["ambiguity_reasons"] and not w["exclusion_reasons"] for w in observations)
            ambiguous = any(w["ambiguity_reasons"] and not w["exclusion_reasons"] for w in observations)
            _same(state["covered"], covered, "Witness coverage contradiction")
            _same(state["excluded_observation"], any(w["exclusion_reasons"] for w in observations), "Excluded observation contradiction")
            if expected is None:
                _same(status, "covered" if covered else "ambiguous_only" if ambiguous else "absent", "Witness status contradiction")
            else:
                _require(not ids, "Ineligible policy has observations")
            refs[stage] = set(ids)
            states[stage] = {k: state[k] for k in ("status", "covered", "eligible", "excluded_observation")}
        _require(refs[STAGES[4]] <= refs[STAGES[3]] <= refs[STAGES[2]], "Occurrence-level subset violation")
        pattern = "".join(str(int(states[s]["covered"])) for s in STAGES) if p["eligible"] else None
        _same(p["pattern"], pattern, "Coverage pattern contradiction")
        _require(not p["eligible"] or not (states[STAGES[4]]["covered"] and not states[STAGES[3]]["covered"]
                     or states[STAGES[3]]["covered"] and not states[STAGES[2]]["covered"]), "Stage 3-5 coverage gain")
        compact[name] = {"applicable": applies, "eligible": p["eligible"], "pattern": pattern, "stages": states}
    for primary, any_alias in (("string_primary", "string_aliases"),
                               ("numeric_exact_primary", "numeric_exact_aliases"),
                               ("numeric_tolerance_primary", "numeric_tolerance_aliases")):
        for stage in (*STAGES, "heading_title_observations"):
            # Within each pair upstream hashes the same underlying observation;
            # exact versus tolerance policies legitimately use different IDs.
            _require(set(obj["policies"][primary]["stages"][stage]["witness_ids"])
                     <= set(obj["policies"][any_alias]["stages"][stage]["witness_ids"]),
                     "Primary observation missing from any-alias policy")
    return compact


def _ratio(rows, numerator, denominator):
    n = sum(numerator(o) and denominator(o) for o in rows)
    d = sum(denominator(o) for o in rows)
    by_query = defaultdict(list)
    for o in rows:
        if denominator(o):
            by_query[o["query_id"]].append(bool(numerator(o)))
    fractions = [Fraction(sum(values), len(values)) for values in by_query.values()]
    return {"numerator": n, "denominator": d, "micro": n / d if d else None,
            "query_macro": float(sum(fractions, Fraction()) / len(fractions)) if fractions else None,
            "contributing_queries": len(fractions)}


def _policy_summary(rows, policy, *, available):
    eligible = [o for o in rows if o["policies"][policy]["eligible"]]
    stage = lambda o, s: o["policies"][policy]["stages"][s]
    permitted = lambda o, ss: not available or all(o["availability"][s] == "verified_nonempty" for s in ss)
    packed = [o for o in eligible if permitted(o, (STAGES[4],))]
    matched, unmatched = lambda o: o["outcome"] == "matched", lambda o: o["outcome"] == "unmatched"
    covered = lambda o: stage(o, STAGES[4])["covered"]
    metrics = {}
    for name, predicate in (("covered", covered), ("absent", lambda o: stage(o, STAGES[4])["status"] == "absent"),
                            ("ambiguous_only", lambda o: stage(o, STAGES[4])["status"] == "ambiguous_only"),
                            ("without_unambiguous", lambda o: not covered(o))):
        local = [o for o in packed if predicate(o)]
        metrics["matching_given_" + name] = {**_ratio(local, matched, lambda o: o["outcome"] != "ambiguous"),
            "eligible": len(local), "ambiguous_attribution": sum(o["outcome"] == "ambiguous" for o in local)}
    for name, outcome in (("matched", matched), ("unmatched", unmatched)):
        metrics["packed_given_" + name] = _ratio(packed, covered, outcome)
        metrics["without_packed_given_" + name] = _ratio(packed, lambda o: not covered(o), outcome)
    metrics["transitions"] = {}
    for before, after in zip(STAGES, STAGES[1:]):
        local = [o for o in eligible if permitted(o, (before, after))]
        loss = lambda o: stage(o, before)["covered"] and not stage(o, after)["covered"]
        metrics["transitions"][before + "->" + after] = {
            "incidence": _ratio(local, loss, unmatched),
            "conditional_start": _ratio(local, loss, lambda o: unmatched(o) and stage(o, before)["covered"]),
            "all_eligible": _ratio(local, lambda o: unmatched(o) and loss(o), lambda o: True)}
    metrics["flags"] = {}
    flag_stages = [(STAGES[0],), *[(a, b) for a, b in zip(STAGES, STAGES[1:])], *[(STAGES[4],)] * 3]
    for flag, stages in zip(FLAGS, flag_stages, strict=True):
        local = [o for o in eligible if permitted(o, stages)]
        yes = lambda o: o["policies"][policy]["flags"][flag] is True
        outcome = matched if flag.startswith("matched_") else unmatched
        metrics["flags"][flag] = {**_ratio(local, yes, lambda o: True),
            "outcome_conditioned": _ratio(local, yes, outcome)}
    metrics["accounting"] = {"gold_groups": len(rows), "eligible": len(eligible),
        "unsupported": sum(o["policies"][policy]["applicable"] and not o["policies"][policy]["eligible"] for o in rows),
        "not_applicable": sum(not o["policies"][policy]["applicable"] for o in rows),
        "packed_eligible": len(packed), "patterns": dict(sorted(Counter(o["policies"][policy]["pattern"] for o in eligible).items()))}
    return metrics


def summarize(queries, objects, models):
    """Explicit micro/query-macro denominators; shared coverage is not pooled."""
    result = {}
    for model in models:
        model_queries = [q for q in queries if q["model_id"] == model]
        groups = defaultdict(list)
        for q in model_queries:
            relation, cardinality = q["Relation"], parent.cardinality_bin(q["gold_cardinality"])
            for key in ("overall", "relation/" + relation, "cardinality/" + cardinality,
                        "relation_cardinality/" + relation + "/" + cardinality,
                        "parsing/" + q["parsing_status"]):
                groups[key].append(q)
        local_objects = [o for o in objects if o["model_id"] == model]
        result[model] = {}
        for group, selected in sorted(groups.items()):
            ids = {q["query_id"] for q in selected}
            rows = [o for o in local_objects if o["query_id"] in ids]
            result[model][group] = {"queries": len(selected), "empty_gold_queries": sum(q["gold_cardinality"] == 0 for q in selected),
                "gold_groups": len(rows), "attribution": dict(sorted(Counter(o["outcome"] for o in rows).items())),
                "parsing": dict(sorted(Counter(q["parsing_status"] for q in selected).items())),
                "evidence_availability": {s: dict(sorted(Counter(q["availability"][s] for q in selected).items())) for s in STAGES},
                "official_counts": {k: sum(q["score"][k] for q in selected) for k in ("tp", "total_gt", "total_pred")},
                "policies": {p: {"cohort": _policy_summary(rows, p, available=False),
                                 "evidence_available": _policy_summary(rows, p, available=True)} for p in POLICIES}}
    return {"schema_version": VERSION, "model_order": models, "model_query_instances": len(queries),
        "unique_queries": len({q["query_id"] for q in queries}), "model_gold_instances": len(objects),
        "unique_gold_groups": len({o["gold_id"] for o in objects}), "models": result,
        "limitations": LIMITATIONS}


def _join(a, b, c, pm, om, cm, limits):
    models, sha = _bindings(a, b, c, pm, om, cm)
    cq, units = _coverage_queries(c["files"]["coverage/queries.jsonl"], sha, limits)
    _same(cm["selected_query_ids"], list(cq), "Selected query order")
    _same(pm["unique_dataset_queries"], len(cq), "Dataset query count")
    _same(pm["expected_inputs"]["records_per_model"], len(cq), "Expected query count")
    _same(om["expected_inputs"]["records_per_model"], len(cq), "Object expected query count")
    witnesses = _witnesses(c["files"]["coverage/witnesses.jsonl"], cq, units, limits)
    del units
    co, used = {}, defaultdict(set)
    coverage_rows = list(_rows(c["files"]["coverage/objects.jsonl"], limits))
    groups = defaultdict(list)
    for obj in coverage_rows:
        _require(obj["query_id"] in cq, "Unexpected coverage query")
        groups[obj["query_id"]].append(obj)
    inventories = {}
    for qid, members in groups.items():
        members.sort(key=lambda o: o["gold_group_index"])
        _same([o["gold_group_index"] for o in members], list(range(cq[qid]["gold_cardinality"])), "Alias inventory group coverage")
        label = {**{k: cq[qid][k] for k in ("SubjectEntity", "Relation")}, "ObjectEntities": [o["aliases"] for o in members]}
        coverage._validate_record(label, "Coverage alias inventory")
        inventories[qid] = coverage._alias_inventory(label["ObjectEntities"], label["Relation"] in coverage.lexical.NUMERIC_RELATIONS)
    for obj in coverage_rows:
        qid, gid = obj["query_id"], obj["gold_id"]
        _require(qid in cq and (qid, gid) not in co, "Unexpected/duplicate coverage object")
        q = cq[qid]
        for field in ("SubjectEntity", "Relation"):
            _same(obj[field], q[field], "Coverage object subject/relation")
        index = obj["gold_group_index"]
        _count(index)
        _same(gid, attribution.gold_identity(sha, q["SubjectEntity"], q["Relation"], index), "Stable gold identity")
        _require(index < len(q["gold_ids"]) and q["gold_ids"][index] == gid, "Gold order/cardinality")
        _same(obj["evidence_object_index"], index + 1, "One-based evidence index")
        aliases = obj["aliases"]
        _require(isinstance(aliases, list) and aliases and all(isinstance(v, str) and v.strip() for v in aliases), "Invalid gold aliases")
        _same(obj["aliases_sha256"], _digest(aliases), "Alias fingerprint")
        _same(obj["alias_inventory"], inventories[qid][index], "Recorded alias inventory contradicts upstream policy")
        compact = _policies(obj, q, witnesses, used)
        co[qid, gid] = {**{k: obj[k] for k in ("query_id", "gold_id", "gold_group_index", "evidence_object_index", "aliases", "aliases_sha256")},
            "policies": compact, "coverage_record_sha256": _digest(obj)}
    _same(set(co), {(qid, gid) for qid, q in cq.items() for gid in q["gold_ids"]}, "Complete coverage gold groups")
    _same(set(used), set(witnesses), "Orphaned witness inventory")
    for wid, stages in used.items():
        _same(stages, set(witnesses[wid]["stages"]), "Witness occurrence-stage reference completeness")
    del witnesses
    pr = _index(_rows(a["files"]["analysis/queries.jsonl"], limits), lambda r: (r["model_id"], _query_id(sha, r)), "parent model-query")
    expected = {(m, qid) for m in models for qid in cq}
    _same(set(pr), expected, "Complete parent model-query identities")
    _same(pm["model_query_instances"], len(pr), "Parent record count")
    rows = _index(_rows(b["files"]["analysis/objects.jsonl"], limits), lambda r: (r["model_id"], r["query_id"]), "object model-query")
    _same(set(rows), expected, "Complete object model-query identities")
    _same(om["record_counts"]["objects"], len(rows), "Object row count")
    _same(cm["object_binding"]["verified_model_query_instances"], len(rows), "Coverage model-query binding")
    numerical = _index(_rows(b["files"]["analysis/numerical.jsonl"], limits), lambda r: (r["model_id"], r["query_id"]), "numerical model-query")
    _same(set(numerical), {k for k in expected if cq[k[1]]["Relation"] in coverage.lexical.NUMERIC_RELATIONS}, "Numerical record identities")
    _same(om["record_counts"]["numerical"], len(numerical), "Numerical record count")
    queries, objects = [], []
    for model in models:
        for qid, q in cq.items():
            key = model, qid
            p, row = pr[key], rows[key]
            _same(p["schema_version"], parent.VERSION, "Parent record version")
            _same(row["schema_version"], attribution.VERSION, "Object record version")
            _same(row["parent_record_sha256"], _digest(p), "Parent record hash")
            for field in ("input_index", "SubjectEntity", "Relation"):
                _same(p[field], q[field], "Parent query alignment")
                _same(row[field], q[field], "Object query alignment")
            for field in ("score", "parsing_status", "raw_response_sha256", "raw_prediction_count"):
                _same(row[field], p[field], "Parent/object prediction binding")
            score = p["score"]
            for field in ("tp", "total_gt", "total_pred"):
                _count(score[field])
            _require(score["tp"] <= min(score["total_gt"], score["total_pred"]), "Invalid official counts")
            _same([score["SubjectEntity"], score["Relation"]], [q["SubjectEntity"], q["Relation"]], "Score identity")
            _same([score["total_gt"], p["gold_cardinality"], len(row["gold"])], [q["gold_cardinality"]] * 3, "Gold cardinality agreement")
            _same(p["gold_cardinality_bin"], parent.cardinality_bin(q["gold_cardinality"]), "Cardinality bin agreement")
            _same([p["false_positives"], p["false_negatives"]], [score["total_pred"] - score["tp"], score["total_gt"] - score["tp"]], "FP/FN agreement")
            _require(p["parsing_status"] in parent.PARSING and parent._hash(p["raw_response_sha256"]), "Parsing/raw response provenance")
            _require(isinstance(p["parse_error"], str) and p["parse_error"] if p["parsing_status"] == "parse_failure_abstention"
                     else p["parse_error"] is None, "Parsing/error contradiction")
            _same(p["parsing_status"] == "parsed_nonempty", score["total_pred"] > 0, "Parsing/prediction contradiction")
            _same(len(row["predictions"]), score["total_pred"], "Prediction node count")
            _same([n["prediction_index"] for n in row["predictions"]], list(range(score["total_pred"])), "Prediction node ordering")
            _require(len({n["prediction_id"] for n in row["predictions"]}) == score["total_pred"], "Duplicate prediction identity")
            numeric = q["Relation"] in coverage.lexical.NUMERIC_RELATIONS
            allowed = ("official_greedy_matched", "official_greedy_unmatched") if numeric else attribution.STATUSES
            _require(all(n["status"] in allowed and parent._hash(n["prediction_id"]) for n in row["predictions"]), "Prediction attribution contract")
            _same(row["attribution_policy"], attribution.POLICY["numeric_credit" if numeric else "string"], "Attribution policy")
            if numeric:
                n = numerical[key]
                for field in ("input_index", "SubjectEntity", "Relation", "parsing_status", "parent_record_sha256", "raw_response_sha256"):
                    _same(n[field], row[field], "Numerical header agreement")
                _same(n["gold_statuses"], [g["status"] for g in row["gold"]], "Numerical gold attribution")
                _same(n["tp"], score["tp"], "Numerical official credit")
                _numeric_statuses(row, n, score["tp"])
            else:
                _string_statuses(row, score["tp"])
            local = []
            _same([g["gold_group_index"] for g in row["gold"]], list(range(q["gold_cardinality"])), "Gold group ordering")
            for g in row["gold"]:
                _require((qid, g["gold_id"]) in co, "Unexpected gold object")
                cv = co[qid, g["gold_id"]]
                for field in ("gold_group_index", "evidence_object_index", "aliases", "aliases_sha256"):
                    _same(g[field], cv[field], "Cross-model gold alias/identity consistency")
                _require(g["status"] in allowed, "Attribution status/type mismatch")
                outcome = _outcome(g["status"])
                local.append({"schema_version": VERSION, "model_id": model, "input_index": q["input_index"],
                    "SubjectEntity": q["SubjectEntity"], "Relation": q["Relation"],
                    **{k: cv[k] for k in ("query_id", "gold_id", "gold_group_index", "evidence_object_index", "aliases", "aliases_sha256", "coverage_record_sha256")},
                    "attribution_status": g["status"], "outcome": outcome, "parsing_status": p["parsing_status"],
                    "availability": q["availability"], "source_availability": q["source_availability"]["status"],
                    "object_record_sha256": _digest(row),
                    "policies": {name: {**v, "flags": diagnostic_flags(outcome, v)} for name, v in cv["policies"].items()}})
            counts = Counter(o["outcome"] for o in local)
            _require(counts["matched"] <= score["tp"] <= counts["matched"] + counts["ambiguous"], "Attribution/official TP reconciliation")
            objects.extend(local)
            queries.append({"schema_version": VERSION, "model_id": model,
                **{k: q[k] for k in ("input_index", "query_id", "SubjectEntity", "Relation", "gold_cardinality", "gold_ids", "source_availability", "availability")},
                "coverage_query_sha256": q["upstream_record_sha256"], "parent_record_sha256": _digest(p),
                "object_record_sha256": _digest(row), "parsing_status": p["parsing_status"],
                "parse_error": p["parse_error"], "raw_response_sha256": p["raw_response_sha256"],
                "score": score, "false_positives": p["false_positives"], "false_negatives": p["false_negatives"],
                "prediction_attribution_references": [{"prediction_id": n["prediction_id"], "prediction_index": n["prediction_index"], "status": n["status"]} for n in row["predictions"]],
                "attribution_counts": dict(sorted(counts.items())),
                "diagnostic_counts": {policy: {flag: sum(o["policies"][policy]["flags"][flag] is True for o in local)
                    for flag in FLAGS} for policy in POLICIES}})
    return queries, objects, models


def _code():
    root = Path(__file__).parent
    # Fingerprint indirect helpers as well; no dynamic execution whitelist.
    paths = sorted(root.rglob("*.py")) + [root / "_vendor/lm_kbc_2026" / n for n in ("LICENSE", "provenance.json")]
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _checkpoint(inputs, pins, limits):
    result = {}
    for (name, path), expected in zip(asdict(inputs).items(), asdict(pins).values(), strict=True):
        _require(parent._hash(expected), "Malformed trusted fingerprint")
        result[name] = _fingerprint(path, limits.compressed)
        _same(result[name]["sha256"], expected, "Trusted input fingerprint mismatch")
    return result


def _build(inputs, pins, limits):
    _require(isinstance(inputs, Inputs) and isinstance(pins, Pins) and isinstance(limits, Limits), "Explicit Inputs/Pins/Limits required")
    _require(all(type(v) is int and v > 0 for v in asdict(limits).values()), "Invalid resource limits")
    snapshot, code = _checkpoint(inputs, pins, limits), _code()
    with tempfile.TemporaryDirectory(prefix="rag-join-") as temporary:
        archives, manifests = [], []
        for i, (path, pin, prefix, module, version, files) in enumerate(zip(
            asdict(inputs).values(), asdict(pins).values(), ("analysis/", "analysis/", "coverage/"),
            ("rag_error_analysis.py", "rag_object_diagnostics.py", "rag_validation_coverage.py"),
            (parent.VERSION, attribution.VERSION, coverage.VERSION),
            (parent.OUTPUTS, attribution.FILES, coverage.FILES), strict=True)):
            directory = Path(temporary) / str(i)
            directory.mkdir()
            wanted = {prefix + f for f in (*files, "manifest.json")}
            archive = _unpack(Path(path), pin, directory, wanted, limits)
            # Source snapshots need hashing, not extraction or execution.
            source = ("source_snapshot/" if i < 2 else "") + "src/llm_kbc/" + module
            _require(source in archive["fingerprints"], "Missing archived analysis source")
            archives.append(archive)
            manifests.append(_manifest(archive, prefix, version, files, limits))
        queries, objects, models = _join(*archives, *manifests, limits)
        summary = summarize(queries, objects, models)
        contents = {"queries.jsonl": b"".join(corpus._json_bytes(q) for q in queries),
                    "objects.jsonl": b"".join(corpus._json_bytes(o) for o in objects), "summary.json": corpus._json_bytes(summary)}
        _require(all(len(v) <= limits.member for v in contents.values()), "Output resource limit")
        manifest = {"schema_version": VERSION, "status": "complete", "scope": "retrospective_validation_only",
            "policy": POLICY, "limits": asdict(limits), "trusted_archive_sha256": asdict(pins), "inputs": snapshot,
            "upstream": [{"archive": a["archive"], "payloads": a["fingerprints"], "completion": m} for a, m in zip(archives, manifests, strict=True)],
            "analysis_code": _code(), "environment": {"python": platform.python_version()},
            "verification_scope": POLICY["verification"], "native_evidence_reconstructed": False, "native_tokenizers_replayed": False,
            "outputs": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)} for name, data in contents.items()},
            "limitations": LIMITATIONS}
    _same(_checkpoint(inputs, pins, limits), snapshot, "Inputs changed during processing")
    _same(_code(), code, "Executed code changed during processing")
    return contents, manifest


def _guard(function, *args):
    try:
        return function(*args)
    except DiagnosticError:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, UnicodeError,
            RecursionError, OverflowError, EOFError, tarfile.TarError, zlib.error) as error:
        raise DiagnosticError(f"Invalid/incomplete analytical join: {error}") from error


def analyze(inputs, output, *, pins=Pins(), limits=Limits()):
    """Reconstruct all inputs before reserving a fresh output directory."""
    return _guard(_analyze, inputs, Path(output), pins, limits)


def _analyze(inputs, output, pins, limits):
    output = _safe(output)
    _require(not output.exists() and output.parent.is_dir(), "Output must be fresh; refusing overwrite")
    contents, manifest = _build(inputs, pins, limits)
    _same(_checkpoint(inputs, pins, limits), manifest["inputs"], "Inputs changed before publication")
    output.mkdir()  # Exclusive reservation: concurrent publishers cannot share it.
    for name, content in contents.items():
        corpus._publish(output / name, content)
    for name in FILES:
        _same(_fingerprint(output / name, limits.member), manifest["outputs"][name], "Published payload changed")
    _same(_code(), manifest["analysis_code"], "Code changed during publication")
    _same(_checkpoint(inputs, pins, limits), manifest["inputs"], "Inputs changed during publication")
    corpus._publish(output / "manifest.json", corpus._json_bytes(manifest))
    return manifest


def verify(inputs, output, *, pins=Pins(), limits=Limits()):
    """Rebuild the analytical join from trusted archives, rejecting rehashed edits."""
    return _guard(_verify, inputs, Path(output), pins, limits)


def _verify(inputs, output, pins, limits):
    output = _safe(output)
    _require(output.is_dir() and {p.name for p in output.iterdir()} == {*FILES, "manifest.json"}, "Incomplete/unexpected output inventory")
    contents, manifest = _build(inputs, pins, limits)
    for name, data in {**contents, "manifest.json": corpus._json_bytes(manifest)}.items():
        path = _safe(output / name)
        _same(_fingerprint(path, limits.member), {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)},
              "Analytical-join semantic reconstruction mismatch: " + name)
    _same(_checkpoint(inputs, pins, limits), manifest["inputs"], "Inputs changed during verification")
    _same(_code(), manifest["analysis_code"], "Code changed during verification")
    return {"verification": POLICY["verification"], "manifest": manifest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prediction-archive", "object-archive", "coverage-archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name, default in asdict(Pins()).items():
        parser.add_argument("--" + name + "-sha256", default=default, help="Explicit externally trusted archive SHA256")
    parser.add_argument("--verify", action="store_true", help="Reconstruct from original analytical archives")
    args = parser.parse_args(argv)
    try:
        function = verify if args.verify else analyze
        function(Inputs(args.prediction_archive, args.object_archive, args.coverage_archive), args.output,
                 pins=Pins(args.prediction_sha256, args.objects_sha256, args.coverage_sha256))
    except DiagnosticError as error:
        parser.error(str(error))
    print("Verified analytical join" if args.verify else "Completed retrospective analytical join")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
