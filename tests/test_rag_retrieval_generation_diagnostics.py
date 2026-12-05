"""Synthetic archive contracts and independent join/denominator expectations."""

import copy
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from llm_kbc import rag_retrieval_generation_diagnostics as diag
from llm_kbc._vendor.lm_kbc_2026 import evaluate as official


def encoded(value):
    return diag.corpus._json_bytes(value)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fp(data):
    return {"sha256": sha(data), "bytes": len(data)}


def lines(rows):
    return b"".join(encoded(r) for r in rows)


def packed(files, *, names=None, special=None):
    files = dict(files)
    files["SHA256SUMS"] = "".join(f"{sha(b)}  ./{n}\n" for n, b in sorted(files.items())).encode()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for n, b in sorted(files.items()):
            member = tarfile.TarInfo(names(n) if names else n)
            member.size = len(b)
            archive.addfile(member, io.BytesIO(b))
        if special:
            archive.addfile(special)
    return gzip.compress(stream.getvalue(), mtime=0)


def fixture_records():
    return [
        ("Subject One", "countryLandBordersCountry", [["Alpha Name"], ["Bravo Name"]], "Alpha Name", [["Alpha Name"], []]),
        ("Subject Two", "personHasCityOfDeath", [["Charlie Name"]], "Charlie Name", [[], ["Charlie Name"]]),
        ("Subject Empty", "awardWonBy", [], "irrelevant", [["Wrong Name"], []]),
        ("Subject Numeric", "hasArea", [["100"]], "105", [["100"], []]),
    ]


class Cohort:
    """Independent archive builder; explicit resealing exercises cross-bindings."""

    def __init__(self, root, records=None, *, text_stages=None):
        self.root, self.models = root, ["synthetic/model-A", "synthetic/model-B"]
        self.gold_sha = "a" * 64
        self.cq, self.co, self.ws, self.pr, self.ob, self.nr = [], [], [], [], [], []
        for index, (subject, relation, groups, text, predictions) in enumerate(records or fixture_records(), 1):
            label = {"SubjectEntity": subject, "Relation": relation, "ObjectEntities": groups}
            evidence = {}
            for stage_index, stage in enumerate(diag.STAGES):
                value = text_stages[index - 1][stage_index] if text_stages else text
                kind = "raw_body" if stage_index == 0 else "cleaned_body" if stage_index == 1 else "passage_body"
                evidence[stage] = [] if value is None else [diag.coverage._unit(kind, value,
                    {"doc_id": f"doc-{index}", "page_id": index, "revision_id": str(100 + index),
                     "passage_id": f"passage-{index}-{sha(value.encode())[:8]}"})]
            objs, witnesses = diag.coverage.match_query(label, self.gold_sha, evidence)
            qid = diag._query_id(self.gold_sha, label)
            self.co.extend(objs)
            self.ws.extend(witnesses)
            self.cq.append({"input_index": index, "query_id": qid, "SubjectEntity": subject, "Relation": relation,
                "gold_cardinality": len(groups), "gold_ids": [g["gold_id"] for g in objs],
                "source_availability": {"status": "available", "candidate_page_ids": [index]},
                "stages": {s: {"availability": "verified_nonempty" if evidence[s] else "verified_empty",
                    "units": [{k: v for k, v in u.items() if k != "text"} for u in evidence[s]], "positions": {}} for s in diag.STAGES},
                "heading_title_units": []})
            for mi, model in enumerate(self.models):
                values = predictions[mi]
                score = official.evaluate_per_sr_pair([dict(label, ObjectEntities=values)], [label], official.RELATION_TYPE)[0]
                nodes = diag.attribution._prediction_nodes(values, official, qid, model, "b" * 64, "c" * 64)
                result = (diag.attribution.numerical_diagnostics(groups, [n["value"] for n in nodes], relation, official)
                          if relation in diag.coverage.lexical.NUMERIC_RELATIONS else
                          diag.attribution.string_attribution(groups, [n["value"] for n in nodes], official))
                parsing = "parsed_nonempty" if values else "parse_failure_abstention" if mi == 1 and index == 1 else "parsed_empty"
                p = {"schema_version": diag.parent.VERSION, "model_id": model, "input_index": index,
                     "SubjectEntity": subject, "Relation": relation, "score": score,
                     "gold_cardinality": len(groups), "gold_cardinality_bin": diag.parent.cardinality_bin(len(groups)),
                     "false_positives": score["total_pred"] - score["tp"],
                     "false_negatives": score["total_gt"] - score["tp"], "raw_prediction_count": len(values),
                     "raw_response_sha256": "d" * 64, "parsing_status": parsing,
                     "parse_error": "malformed JSON" if parsing == "parse_failure_abstention" else None}
                self.pr.append(p)
                header = {k: p[k] for k in ("model_id", "input_index", "SubjectEntity", "Relation", "parsing_status", "raw_response_sha256")}
                header.update(schema_version=diag.attribution.VERSION, query_id=qid, parent_record_sha256=diag._digest(p))
                gs = [{**{k: g[k] for k in ("gold_group_index", "evidence_object_index", "gold_id", "aliases", "aliases_sha256")}, "status": status}
                      for g, status in zip(objs, result["gold_statuses"], strict=True)]
                for n, status in zip(nodes, result["prediction_statuses"], strict=True):
                    n["status"] = status
                numeric = relation in diag.coverage.lexical.NUMERIC_RELATIONS
                self.ob.append({**header, "score": score, "gold": gs, "predictions": nodes, "raw_prediction_count": len(values),
                    "attribution_policy": diag.attribution.POLICY["numeric_credit" if numeric else "string"],
                    "compatibility_edges": result.get("compatibility_edges"), "witness": result.get("witness")})
                if numeric:
                    self.nr.append({**header, **result})
        self.pm = {"schema_version": diag.parent.VERSION, "policy_version": diag.parent.POLICY,
            "scope": "retrospective_validation_only", "status": "complete", "model_order": self.models,
            "unique_dataset_queries": len(self.cq), "model_query_instances": len(self.pr),
            "inputs": {"gold": {"sha256": self.gold_sha, "bytes": 100}, "bundle": {"sha256": "b" * 64, "bytes": 12},
                       "checksum": {"sha256": "c" * 64, "bytes": 10}},
            "expected_inputs": {"gold_sha256": self.gold_sha, "bundle_sha256": "b" * 64,
                "records_per_model": len(self.cq), "experiment_source_commit": "e" * 40,
                "packing_identity_sha256": "f" * 64, "tolerance": .05},
            "evaluator": json.loads((Path(diag.__file__).parent / "_vendor/lm_kbc_2026/provenance.json").read_bytes()),
            "experiments": {m: {"experiment_identity_sha256": "c" * 64,
                "model_profile": {"model": m, "revision": "e" * 40},
                "archive": {"payloads": {"inference/predictions.jsonl": {"sha256": "d" * 64, "bytes": 10}}},
                "packing_identity_sha256": "f" * 64, "source": {"commit": "e" * 40, "working_tree_dirty": True}} for m in self.models}}
        self.om = {"schema_version": diag.attribution.VERSION, "status": "complete", "scope": "retrospective_validation_only",
            "policy": diag.attribution.POLICY, "identity_schema": diag.attribution.IDENTITY_VERSION,
            "model_order": self.models, "record_counts": {"objects": len(self.ob), "numerical": len(self.nr)},
            "evaluator": self.pm["evaluator"], "official_tolerance": .05,
            "historical_inference_source_commit": "e" * 40, "packing_identity_sha256": "f" * 64,
            "historical_working_tree_dirty": dict.fromkeys(self.models, True)}
        self.cm = {"schema_version": diag.coverage.VERSION, "status": "complete", "scope": "full_validation",
            "policy": diag.coverage.POLICY, "packing_identity_sha256": "f" * 64,
            "historical_source": {"commit": "e" * 40, "files": {}},
            "selected_query_ids": [q["query_id"] for q in self.cq],
            "verification": {"native_artifact_readers": True, "native_tokenizers_replayed": False,
                "preprocessing_reconstructed": True, "ranking_reconstruction": "integrity-only-no-alternative-retrieval"}}

    def save(self):
        payloads = []
        for i, (prefix, module, manifest, records) in enumerate(zip(
                ("analysis/", "analysis/", "coverage/"),
                ("rag_error_analysis.py", "rag_object_diagnostics.py", "rag_validation_coverage.py"),
                (self.pm, self.om, self.cm),
                ({"queries.jsonl": self.pr}, {"objects.jsonl": self.ob, "numerical.jsonl": self.nr},
                 {"queries.jsonl": self.cq, "objects.jsonl": self.co, "witnesses.jsonl": self.ws}), strict=True)):
            files = {prefix + k: lines(v) for k, v in records.items()}
            files[prefix + "summary.json"] = encoded({"fixture": True})
            source = b"# archived synthetic source, never executed\n"
            files[("source_snapshot/" if i < 2 else "") + "src/llm_kbc/" + module] = source
            manifest["analysis_code"] = {"git_head": getattr(self, "execution_heads", ("1" * 40,) * 3)[i],
                                         "files_sha256": {module: sha(source)}}
            manifest["outputs"] = {n.removeprefix(prefix): fp(b) for n, b in files.items() if n.startswith(prefix)}
            if i == 1:
                manifest["inputs"] = {**self.pm["inputs"], "parent_archive": fp(payloads[0]),
                    **{"parent/" + n.removeprefix("analysis/"): fp(b) for n, b in self.saved[0].items() if n.startswith("analysis/")}}
                manifest["expected_inputs"] = {**{k: self.pm["expected_inputs"][k] for k in ("gold_sha256", "bundle_sha256", "records_per_model")},
                    "archive_sha256": sha(payloads[0]), "parent_queries_sha256": self.pm["outputs"]["queries.jsonl"]["sha256"],
                    "parent_summary_sha256": self.pm["outputs"]["summary.json"]["sha256"]}
                manifest["parent_execution_git_head"] = self.pm["analysis_code"]["git_head"]
                manifest["experiments"] = {m: {**{k: p[k] for k in ("model_profile", "experiment_identity_sha256")},
                    "prediction_file": p["archive"]["payloads"]["inference/predictions.jsonl"],
                    "parent_experiment_sha256": diag._digest(p)} for m, p in self.pm["experiments"].items()}
            if i == 2:
                manifest["inputs"] = {"gold": self.pm["inputs"]["gold"], "object_archive": fp(payloads[1])}
                manifest["object_binding"] = {"archive_sha256": sha(payloads[1]),
                    "objects_sha256": self.om["outputs"]["objects.jsonl"]["sha256"],
                    "model_order": self.models, "historical_working_tree_dirty": self.om["historical_working_tree_dirty"],
                    "verified_model_query_instances": len(self.ob)}
            files[prefix + "manifest.json"] = encoded(manifest)
            if i == 0:
                self.saved = []
            self.saved.append(files)
            payloads.append(packed(files, names=(lambda n: "./" + n) if i == 2 else None))
        paths = [self.root / (str(i) + ".tar.gz") for i in range(3)]
        for path, data in zip(paths, payloads, strict=True):
            path.write_bytes(data)
        self.inputs, self.pins = diag.Inputs(*paths), diag.Pins(*(sha(b) for b in payloads))
        return self.inputs, self.pins


@pytest.fixture
def cohort(tmp_path):
    c = Cohort(tmp_path)
    c.save()
    return c


def execute(c, name="output"):
    root = c.root / name
    manifest = diag.analyze(c.inputs, root, pins=c.pins)
    return root, manifest, json.loads((root / "summary.json").read_bytes())


def test_complete_join_and_hand_calculated_rates(cohort):
    root, manifest, summary = execute(cohort)
    assert (summary["unique_queries"], summary["unique_gold_groups"], summary["model_query_instances"], summary["model_gold_instances"]) == (4, 4, 8, 8)
    model = summary["models"][cohort.models[0]]["overall"]
    assert model["empty_gold_queries"] == 1
    p = model["policies"]["string_aliases"]["cohort"]
    assert p["matching_given_covered"] == {"numerator": 1, "denominator": 2, "micro": .5,
        "query_macro": .5, "contributing_queries": 2, "eligible": 2, "ambiguous_attribution": 0}
    assert p["packed_given_unmatched"]["numerator"] == 1
    assert p["packed_given_unmatched"]["denominator"] == 2
    assert p["matching_given_absent"]["denominator"] == 1
    assert p["matching_given_ambiguous_only"]["micro"] is None
    assert p["flags"]["unmatched_with_packed"]["denominator"] == 3
    assert manifest["native_evidence_reconstructed"] is False
    assert diag.verify(cohort.inputs, root, pins=cohort.pins)["verification"] == diag.POLICY["verification"]
    q = [json.loads(line) for line in (root / "queries.jsonl").read_bytes().splitlines()]
    assert q[2]["false_positives"] == 1 and q[2]["gold_cardinality"] == 0
    assert q[4]["parsing_status"] == "parse_failure_abstention" and q[1]["parsing_status"] == "parsed_empty"
    assert q[2]["prediction_attribution_references"]


def test_numeric_policies_remain_distinct(cohort):
    _, _, s = execute(cohort)
    policies = s["models"][cohort.models[0]]["overall"]["policies"]
    exact, tolerance = [policies[p]["cohort"] for p in ("numeric_exact_primary", "numeric_tolerance_primary")]
    assert exact["flags"]["matched_without_packed"]["numerator"] == 1
    assert tolerance["flags"]["matched_with_packed"]["numerator"] == 1
    assert exact["matching_given_covered"]["micro"] is None


def test_ambiguous_attribution_not_assigned(tmp_path):
    c = Cohort(tmp_path, [("Ambiguous Subject", "awardWonBy", [["Shared Name"], ["Shared Name"]], "Shared Name", [["Shared Name"], []])])
    c.save()
    root, _, s = execute(c)
    rows = [json.loads(line) for line in (root / "objects.jsonl").read_bytes().splitlines()]
    assert rows[0]["outcome"] == rows[1]["outcome"] == "ambiguous"
    assert all(v is None for v in rows[0]["policies"]["string_aliases"]["flags"].values())
    metric = s["models"][c.models[0]]["overall"]["policies"]["string_aliases"]["cohort"]["matching_given_ambiguous_only"]
    assert metric["eligible"] == metric["ambiguous_attribution"] == 2
    assert metric["denominator"] == 0 and metric["micro"] is None


def test_primary_alias_ambiguity_and_unsupported(tmp_path):
    c = Cohort(tmp_path, [("Names", "awardWonBy", [["Original Name", "Other Name"], ["May"], ["!!!"]], "Other Name May", [[], []])])
    c.save()
    root, _, s = execute(c)
    rows = [json.loads(line) for line in (root / "objects.jsonl").read_bytes().splitlines()][:3]
    assert rows[0]["policies"]["string_primary"]["pattern"] == "00000"
    assert rows[0]["policies"]["string_aliases"]["pattern"] == "11111"
    assert rows[1]["policies"]["string_aliases"]["stages"][diag.STAGES[-1]]["status"] == "ambiguous_only"
    assert rows[2]["policies"]["string_aliases"]["stages"][diag.STAGES[-1]]["status"] == "unsupported"
    assert rows[2]["policies"]["numeric_exact_primary"]["stages"][diag.STAGES[-1]]["status"] == "not_applicable"
    p = s["models"][c.models[0]]["overall"]["policies"]["string_aliases"]["cohort"]
    assert (p["accounting"]["eligible"], p["accounting"]["unsupported"]) == (2, 1)


def test_nonmonotone_early_stages_and_overlapping_flags(tmp_path):
    c = Cohort(tmp_path, [("Losses", "awardWonBy", [["Alpha Name"]], "", [[], []])],
               text_stages=[("Alpha Name", "unrelated", "Alpha Name", None, None)])
    c.save()
    root, _, s = execute(c)
    p = json.loads((root / "objects.jsonl").read_bytes().splitlines()[0])["policies"]["string_aliases"]
    assert p["pattern"] == "10100"
    assert p["flags"]["unmatched_raw_cleaned_loss"] and p["flags"]["unmatched_eligible_retrieved_loss"]
    cohort, available = [s["models"][c.models[0]]["overall"]["policies"]["string_aliases"][k] for k in ("cohort", "evidence_available")]
    assert cohort["packed_given_unmatched"]["denominator"] == 1
    assert available["packed_given_unmatched"]["denominator"] == 0
    loss = "eligible_passages->frozen_retrieved"
    assert cohort["transitions"][loss]["incidence"]["micro"] == 1
    assert available["transitions"][loss]["incidence"]["micro"] is None


def test_micro_differs_from_query_macro(tmp_path):
    records = [("One", "awardWonBy", [["Alpha Name"], ["Bravo Name"], ["Charlie Name"]], "Alpha Name Bravo Name Charlie Name", [["Alpha Name"], []]),
               ("Two", "awardWonBy", [["Delta Name"]], "Delta Name", [["Delta Name"], []])]
    c = Cohort(tmp_path, records)
    c.save()
    _, _, s = execute(c)
    m = s["models"][c.models[0]]["overall"]["policies"]["string_aliases"]["cohort"]["matching_given_covered"]
    assert (m["numerator"], m["denominator"], m["micro"], m["query_macro"], m["contributing_queries"]) == (2, 4, .5, 2 / 3, 2)
    assert "relation_cardinality/awardWonBy/2-5" in s["models"][c.models[0]]


@pytest.mark.parametrize("mutation", [
    lambda c: c.pr.append(copy.deepcopy(c.pr[0])),
    lambda c: c.pr.pop(),
    lambda c: c.ob.append(copy.deepcopy(c.ob[0])),
    lambda c: c.ob.pop(),
    lambda c: c.co.append(copy.deepcopy(c.co[0])),
    lambda c: c.co.pop(),
    lambda c: c.cq.append(copy.deepcopy(c.cq[0])),
    lambda c: c.ob[0]["gold"][0].update(aliases=["Changed"]),
    lambda c: c.ob[0]["gold"][0].update(aliases_sha256="0" * 64),
    lambda c: c.ob[0].update(parent_record_sha256="0" * 64),
    lambda c: c.ob[0].update(raw_response_sha256="0" * 64),
    lambda c: c.ob[0].update(parsing_status="parsed_empty"),
    lambda c: c.ob[0]["score"].update(tp=0),
    lambda c: c.ob[0]["gold"][0].update(gold_group_index=1),
    lambda c: c.co[0].update(gold_id="0" * 64),
    lambda c: c.co[0].update(evidence_object_index=0),
    lambda c: c.cq[0]["stages"][diag.STAGES[0]].update(availability="unverifiable"),
    lambda c: c.cq[0]["stages"][diag.STAGES[2]].update(units=[]),
    lambda c: c.nr[0].update(tp=0),
    lambda c: c.ws.append(copy.deepcopy(c.ws[0])),
    lambda c: c.ws.pop(),
    lambda c: c.pm["expected_inputs"].update(packing_identity_sha256="0" * 64),
    lambda c: c.cm["historical_source"].update(commit="0" * 40),
    lambda c: c.pm["evaluator"].update(commit="0" * 40),
])
def test_resealed_input_contradictions_rejected(cohort, mutation):
    mutation(cohort)
    cohort.save()
    with pytest.raises(diag.DiagnosticError):
        execute(cohort)
    assert not (cohort.root / "output/manifest.json").exists()


@pytest.mark.parametrize("target", ["objects.jsonl", "queries.jsonl", "summary.json", "manifest.json"])
def test_rehashed_output_tampering_rejected(cohort, target):
    root, manifest, _ = execute(cohort)
    if target.endswith("jsonl"):
        rows = [json.loads(line) for line in (root / target).read_bytes().splitlines()]
        rows[0]["invented"] = True
        data = lines(rows)
    else:
        value = json.loads((root / target).read_bytes())
        value["invented"] = True
        data = encoded(value)
    (root / target).write_bytes(data)
    if target != "manifest.json":
        manifest["outputs"][target] = fp(data)
        (root / "manifest.json").write_bytes(encoded(manifest))
    with pytest.raises(diag.DiagnosticError, match="semantic reconstruction"):
        diag.verify(cohort.inputs, root, pins=cohort.pins)


def test_deterministic_replay_and_preserved_inputs(cohort):
    before = [p.read_bytes() for p in vars(cohort.inputs).values()]
    a, _, _ = execute(cohort, "first")
    b, _, _ = execute(cohort, "second")
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()}
    assert [p.read_bytes() for p in vars(cohort.inputs).values()] == before
    with pytest.raises(diag.DiagnosticError, match="refusing overwrite"):
        diag.analyze(cohort.inputs, a, pins=cohort.pins)


def test_hash_seed_replay(cohort):
    results = []
    for seed in ("3", "97"):
        output = cohort.root / ("seed" + seed)
        args = [sys.executable, "-B", "-m", "llm_kbc.rag_retrieval_generation_diagnostics"]
        for name, value in vars(cohort.inputs).items():
            args += ["--" + name.replace("_", "-"), str(value)]
        for name, value in vars(cohort.pins).items():
            args += ["--" + name + "-sha256", value]
        args += ["--output", str(output)]
        subprocess.run(args, env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONDONTWRITEBYTECODE": "1"}, check=True, capture_output=True)
        results.append({p.name: p.read_bytes() for p in output.iterdir()})
    assert results[0] == results[1]


def test_interruption_never_completes(cohort, monkeypatch):
    original = diag.corpus._publish
    def interrupt(path, data):
        if path.name == "objects.jsonl":
            raise OSError("simulated interruption")
        original(path, data)
    monkeypatch.setattr(diag.corpus, "_publish", interrupt)
    with pytest.raises(diag.DiagnosticError, match="interruption"):
        execute(cohort)
    assert not (cohort.root / "output/manifest.json").exists()
    with pytest.raises(diag.DiagnosticError):
        diag.verify(cohort.inputs, cohort.root / "output", pins=cohort.pins)


def test_concurrent_publication(cohort):
    outcomes = []
    barrier = threading.Barrier(2)
    def run():
        barrier.wait()
        try:
            execute(cohort)
            outcomes.append("success")
        except diag.DiagnosticError:
            outcomes.append("refused")
    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(outcomes) == ["refused", "success"]
    diag.verify(cohort.inputs, cohort.root / "output", pins=cohort.pins)


def test_changes_during_publication_block_completion(cohort, monkeypatch):
    original = diag.corpus._publish
    def change(path, data):
        original(path, data)
        if path.name == "queries.jsonl":
            cohort.inputs.coverage_archive.write_bytes(b"changed")
    monkeypatch.setattr(diag.corpus, "_publish", change)
    with pytest.raises(diag.DiagnosticError):
        execute(cohort)
    assert not (cohort.root / "output/manifest.json").exists()


def unpack(tmp_path, data, limits=diag.Limits()):
    path = tmp_path / "archive.tar.gz"
    path.write_bytes(data)
    staging = Path(tempfile.mkdtemp(dir=tmp_path))
    return diag._unpack(path, sha(data), staging, {"value"}, limits)


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/../escape", "a//b", "C:/escape", "a\\b", "CON", "name.", "././value", "x\x01"])
def test_unsafe_archive_paths(tmp_path, name):
    with pytest.raises(diag.DiagnosticError):
        unpack(tmp_path, packed({name: b"data", "value": b"ok"}))


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE, tarfile.CHRTYPE, tarfile.GNUTYPE_LONGNAME, tarfile.XGLTYPE])
def test_unsupported_archive_types(tmp_path, kind):
    member = tarfile.TarInfo("unsafe")
    member.type, member.linkname = kind, "value"
    with pytest.raises((diag.DiagnosticError, tarfile.TarError)):
        unpack(tmp_path, packed({"value": b"ok"}, special=member))


def test_archive_alias_and_checksum_corruption(tmp_path):
    with pytest.raises(diag.DiagnosticError, match="Duplicate/aliased"):
        unpack(tmp_path, packed({"value": b"ok", "./value": b"ok"}))
    data = packed({"value": b"ok"})
    raw = gzip.decompress(data).replace(sha(b"ok").encode(), b"0" * 64)
    with pytest.raises(diag.DiagnosticError, match="checksum"):
        unpack(tmp_path, gzip.compress(raw))


@pytest.mark.parametrize("field,value", [("compressed", 2), ("expanded", 600), ("member", 1), ("entries", 1), ("metadata", 1)])
def test_resource_bounds(tmp_path, field, value):
    with pytest.raises(diag.DiagnosticError):
        unpack(tmp_path, packed({"value": b"ok"}), replace(diag.Limits(), **{field: value}))


def test_bounded_pax_and_metadata(tmp_path):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name, data in {"value": b"ok", "SHA256SUMS": f"{sha(b'ok')}  value\n".encode()}.items():
            info = tarfile.TarInfo(name)
            info.pax_headers = {"mtime": "123.5"}
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    assert unpack(tmp_path, gzip.compress(stream.getvalue()))["fingerprints"]["value"] == fp(b"ok")
    with pytest.raises(diag.DiagnosticError):
        diag._pax(b"999 key=value\n")


def test_trusted_hash_invalid_and_cli_errors(cohort, capsys):
    for pin in ("not-a-hash", "0" * 64):
        with pytest.raises(diag.DiagnosticError):
            diag.analyze(cohort.inputs, cohort.root / "no", pins=replace(cohort.pins, coverage=pin))
    with pytest.raises(SystemExit) as error:
        diag.main(["--prediction-archive", str(cohort.inputs.prediction_archive), "--object-archive", str(cohort.inputs.object_archive),
                   "--coverage-archive", str(cohort.inputs.coverage_archive), "--output", str(cohort.root / "cli")])
    assert error.value.code == 2 and "Traceback" not in capsys.readouterr().err


def test_executed_repository_helpers_fingerprinted(cohort):
    executed = set()
    root = Path(diag.__file__).parent
    def profile(frame, event, arg):
        if event == "call" and frame.f_code.co_filename.startswith(str(root)):
            executed.add(Path(frame.f_code.co_filename).relative_to(root).as_posix())
    sys.setprofile(profile)
    try:
        execute(cohort)
    finally:
        sys.setprofile(None)
    assert executed and executed <= diag._code().keys()
    assert "candidate_audit.py" in diag._code()


def test_jsonl_errors_and_bounds(tmp_path):
    path = tmp_path / "records"
    for data in (b'{"a":1,"a":2}\n', b'{"a":NaN}\n', b'{"a":1e999}\n', b'[]\n', b'\n', b'{broken\n'):
        path.write_bytes(data)
        with pytest.raises((diag.DiagnosticError, ValueError)):
            list(diag._rows(path, diag.Limits()))
    path.write_bytes(b'{}\n{}\n')
    with pytest.raises(diag.DiagnosticError):
        list(diag._rows(path, replace(diag.Limits(), records=1)))
    with pytest.raises(diag.DiagnosticError):
        list(diag._rows(path, replace(diag.Limits(), line=2)))


@pytest.mark.parametrize("gold,text,exact,tolerant", [("0", "0", True, True),
    ("0", "0.01", False, False), ("-100", "-105", False, True),
    ("100", "105.00000000000000000000001", False, False), ("100", "95", False, True),
    ("1e3", "1000", None, None)])
def test_numeric_edge_contracts_are_consumed_not_redefined(tmp_path, gold, text, exact, tolerant):
    c = Cohort(tmp_path, [("Numeric", "hasArea", [[gold]], text, [[], []])])
    c.save()
    root, _, _ = execute(c)
    p = json.loads((root / "objects.jsonl").read_bytes().splitlines()[0])["policies"]
    for name, expected in (("numeric_exact_primary", exact), ("numeric_tolerance_primary", tolerant)):
        assert p[name]["eligible"] == (expected is not None)
        assert p[name]["pattern"] == (str(int(expected)) * 5 if expected is not None else None)


def test_numeric_alias_sensitivity(tmp_path):
    c = Cohort(tmp_path, [("Numeric aliases", "hasArea", [["100", "101"]], "101", [[], []])])
    c.save()
    root, _, _ = execute(c)
    p = json.loads((root / "objects.jsonl").read_bytes().splitlines()[0])["policies"]
    assert p["numeric_exact_primary"]["pattern"] == "00000"
    assert p["numeric_exact_aliases"]["pattern"] == "11111"
    assert p["numeric_tolerance_primary"]["pattern"] == "11111"


@pytest.mark.parametrize("mutation", [
    lambda c: c.co[0]["policies"]["string_aliases"]["stages"][diag.STAGES[4]].update(status="absent", covered=False),
    lambda c: c.co[0]["policies"]["string_aliases"]["stages"][diag.STAGES[2]].update(witness_ids=[], status="absent", covered=False),
    lambda c: c.co[0]["policies"]["string_aliases"].update(eligible=False),
    lambda c: c.co[0]["policies"]["string_aliases"].update(pattern="00000"),
    lambda c: c.co[0]["policies"]["string_aliases"]["stages"][diag.STAGES[4]].update(witness_ids=[]),
    lambda c: c.co[0]["policies"]["string_aliases"]["stages"][diag.STAGES[0]].update(witness_ids=["unknown"]),
    lambda c: c.pr[0].update(gold_cardinality_bin="101+"),
    lambda c: c.ob[0]["gold"][0].update(status="official_greedy_matched"),
    lambda c: c.ob[0]["predictions"][0].update(status="invented"),
    lambda c: c.pr[0].update(parse_error="error on successful parse"),
    lambda c: c.cq[0].update(input_index=2),
    lambda c: c.cm["verification"].update(native_tokenizers_replayed=True),
])
def test_resealed_policy_occurrence_and_parsing_contradictions(cohort, mutation):
    mutation(cohort)
    cohort.save()
    with pytest.raises(diag.DiagnosticError):
        execute(cohort)
    assert not (cohort.root / "output/manifest.json").exists()


def test_all_empty_gold_queries_retained(tmp_path):
    c = Cohort(tmp_path, [("Empty", "awardWonBy", [], "none", [[], []])])
    c.save()
    _, _, s = execute(c)
    assert s["unique_queries"] == 1 and s["model_query_instances"] == 2 and s["model_gold_instances"] == 0
    g = s["models"][c.models[0]]["overall"]
    assert g["queries"] == g["empty_gold_queries"] == 1
    assert g["policies"]["string_aliases"]["cohort"]["packed_given_matched"]["micro"] is None


def test_production_sized_member_allowed_without_old_reader(tmp_path):
    data = b"x" * (65 * 1024 ** 2)
    result = unpack(tmp_path, packed({"value": data}))
    assert result["fingerprints"]["value"] == fp(data)


def test_unchanged_ordered_aliases_unicode_and_duplicates(tmp_path):
    aliases = ["Caf\u00e9 Label", "Other Label", "Caf\u00e9 Label"]
    c = Cohort(tmp_path, [("\u6771\u4eac Subject", "awardWonBy", [aliases], "Caf\u00e9 Label", [["Cafe Label"], []])])
    c.save()
    root, _, _ = execute(c)
    obj = json.loads((root / "objects.jsonl").read_bytes().splitlines()[0])
    assert obj["aliases"] == aliases
    assert obj["policies"]["string_aliases"]["pattern"] == "11111"
    c.ob[0]["gold"][0]["aliases"] = list(reversed(aliases[:2]))
    c.ob[0]["gold"][0]["aliases_sha256"] = diag._digest(c.ob[0]["gold"][0]["aliases"])
    c.save()
    with pytest.raises(diag.DiagnosticError):
        execute(c, "changed")


def rewrite_witness(c, witness, **changes):
    """Coherently reseal an observation and every policy reference to it."""
    old = witness["witness_id"]
    witness.update(changes)
    witness["witness_id"] = "witness-" + diag._digest({k: v for k, v in witness.items()
        if k not in ("witness_id", "stages", "stage_positions")})
    for obj in c.co:
        for policy in obj["policies"].values():
            for state in policy["stages"].values():
                state["witness_ids"] = [witness["witness_id"] if w == old else w for w in state["witness_ids"]]


def replace_coverage(c, evidence, headings=()):
    """Build genuine upstream records for the first synthetic query."""
    query = c.cq[0]
    qid = query["query_id"]
    label = {k: query[k] for k in ("SubjectEntity", "Relation")}
    label["ObjectEntities"] = [o["aliases"] for o in c.co if o["query_id"] == qid]
    objects, witnesses = diag.coverage.match_query(label, c.gold_sha, evidence, headings)
    c.co = objects + [o for o in c.co if o["query_id"] != qid]
    c.ws = witnesses + [w for w in c.ws if w["query_id"] != qid]
    query["stages"] = {s: {"availability": "verified_nonempty" if any(u["text"].strip() for u in us)
                          else "verified_empty", "units": [{k: v for k, v in u.items() if k != "text"}
                                                           for u in us], "positions": {}} for s, us in evidence.items()}
    query["heading_title_units"] = [{k: v for k, v in u.items() if k != "text"} for u in headings]


@pytest.mark.parametrize("case", ["string-swap", "prediction-status", "graph-edge", "matching-witness",
    "eligible-aliases", "alias-omission", "alias-ambiguity", "alias-inventory", "nonempty-without-units",
    "empty-with-passages", "heading-channel", "model-identity", "mutable-revision", "mutable-source"])
def test_remediation_rehashed_contradictions(tmp_path, case):
    records = [("Audit", "awardWonBy", [["Alpha Name"], ["Bravo Name"], ["May"]],
                "Alpha Name Bravo Name May", [["Alpha Name", "Bravo Name"], []])]
    c = Cohort(tmp_path, records)
    obj, row = c.co[0], c.ob[0]
    if case == "string-swap":
        row["gold"][0]["status"], row["gold"][2]["status"] = "definitely_unmatched", "definitely_matched"
    elif case == "prediction-status":
        row["predictions"][0]["status"] = "definitely_unmatched"
    elif case == "graph-edge":
        row["compatibility_edges"].pop()
    elif case == "matching-witness":
        row["witness"]["pairs"][0]["gold_group_index"] = 2
    elif case in ("eligible-aliases", "alias-omission"):
        policy = obj["policies"]["string_aliases"]
        eligible = case == "alias-omission"
        policy.update(eligible=eligible, pattern="00000" if eligible else None)
        for state in policy["stages"].values():
            state.update(eligible=eligible, status="absent" if eligible else "unsupported",
                         covered=False, witness_ids=[], excluded_observation=False)
    elif case == "alias-ambiguity":
        for witness in c.ws:
            if witness["gold_id"] == c.co[2]["gold_id"]:
                rewrite_witness(c, witness, ambiguity_reasons=[])
        for policy in c.co[2]["policies"].values():
            for state in policy["stages"].values():
                if state["status"] == "ambiguous_only":
                    state.update(status="covered", covered=True)
            if policy["eligible"]:
                policy["pattern"] = "11111"
    elif case == "alias-inventory":
        obj["alias_inventory"][0]["eligible"] = False
    elif case == "nonempty-without-units":
        c.cq[0]["stages"][diag.STAGES[-1]]["units"] = []
    elif case == "empty-with-passages":
        c.cq[0]["stages"][diag.STAGES[-1]]["availability"] = "verified_empty"
    elif case == "heading-channel":
        c.cq[0]["stages"][diag.STAGES[0]]["units"][0]["kind"] = "raw_heading"
    elif case == "model-identity":
        c.pm["experiments"][c.models[0]]["model_profile"]["model"] = "other/model"
    elif case == "mutable-revision":
        c.pm["experiments"][c.models[0]]["model_profile"]["revision"] = "main"
    elif case == "mutable-source":
        c.pm["expected_inputs"]["experiment_source_commit"] = "main"
        c.om["historical_inference_source_commit"] = c.cm["historical_source"]["commit"] = "main"
        for p in c.pm["experiments"].values():
            p["source"]["commit"] = "main"
    c.save()  # Recompute dependent manifests, source references and trusted pins.
    with pytest.raises(diag.DiagnosticError):
        execute(c)
    assert not (tmp_path / "output/manifest.json").exists()


@pytest.mark.parametrize("case", ["swapped-gold", "prediction-status", "trace-order", "credit-index", "scan-index", "comparison"])
def test_numeric_recorded_credit_validation(tmp_path, case):
    c = Cohort(tmp_path, [("Two numbers", "hasArea", [["100"], ["200"]], "100 200", [["100"], []])])
    row, trace = c.ob[0], c.nr[0]
    if case == "swapped-gold":
        row["gold"][0]["status"], row["gold"][1]["status"] = "official_greedy_unmatched", "official_greedy_matched"
        trace["gold_statuses"] = [g["status"] for g in row["gold"]]
    elif case == "prediction-status":
        trace["prediction_statuses"][0] = row["predictions"][0]["status"] = "official_greedy_unmatched"
    elif case == "trace-order":
        trace["trace"][0]["prediction_index"] = 1
    elif case == "credit-index":
        trace["trace"][0]["credited_gold_group_index"] = 1
    elif case == "scan-index":
        trace["trace"][0]["examined_gold"][0]["gold_group_index"] = 1
    else:
        trace["trace"][0]["examined_gold"][0]["official_comparison"]["within_tolerance"] = False
    c.save()
    with pytest.raises(diag.DiagnosticError):
        execute(c)
    assert not (tmp_path / "output/manifest.json").exists()


def test_graph_status_validation_exhaustive_small_graphs():
    # Enumerate matchings independently: isolated, forced and varying nodes.
    for mask in range(64):
        edges = [(g, p) for g in range(3) for p in range(2) if mask & (1 << (2 * g + p))]
        matchings = [()]
        for edge in edges:
            matchings += [(*m, edge) for m in list(matchings)
                          if all(g != edge[0] and p != edge[1] for g, p in m)]
        tp = max(map(len, matchings))
        maximal = [m for m in matchings if len(m) == tp]
        statuses = lambda n, side: ["definitely_matched" if all(any(e[side] == i for e in m) for m in maximal)
            else "ambiguous" if any(any(e[side] == i for e in m) for m in maximal)
            else "definitely_unmatched" for i in range(n)]
        row = {"gold": [{"status": s} for s in statuses(3, 0)],
            "predictions": [{"status": s} for s in statuses(2, 1)],
            "compatibility_edges": [{"gold_group_index": g, "prediction_index": p} for g, p in edges],
            "witness": {"role": "non_authoritative_maximum_matching_witness", "pairs":
                [{"gold_group_index": g, "prediction_index": p} for g, p in maximal[-1]]}}
        diag._string_statuses(row, tp)  # Deliberately allow an alternative maximum witness.


@pytest.mark.parametrize("text", ["", " \t\n"])
def test_empty_raw_cleaned_units_are_legitimate(tmp_path, text):
    c = Cohort(tmp_path, [("Empty sources", "awardWonBy", [["Alpha Name"]], "", [[], []])])
    evidence = {s: [] for s in diag.STAGES}
    for stage, kind in zip(diag.STAGES[:2], ("raw_body", "cleaned_body")):
        evidence[stage] = [diag.coverage._unit(kind, text, {"doc_id": "empty-doc", "page_id": 1, "revision_id": "1"})]
    replace_coverage(c, evidence)
    c.save()
    _, _, summary = execute(c)
    assert summary["models"][c.models[0]]["overall"]["policies"]["string_aliases"]["cohort"]["accounting"]["eligible"] == 1


@pytest.mark.parametrize("classification", ["unresolved", "literal_historical", "generated_preprocessing"])
def test_origin_and_exclusion_proofs_preserved(tmp_path, classification):
    c = Cohort(tmp_path, [("Marker", "awardWonBy", [["Alpha Name"]], "", [[], []])])
    text = "[unprocessed Alpha Name]"
    origin = {"start": 0, "end": len(text), "classification": classification}
    if classification != "unresolved":
        origin["source_block"] = {"start": 0, "end": 10}
    if classification == "generated_preprocessing":
        origin["event_sha256"] = "a" * 64
    evidence = {s: [] for s in diag.STAGES}
    for stage in diag.STAGES[1:]:
        kind = "cleaned_body" if stage == diag.STAGES[1] else "passage_body"
        evidence[stage] = [diag.coverage._unit(kind, text, {"doc_id": "marker-doc", "page_id": 1, "revision_id": "1",
            "passage_id": "marker" if kind == "passage_body" else None, "placeholder_origins": [origin]})]
    replace_coverage(c, evidence)
    c.save()
    root, _, _ = execute(c)
    obj = json.loads((root / "objects.jsonl").read_bytes().splitlines()[0])
    assert obj["policies"]["string_aliases"]["pattern"] == ("00000" if classification == "generated_preprocessing" else "01111")
    # Keep the upstream unit proof, corrupt only a coherently rehashed witness.
    witness = c.ws[0]
    annotation = copy.deepcopy(witness["placeholder_origin"])
    annotation["classification"] = "literal_historical" if classification != "literal_historical" else "unresolved"
    rewrite_witness(c, witness, placeholder_origin=annotation)
    c.save()
    with pytest.raises(diag.DiagnosticError, match="origin"):
        execute(c, "bad-origin")


def test_legacy_heading_channel_and_literal_passage_body(tmp_path):
    c = Cohort(tmp_path, [("Heading", "awardWonBy", [["Alpha Name"]], "", [[], []])])
    evidence = {s: [] for s in diag.STAGES}
    for s in diag.STAGES[2:]:
        evidence[s] = [diag.coverage._unit("passage_body", "Alpha Name", {"doc_id": "doc", "page_id": 1,
            "revision_id": "1", "passage_id": "p"})]
    heading = diag.coverage._unit("raw_heading", "Alpha Name", {"doc_id": "doc", "page_id": 1, "revision_id": "1"})
    replace_coverage(c, evidence, [heading])
    c.save()
    root, _, _ = execute(c)
    obj = json.loads((root / "objects.jsonl").read_bytes().splitlines()[0])
    assert obj["policies"]["string_aliases"]["pattern"] == "00111"
    c.cq[0]["stages"][diag.STAGES[0]].update(units=c.cq[0]["heading_title_units"], availability="verified_nonempty")
    c.save()
    with pytest.raises(diag.DiagnosticError, match="kind/channel"):
        execute(c, "bad-channel")


@pytest.mark.parametrize("name", ["/", "//", "/./"])
def test_absolute_archive_directory_rejected(tmp_path, name):
    member = tarfile.TarInfo(name)
    member.type = tarfile.DIRTYPE
    with pytest.raises(diag.DiagnosticError, match="Unsafe archive path"):
        unpack(tmp_path, packed({"value": b"ok"}, special=member))


@pytest.mark.parametrize("name", [".", "./"])
def test_relative_archive_root_preserved(tmp_path, name):
    member = tarfile.TarInfo(name)
    member.type = tarfile.DIRTYPE
    assert unpack(tmp_path, packed({"value": b"ok"}, special=member))["fingerprints"]["value"] == fp(b"ok")


def test_input_change_during_final_output_verification_blocks_manifest(cohort, monkeypatch):
    original = diag._fingerprint
    output = cohort.root / "output"
    def change(path, limit):
        result = original(path, limit)
        if Path(path) == output / "summary.json":
            cohort.inputs.object_archive.write_bytes(b"persistent input mutation")
        return result
    monkeypatch.setattr(diag, "_fingerprint", change)
    with pytest.raises(diag.DiagnosticError, match="fingerprint"):
        execute(cohort)
    assert not (output / "manifest.json").exists()


def test_distinct_analytical_execution_commits_are_valid(cohort):
    # Re-sealing already binds object.parent_execution_git_head to the parent.
    cohort.execution_heads = ("1" * 40, "2" * 40, "3" * 40)
    cohort.save()
    execute(cohort)


@pytest.mark.parametrize("comparison,prediction", [
    ({"value": .8, "nonfinite": None, "within_tolerance": True}, "100"),
    ({"value": 0., "nonfinite": None, "within_tolerance": False}, "200"),
    ({"value": None, "nonfinite": "nan", "within_tolerance": True}, "100"),
    ({"value": False, "nonfinite": None, "within_tolerance": True}, "100"),
    ({"value": "0", "nonfinite": None, "within_tolerance": True}, "100"),
    ({"value": 0., "nonfinite": None, "within_tolerance": 1}, "100"),
    ({"value": 0., "within_tolerance": True}, "100"),
    ({"value": 0., "nonfinite": "positive_infinity", "within_tolerance": True}, "100"),
])
def test_resealed_numeric_comparison_contradictions(tmp_path, comparison, prediction):
    c = Cohort(tmp_path, [("Number", "hasArea", [["100"]], "100", [[prediction], []])])
    c.nr[0]["trace"][0]["examined_gold"][0]["official_comparison"] = comparison
    c.save()
    with pytest.raises(diag.DiagnosticError, match="[Nn]umeric"):
        execute(c)
    assert not (tmp_path / "output" / "manifest.json").exists()


def test_resealed_numeric_credit_cannot_move_between_groups(tmp_path):
    c = Cohort(tmp_path, [("Numbers", "hasArea", [["100"], ["200"]], "200", [["100"], []])])
    trace = c.nr[0]["trace"][0]
    trace.update(credited_gold_group_index=1, examined_gold=[
        {"gold_group_index": 0, "skip_reason": None,
         "official_comparison": {"value": 0., "nonfinite": None, "within_tolerance": False}},
        {"gold_group_index": 1, "skip_reason": None,
         "official_comparison": {"value": .5, "nonfinite": None, "within_tolerance": True}}])
    c.nr[0]["gold_statuses"] = ["official_greedy_unmatched", "official_greedy_matched"]
    for group, status in zip(c.ob[0]["gold"], c.nr[0]["gold_statuses"], strict=True):
        group["status"] = status
    c.save()
    with pytest.raises(diag.DiagnosticError, match="tolerance"):
        execute(c)


@pytest.mark.parametrize("changes", [
    {"value": True}, {"value": "100"}, {"value": None}, {"value": 200.},
    {"float_hex": "0x1.9000000000000p+7"}, {"float_hex": "invalid"},
    {"float_hex": None}, {"classification": "positive_zero"},
    {"classification": "nan"}, {"classification": "unknown"},
])
@pytest.mark.parametrize("partition", ["gold_values", "prediction_values"])
def test_numeric_operand_representations_must_agree(tmp_path, partition, changes):
    c = Cohort(tmp_path, [("Number", "hasArea", [["100"]], "100", [["100"], []])])
    c.nr[0][partition][0].update(changes)
    c.save()
    with pytest.raises(diag.DiagnosticError):
        execute(c)


@pytest.mark.parametrize("gold,prediction,tp", [
    ("100", "100", 1), ("100", "105", 1), ("100", "105.00000000000001", 0),
    ("100", "95", 1), ("-100", "999", 1), ("0", "0", 0), ("-0", "-0", 0),
    ("100", "nan", 0), ("100", "inf", 0), ("-100", "inf", 1),
    ("inf", "100", 0), ("-inf", "100", 0), ("nan", "100", 0),
    ("1e308", "-1e308", 0), ("-1e308", "1e308", 1), ("100", "nonnumeric", 0),
])
def test_official_binary64_trace_positive_controls(tmp_path, gold, prediction, tp):
    c = Cohort(tmp_path, [("Edges", "hasArea", [[gold]], "100", [[prediction], []])])
    assert c.ob[0]["score"]["tp"] == tp  # Independent expected upstream behavior.
    c.save()
    output, _, _ = execute(c)
    diag.verify(c.inputs, output, pins=c.pins)


@pytest.mark.parametrize("stage", diag.STAGES[2:])
def test_known_empty_constructed_passage_rejected(tmp_path, stage):
    c = Cohort(tmp_path, [("Empty", "awardWonBy", [["Alpha Name"]], "", [[], []])],
               text_stages=[[None] * 5])
    unit = diag.coverage._unit("passage_body", "", {"doc_id": "empty", "passage_id": "empty"})
    c.cq[0]["stages"][stage]["units"] = [{k: v for k, v in unit.items() if k != "text"}]
    c.save()
    with pytest.raises(diag.DiagnosticError, match="Known-empty constructed passage"):
        execute(c)


@pytest.mark.parametrize("field", ["gold_group_index", "prediction_index"])
@pytest.mark.parametrize("value", [False, True, 0.0, "0", -1, 1])
def test_matching_witness_indices_are_exact_bounded_integers(tmp_path, field, value):
    c = Cohort(tmp_path, [("String", "awardWonBy", [["Alpha Name"]], "Alpha Name", [["Alpha Name"], []])])
    c.ob[0]["witness"]["pairs"][0][field] = value
    c.save()
    with pytest.raises(diag.DiagnosticError, match="matching witness"):
        execute(c)


@pytest.mark.parametrize("revision", ["main", None, "A" * 40, "g" * 40, "a" * 39, "a" * 41, 123, False])
def test_optional_tokenizer_revision_must_be_immutable(cohort, revision):
    cohort.pm["experiments"][cohort.models[0]]["model_profile"]["tokenizer_revision"] = revision
    cohort.save()
    with pytest.raises(diag.DiagnosticError, match="Tokenizer revision"):
        execute(cohort)


def test_tokenizer_revision_may_differ_and_older_profiles_may_omit(cohort):
    cohort.pm["experiments"][cohort.models[0]]["model_profile"]["tokenizer_revision"] = "a" * 40
    cohort.save()
    execute(cohort)
    # The other model deliberately retains its older profile without this field.
    assert "tokenizer_revision" not in cohort.pm["experiments"][cohort.models[1]]["model_profile"]


def test_repeated_tokenizer_revision_must_agree(cohort):
    cohort.pm["experiments"][cohort.models[0]]["model_profile"]["tokenizer_revision"] = "a" * 40
    cohort.save()
    cohort.om["experiments"][cohort.models[0]]["model_profile"] = {
        **cohort.om["experiments"][cohort.models[0]]["model_profile"], "tokenizer_revision": "b" * 40}
    archives = [{"fingerprints": {name: fp(data) for name, data in files.items()},
                 "archive": fp(path.read_bytes())}
                for files, path in zip(cohort.saved, (cohort.inputs.prediction_archive,
                    cohort.inputs.object_archive, cohort.inputs.coverage_archive), strict=True)]
    with pytest.raises(diag.DiagnosticError, match="Model experiment binding"):
        diag._bindings(*archives, cohort.pm, cohort.om, cohort.cm)


@pytest.mark.parametrize("gold,prediction,text,matched", [
    ("100", "104", "104", True), ("0", "0", "0", False),
])
def test_official_credit_is_independent_of_mention_policy(tmp_path, gold, prediction, text, matched):
    c = Cohort(tmp_path, [("Independent axes", "hasArea", [[gold]], text, [[prediction], []])])
    c.save()
    output, _, _ = execute(c)
    row = json.loads((output / "objects.jsonl").read_bytes().splitlines()[0])
    assert row["outcome"] == ("matched" if matched else "unmatched")
    assert row["policies"]["numeric_exact_primary"]["pattern"] == ("00000" if matched else "11111")
    assert row["policies"]["numeric_tolerance_primary"]["pattern"] == "11111"
