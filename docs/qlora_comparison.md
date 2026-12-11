# QLoRA-05: offline comparative diagnostics

`python -m llm_kbc.qlora_comparison` consumes existing predictions, not models.
It does not train, generate, retrieve, repair outputs, join new evidence, or
access test labels. All gold use is retrospective validation evaluation.
Implementation testing is separate from execution on the completed experiment.

## Reuse and scope

The evaluator is the package `evaluation/`, not a top-level `evaluation.py`.
`rag_error_analysis._official()` verifies the vendored evaluator/license against
revision `e079024b809568f28cded5537203dfd52f5b04ae`; tolerance remains 0.05.
`candidate_audit._metrics()` (through the existing analysis helper) supplies the
official sorted row-macro and micro aggregations. The analysis never averages
relation F1 values to obtain the overall score.

Prediction and gold schemas use `prediction_io.load_predictions()` and
`dataset_inspector.load_jsonl()`. Strict parsing reuses `zero_shot._parse_response()`.
Object nodes, normalization/deduplication, gold identities, maximum-matching
attribution and numerical traces reuse `rag_object_diagnostics` unchanged.
Publication reuses `evidence_corpus._publish()` and its no-clobber hard-link policy.
RAG-06.6 compatibility uses its existing native archive reconstruction, not a
second reader or an alternative gold-matching implementation.

Only `qlora_comparison.py`, its tests and this document are new. Existing QLoRA,
baseline, RAG, evaluator and experiment files are not changed.

## Input specification and integrity

Use an explicit JSON configuration. Core-only execution omits both `cross_model`
and `rag_models`; no archive or cross-model files are required. All six Qwen
conditions are mandatory. The following example uses placeholder paths and hashes,
not an inventory of real experiment locations:

```json
{
  "gold": {"path": "/absolute/path/val.jsonl", "sha256": "TRUSTED_GOLD_SHA256"},
  "conditions": {
    "zero_shot": {
      "predictions": {"path": "/absolute/zero/predictions.jsonl", "sha256": "TRUSTED_SHA256"},
      "report": {"path": "/absolute/0shot_report.json", "sha256": "TRUSTED_SHA256"},
      "metadata": {"path": "/absolute/zero/predictions.jsonl.metadata.json", "sha256": "TRUSTED_SHA256"},
      "raw": {"path": "/absolute/zero/predictions.jsonl.raw.jsonl", "sha256": "TRUSTED_SHA256"},
      "failures": {"path": "/absolute/zero/predictions.jsonl.failures.jsonl", "sha256": "TRUSTED_SHA256"},
      "completion": {"path": "/absolute/zero/predictions.jsonl.manifest.json", "sha256": "TRUSTED_SHA256"}
    },
    "few_shot_3": {"predictions": {}, "report": {}, "metadata": {}, "raw": {}, "failures": {}, "completion": {}},
    "few_shot_5": {"predictions": {}, "report": {}, "metadata": {}, "raw": {}, "failures": {}, "completion": {}},
    "qlora": {"predictions": {}, "report": {}, "metadata": {}, "raw": {}, "failures": {}},
    "standard_rag": {"predictions": {}, "report": {}, "metadata": {}, "raw": {}, "failures": {}, "completion": {}},
    "empty_evidence_rag": {"predictions": {}, "report": {}, "metadata": {}, "raw": {}, "failures": {}, "completion": {}}
  },
  "bootstrap_resamples": 10000,
  "bootstrap_seed": 0
}
```

Replace every placeholder and empty entry with a real `{path, sha256}` record.
All provided files require a trusted checksum. Hashes must be established from
verified experiment archives/records before preparing the input specification;
rehashing a corrupted file is not independent verification. Relative paths are
relative to the process working directory; absolute paths are recommended.

The six supported condition keys, in deterministic output order, are
`zero_shot`, `few_shot_3`, `few_shot_5`, `qlora`, `standard_rag`,
`empty_evidence_rag`. Missing any condition is an error, in synthetic and
production execution alike. Cross-model diagnostics are supplementary.
Every supplied method requires predictions **and** an archived official report.
Metadata, paired raw/failure logs and manifests are checked where supplied.
Missing raw/failure logs yield unavailable format-validity and parse counts,
not an assumption of successful parsing. Production QLoRA requires all three
metadata/raw/failure sidecars. Its predictions and report must match the fixed
researcher-supplied SHA256 pins, and metadata must bind the trained adapter SHA.

CLI production mode requires the exact frozen validation SHA256
`ba86b53ac38eb4b23b80391b291e5987ff4bbfe79827596fc09751b1bb0ce2be`
and exactly 475 unique, ordered identities. Identity text is never normalized.
Missing, extra, duplicate or reordered predictions are errors. Synthetic cohorts
use the library-only `production=False` and explicit `records`; there is no CLI
switch for weakening the production profile.

Raw responses are reparsed and must reproduce the archived predictions exactly.
Failed parses must reproduce empty abstentions and the complete ordered failure
log. Metadata counters and output checksums must agree. Reports may be the bare
official evaluation object or the existing wrapper with an `evaluation` field;
all six overall and every relation's six metrics must match exactly. Available
report provenance, complete RAG manifests and benchmark *prepared* manifests are
checked according to their respective formats. A prepared benchmark manifest is
not mislabeled as a completed inference manifest: its bound metadata must be
complete. A completed RAG manifest requires all four exact inference file entries
with matching SHA256 and integer byte counts; absent, null or incomplete
inventories are errors. RAG metadata binds ordered queries rather than a nonexistent top-level
dataset field; the official report independently binds the gold fingerprint.

Optional `training_metadata` is another `{path, sha256}` record. It must describe
completed training of the pinned model and bind the same adapter weight hash.
Missing training metadata is not evidence that the historical job was verified.

## Optional shared misses: two supported input routes

Omission of both keys explicitly selects core-only execution. Supplied keys are
never interpreted by truthiness: null, empty, malformed or incomplete values fail
closed. Supplying both routes is an error, even if either is empty. Failed optional
verification never downgrades to core-only execution.

1. `rag_models`: a mapping from all four exact model IDs to run specifications
   with the same fields as a condition. Partial four-model input is rejected.
   Model-identity metadata is required for every model, rather than trusting four
   caller-assigned labels. Qwen predictions must equal supplied `standard_rag`
   predictions. With either input route, its gold attribution must also agree.
2. `cross_model`: records named `groups`, `queries`, `summary`, `manifest` for the
   completed RAG-06.6 files, plus `upstream_archive` for its original **RAG-06.5**
   verified archive. Every record has path and SHA256. These routes are exclusive.

The second route uses the unchanged RAG-06.6 `_build()` interface and safe native
archive handling to reconstruct all three RAG-06.6 payloads, then requires exact
byte agreement with the supplied outputs and checks completion, model inventory,
gold identities and original aliases. The authoritative model order comes from
native reconstruction: exactly four unique supported models are required, and
the archived manifest must preserve that exact order. Outcome vectors are decoded
using the verified native order; inventories are never sorted or repaired.
It does not claim that a historical
manifest can be reproduced byte-for-byte with today's source fingerprints.
This route requires the original RAG-06.5 archive in addition to the RAG-06.6
outputs; a bare aggregate summary or a groups file alone is insufficient.
Identify that upstream archive independently by SHA256
`3d7c2ace88c36bd44f5d43da08a56d91cc5584b63ca7a1ebb3e97e5503cbb537`;
its basename alone does not establish that it is the required RAG-06.5 archive.
Production execution enforces this exact upstream pin in addition to the native
archive checks. The available prediction-level archive with hash
`2724f21cea2b3694a96aa0a1cbd74ce723e7e26e871d61df4119305c1d52c1aa`
is not a substitute. Its absence does not block core-only execution.

When neither route is supplied, cross-model shared-miss/oracle analysis is
explicitly not requested and not evaluated, with no fabricated counts or
denominators. Six-condition scoring, within-Qwen paired gains/losses and gold-group
outcomes, numerical/cardinality/parsing diagnostics and bootstrap remain available.
`within_qwen_complementarity` independently reports QLoRA/Standard-RAG certain
gains, losses and overlap on their two-condition resolved cohort. This is separate
from the five-condition resolved cohort used by cross-model oracle diagnostics.
Only the compatible diagnostic route provides the existing six-policy/five-stage
lexical evidence strata. Four-model predictions alone do not provide evidence
coverage. No evidence is fetched or rematched by this component.

## Diagnostic and denominator policies

- Official normalized prediction deduplication retains first occurrences and
  numerical prediction order. String gold status is M/U/A over **all** maximum
  matchings. A separate deterministic witness is never treated as unique credit.
  Numerical status follows the existing official ordered greedy trace, including
  its zero-gold and signed-denominator behavior. Attribution TP must equal the
  official TP for every query.
- Gold groups use the exact RAG-06.3 `gold_identity()` contract, original alias
  order/group index, alias fingerprint and one-based evidence-object index.
- Paired results retain individual F1/TP/FP/FN changes, raw-string set agreement
  and separately normalized candidate-set agreement. Certain gained/lost groups
  require M/U transitions. Ambiguous groups remain explicitly separate.
- Parsing strata distinguish both-valid, from/to parse failure, both failed and
  unavailable. These are associations, not causal explanations. Valid empty
  answers and malformed-output abstentions retain the official empty-gold score.
- Full metrics remain primary. Secondary exclusions of `awardWonBy`, all six
  relations, cardinality bins and award/high-cardinality query records are kept
  separately. Benchmark mismatches are not established factual hallucinations.
- Shared RAG misses use the RAG-resolved cohort independently of QLoRA ambiguity.
  Definite recovery / shared misses is a lower bound if QLoRA is ambiguous; an
  explicit possible-recovery upper bound is also reported. Common fully resolved
  oracle comparisons exclude ambiguity in any of the five model conditions.
  Full-cohort oracle bounds need not be jointly attainable. Oracle counts are
  retrospective observed coverage, never deployable ensemble precision/F1.
- Numerical summaries report query counts, valid/nonempty/empty predictions,
  finite-comparable queries and official match counts. Relative error summaries
  reuse the existing `official_pairs`, `unmatched_gold_proximity` and
  `unmatched_prediction_proximity` populations, including eligibility exclusions
  and exact existing quantile definitions. There is no conversion or correction.
  Official F1 improvements are separate from supplementary paired ARE changes:
  the latter require exactly one finite gold first alias (nonzero) and one finite
  deduplicated prediction in both methods. Exclusions and per-query errors are
  explicit; there is no invented pairing between multi-answer sets.
- The optional deterministic paired bootstrap samples whole queries in frozen
  input order, 10,000 resamples, seed 0, type-7 95% percentile limits. Setting
  resamples to zero explicitly disables it. It is not uncertainty over training
  seeds/adapters, multiple comparisons or a new causal significance claim.

The production profile independently reconciles recomputed QLoRA scores, eight
award parse failures and their 3/5 JSON error categories against the supplied
verification targets. When shared inputs exist, the 1,971/1,524/447 RAG-only
counts are also reconciled. These checks occur **after** computing the actual
populations and scores; they never synthesize analytical records.

## Configuration audit

`configuration_audit.json` audits QLoRA against zero-shot using recorded model,
revision, precision/quantization, prompt/template hashes, chat settings, per-query
token hashes, thinking, seed, generation fields (including EOS/PAD), context,
batch size, attention, versions and parser policy. Explicit null quantization
means none; a missing field remains unavailable. False thinking means disabled.
Null or blank precision and package-version values are unknown, even when both
conditions record the same unknown value. Missing, null or empty software
inventories cannot establish a confirmed match. No historical defaults are filled in.
Adapter dtypes are an expected method-specific difference. Recorded software
inventories are compared per package: additional PEFT is an expected
adapter dependency, missing package versions remain unavailable, and different
recorded common versions are mismatches. Few-shot and RAG
prompts/evidence are intentionally different and are not adapter-only controls.
Generation dictionaries are retained; temperature/top-p/top-k are inactive when
sampling is disabled. Different hash domains or inactive defaults must not be
mistaken for established prompt/generation behavior differences. No full match
is claimed when required recorded fields are unavailable or differ.

## Aristotle preparation and commands

Use the existing CPU environment with Python 3.11+ and the installed `evaluation`
extra (pandas). No torch, Transformers, PEFT, GPU or new package is needed.
The following operational locations are researcher supplied; discovery commands
are necessary because output subdirectories/report basenames are not all stored
in the repository. Do not select smoke predictions or manufacture new reports.

```bash
cd "$HOME/LLM-KBC-Thesis"
: "${RAG_ROOT:?Set existing scratch root}" "${ANALYSIS_PYTHON:?Set existing CPU Python}"
Q="$RAG_ROOT/results/qlora35/inference-val-v1"
find "$Q" -maxdepth 2 -type f -name '*.json*' -print
find "$RAG_ROOT/rag071-run-LHfQP6" -type f \( -name 'predictions.jsonl*' -o -name 'report*.json' \) -print
find "$RAG_ROOT/rag066-run-YbgcCw" -type f \( -name 'groups.jsonl' -o -name 'queries.jsonl' -o -name 'summary.json' -o -name 'manifest.json' \) -print
```

QLoRA needs `$Q/predictions.jsonl` and the `.metadata.json`, `.raw.jsonl`,
`.failures.jsonl` suffixes. The researcher-confirmed report basename is
`predictions.jsonl.metrics.json`; verify it by SHA256
`16adc357e7f064bd74da779691f81d286381b455cfe7bb69edcb10a74b3f44a9`.
Predictions must hash to `66a9d8ef06b79bc93c7f600080c02c2fbc65ce1f7b1c62abbbec409942c1edf1`.
Training metadata is `$RAG_ROOT/results/qlora35/train-full-v1/metadata.json`.

The known archive `$RAG_ROOT/backups/qwen35_benchmark_results.tar.gz` contains
full runs under
`results/model_benchmark/Qwen_Qwen3_5-9B-b0b23d96e1c625da/`:

| Condition | Archive subdirectory | Versioned report |
| --- | --- | --- |
| Zero | `0-shot/qwen35-bf16-zero-full-001/` | `experiments/model_comparison/qwen35_9b/0shot_report.json` |
| Three | `3-shot/qwen35-bf16-3shot-full-001/` | `experiments/model_comparison/qwen35_9b/3shot_report.json` |
| Five | `5-shot/qwen35-bf16-5shot-full-001/` | `experiments/model_comparison/qwen35_9b/5shot_report.json` |

Each directory contains `predictions.jsonl` and the four standard sidecars
(metadata, raw, failures, manifest). Verify the existing archive checksum against
its independent preservation record before extracting into a **fresh directory**.
The Standard RAG report is the versioned `qwen35_9b/standard_rag_report.json`.
The locally available empty-evidence archive contains `inference/predictions.jsonl`
plus sidecars, `evaluation/report-2818632.json`, and matching original Standard
RAG artifacts under `baseline/`. These archive members are verified inventory,
not a claim that the same subdirectories exist in the reported HPC run root.

For all methods, create an input specification outside the repository from those
verified files. A helper for filling each run entry, after its source archive has
been validated:

```python
from pathlib import Path
import hashlib
def pin(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': str(path), 'sha256': digest}
def run(predictions, report, *, manifest=True):
    p = str(predictions)
    result = {'predictions': pin(p), 'report': pin(report)}
    for key, suffix in [('metadata', '.metadata.json'), ('raw', '.raw.jsonl'), ('failures', '.failures.jsonl')]:
        result[key] = pin(p + suffix)
    if manifest:
        result['completion'] = pin(p + '.manifest.json')
    return result
# QLoRA has no inference completion sidecar in the existing contract:
# conditions['qlora'] = run(Q / 'predictions.jsonl', verified_qlora_report, manifest=False)
# Write the completed specification with open(path, 'x'), never overwrite it.
```

After preparation, exact execution and semantic verification commands are:

```bash
: "${INPUT_SPEC:?Set absolute verified inputs JSON}" "${RESULT_PARENT:?Set existing writable archive/work parent}"
OUT="$RESULT_PARENT/qlora05-core-v2"
test ! -e "$OUT" || exit 2
"$ANALYSIS_PYTHON" -B -m llm_kbc.qlora_comparison --config "$INPUT_SPEC" --output "$OUT"
"$ANALYSIS_PYTHON" -B -m llm_kbc.qlora_comparison --config "$INPUT_SPEC" --output "$OUT" --verify
```

This phase does not prepare a real input specification or execute these commands.
QLoRA predictions, sidecars, report and training metadata have not been found in
the inspected local artifact locations; source-transfer archives are not results.

## V2 scope schema, outputs, determinism and limitations

The schema version is now `qlora-comparison-v2`. Both summary and completion
manifest contain `analysis_scope`:

```json
{"core":"six_condition_qwen","cross_model":{"requested":false,"evaluated":false,"input_route":null}}
```

With a validated optional route, the two booleans are true and `input_route` is
`native_reconstructed_rag066` or `four_model_predictions`. Core-only manifests
record `rag_model_order: null`; core-only gold-group records retain their six
Qwen outcomes with `rag_outcomes` and `evidence_policies` null. The unavailable
`shared_miss_recovery` object records `requested: false`, `evaluated: false` and
`reason: "not requested"`, without numerical results. Production cross-model
reference checks are `not_evaluated` when the route is omitted.

`within_qwen_complementarity` records all groups, the QLoRA/Qwen-Standard-RAG
resolved denominator, ambiguity exclusions, definite recovery/loss and both-matched
counts. All five existing `qlora_vs` comparisons and per-group six-condition M/U/A
outcomes remain independent of optional reconstruction.

The seven payload filenames remain unchanged. V1 completed outputs are preserved;
strict V2 verification deliberately does not accept a V1 manifest. Retain the
original V1 source snapshot/environment to verify older outputs. Regenerate V2
only into a fresh destination. Common analytical results are unchanged; expected
differences are the version/scope fields, independent within-Qwen summary,
optional cross-model fields and dependent integrity/provenance manifests.

Seven payload files plus a final completion manifest:

- `summary.json`: official metrics, counts, denominators, pp deltas, paired
  diagnostics, secondary cohorts, bootstrap and shared-miss recovery.
- `overall_comparison.csv`, `per_relation_comparison.csv`: full-precision floats.
- `per_query_diagnostics.jsonl`: original input order, official row scores,
  categories, parsing flags, cardinalities, raw/normalized predictions and pairs.
- `gold_group_recovery.jsonl`: original gold-group order, stable IDs, aliases,
  M/U/A method outcomes, four-model RAG outcomes and available evidence policies.
- `configuration_audit.json`, `numerical_diagnostics.json` as above.
- `manifest.json`: completion, input paths/hashes/sizes, configuration, source Git
  commit/dirty flag, hashes of all repository Python helpers and evaluator files,
  condition order, explicit analysis scope and verified RAG vector order when requested,
  Python/pandas versions, output checksums and limitations.

Canonical UTF-8 JSON uses the existing serializer; CSV has LF line endings and
unrounded float representations. No timestamps, runtime measurements, random
temporary paths or output destination enter analytical payloads. Given identical
source/environment/input paths, all eight outputs reproduce byte-for-byte.
Changing input paths or source/dirty state intentionally changes provenance.
Original raw generations remain untouched and are referenced by input fingerprint,
input line and response hash; they are not duplicated in diagnostic outputs.

All validation precedes exclusive output-directory reservation. Payloads publish
without clobbering and the manifest publishes last; interrupted/orphaned outputs
fail strict verification. Verification reconstructs every byte from the pinned
original inputs and rejects consistently rehashed semantic contradictions. It
does not merely validate self-reported checksums. Residual filesystem races and
historical execution claims are not eliminated by hashing.

Each individual file is limited to 64 MiB (prediction/log/report/native upstream
archive inputs, not evidence corpora). Inputs and small diagnostic populations
are held in CPU memory. Full-cohort resource use remains unmeasured; the optional
native cross-model reconstruction also performs its existing archive checks.
No new dependency, statistical framework, evidence matcher or evaluator is added.

## QLoRA-05.3 manual deployment and CPU Slurm execution

Do not alter the previous workspace
`/scratch/m/mbatsir/llm-kbc/qlora05-analysis.8AXH7a`. The existing environment is
`/scratch/m/mbatsir/llm-kbc/venv-benchmark-modern`, with researcher-confirmed
Python 3.11.9 and pandas 2.2.3. Pytest is unavailable remotely; do not install it.
Regression tests run locally. Neither core execution nor verification needs GPU
packages to initialize, model assets, a RAG-06.5 archive or RAG-06.6 outputs.
The core still reuses the existing pure query-identity helper through the imported
diagnostic modules; this performs no archive access. Native cross-model `_build`
is called only for an explicitly supplied `cross_model` route.

### Source package and manual upload

The local preparation produces a fresh directory under Downloads containing
`qlora05-core-source.tar.gz` and its external `.sha256` sidecar. The archive has
exactly the three reviewed relative source/test/documentation paths and
`SHA256SUMS`, with original source bytes. The accompanying PowerShell packaging
commands must use the final reported three source fingerprints and exclusive
file creation; never reuse an old package or normalize line endings.

Upload those two files manually using the authenticated Aristotle Web Portal
file manager into a newly named scratch inbox. Do not upload models, adapters,
checkpoints or existing experiment archives. No SSH alias, portal URL or archive
member layout is assumed here. Record the exact inbox location before proceeding.

On the login node, perform only lightweight verification and source preparation:

```bash
set -Eeuo pipefail
umask 077
export RAG_ROOT=/scratch/m/mbatsir/llm-kbc
: "${INBOX:?Set the exact fresh Web Portal upload directory}"
(cd "$INBOX" && sha256sum -c qlora05-core-source.tar.gz.sha256)
source "$RAG_ROOT/venv-benchmark-modern/bin/activate"
WORK=$(mktemp -d "$RAG_ROOT/qlora05-core-analysis.XXXXXX")
export WORK
BASE=9040ddea0898fc22d92ae3bde760516a6279402e
git -C "$HOME/LLM-KBC-Thesis" cat-file -e "$BASE^{commit}"
git -c core.autocrlf=false clone --no-hardlinks --no-checkout \
  "$HOME/LLM-KBC-Thesis" "$WORK/repo"
git -C "$WORK/repo" config core.autocrlf false
git -C "$WORK/repo" checkout --detach "$BASE"
export INBOX
python -B - <<'PY'
import os, tarfile
from pathlib import Path
work = Path(os.environ['WORK'])
expected = {'src/llm_kbc/qlora_comparison.py', 'tests/test_qlora_comparison.py',
            'docs/qlora_comparison.md', 'SHA256SUMS'}
with tarfile.open(Path(os.environ['INBOX']) / 'qlora05-core-source.tar.gz') as tf:
    members = tf.getmembers()
    assert len(members) == len(expected) and {m.name for m in members} == expected
    for member in members:
        assert member.isfile() and member.size <= 1024 * 1024
        target = work / 'SHA256SUMS' if member.name == 'SHA256SUMS' else work / 'repo' / member.name
        with target.open('xb') as stream:
            stream.write(tf.extractfile(member).read())
PY
(cd "$WORK/repo" && sha256sum -c "$WORK/SHA256SUMS")
export PYTHONPATH="$WORK/repo/src" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m pip check
python -B - <<'PY'
import os, sys, pandas
from pathlib import Path
from llm_kbc import qlora_comparison as d
assert sys.version_info >= (3, 11) and pandas.__version__ == '2.2.3'
assert d.VERSION == 'qlora-comparison-v2'
assert Path(d.__file__).resolve().is_relative_to(Path(os.environ['WORK']) / 'repo')
assert not any(n in sys.modules for n in ('torch', 'transformers', 'peft', 'bitsandbytes'))
print(sys.version, pandas.__version__, d.__file__)
PY
python -B -m llm_kbc.qlora_comparison --help
```

Stop on missing dependencies or source/hash discrepancies; do not install or
upgrade packages automatically. Compare the internal source hashes with the
independently recorded transfer fingerprints, not only a self-reported manifest.

### Exact core input contract and original artifacts

Root required fields are `gold` and `conditions`. All six condition keys shown
above must exist, with no unsupported condition. Every asset has exactly `path`
and `sha256`; no empty asset placeholders may remain. Optional root fields are
`training_metadata`, `bootstrap_resamples` (default 10000), `bootstrap_seed`
(default 0), and `records` for synthetic library execution only. Core-only
configuration omits `cross_model` and `rag_models` entirely, rather than setting
them to null or an empty mapping. `analysis_scope` is output metadata, not a
configuration key. Keep all original trusted files immutable.

| Condition | Predictions and official report | Sidecars for complete diagnostics | Completion artifact |
| --- | --- | --- | --- |
| Zero-shot | Original full 475-record run and 0-shot report | Original metadata, raw, failures | Original prepared benchmark manifest |
| 3-shot | Original full 475-record run and 3-shot report | Original metadata, raw, failures | Original prepared benchmark manifest |
| 5-shot | Original full 475-record run and 5-shot report | Original metadata, raw, failures | Original prepared benchmark manifest |
| QLoRA | Pinned predictions and `predictions.jsonl.metrics.json` | Metadata, raw, failures are required | None in its existing contract |
| Standard RAG | Original Qwen full-validation predictions and report | Original metadata, raw, failures | Original completed RAG manifest |
| Empty-evidence RAG | Original matched-ablation predictions and report | Original metadata, raw, failures | Original completed RAG manifest |

Metadata/logs/manifests for non-QLoRA runs retain their existing optional-input
validation rules; absent parsing logs yield unavailable format diagnostics, never
assumed-valid responses. Supply all listed artifacts for this complete comparison.
Use the original frozen validation file and its pinned SHA256. Include the verified
training metadata when available. Locate unresolved absolute paths and historical
hashes through the existing read-only inventory steps; no new reports or archives
should be generated to replace missing originals. Write the completed specification
with exclusive creation outside either repository, and do not include optional
cross-model keys just because an earlier specification used them.

### CPU batch execution and independent strict verification

These commands prepare fresh run/log directories. Set `INPUT_SPEC` to the verified
absolute six-condition core-only specification. The 2-CPU, 16-GiB, one-hour requests
are conservative proposed allocations, not measured production resource needs.
The partition is `batch`; no GPU is requested. Site/account defaults must already
be configured. Do not run analytical workloads on the login node.

```bash
: "${WORK:?Set the new verified workspace}" "${INPUT_SPEC:?Set verified core-only JSON}"
export WORK INPUT_SPEC RAG_ROOT
RUN=$(mktemp -d "$RAG_ROOT/qlora05-core-run.XXXXXX")
export RUN
mkdir "$RUN/logs" "$RUN/tmp"
export OUT="$RUN/results"
test ! -e "$OUT"
(set -C; cat > "$RUN/analysis.sbatch" <<'SH'
#!/bin/bash
set -Eeuo pipefail
trap 'rc=$?; printf "ERROR line=%s exit=%s command=%q\n" "$LINENO" "$rc" "$BASH_COMMAND" >&2; exit "$rc"' ERR
source "$RAG_ROOT/venv-benchmark-modern/bin/activate"
export PYTHONPATH="$WORK/repo/src" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$RUN/tmp"
cd "$WORK/repo"
case "${1:-}" in
  analyze) test ! -e "$OUT"; extra=() ;;
  verify) test -d "$OUT"; extra=(--verify) ;;
  *) echo 'Expected analyze or verify' >&2; exit 2 ;;
esac
/usr/bin/time -v python -B -m llm_kbc.qlora_comparison \
  --config "$INPUT_SPEC" --output "$OUT" "${extra[@]}"
SH
)
common=(--partition=batch --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=16G
        --time=01:00:00 --export=ALL --open-mode=append)
ANALYSIS_ID=$(sbatch --parsable "${common[@]}" --job-name=qlora05-core \
  --output="$RUN/logs/analyze-%j.out" --error="$RUN/logs/analyze-%j.err" \
  "$RUN/analysis.sbatch" analyze)
VERIFY_ID=$(sbatch --parsable "${common[@]}" --dependency="afterok:${ANALYSIS_ID%%;*}" \
  --job-name=qlora05-check --output="$RUN/logs/verify-%j.out" \
  --error="$RUN/logs/verify-%j.err" "$RUN/analysis.sbatch" verify)
printf 'WORK=%s\nRUN=%s\nanalysis=%s\nverification=%s\n' "$WORK" "$RUN" "$ANALYSIS_ID" "$VERIFY_ID"
```

The verification job starts only after successful analysis and uses a separate
Python process with the identical specification, input paths, source and environment.
Keep the specification/source immutable after submission. Slurm log destinations
are explicit submission arguments; shell variables are not used in `#SBATCH`
directives. On failure retain logs and partial diagnostics, investigate, and use
a new output directory; never overwrite or automatically resume an incomplete run.
No production execution or performance claim is established by this preparation.
