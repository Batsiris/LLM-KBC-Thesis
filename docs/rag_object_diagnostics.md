# RAG-06.3: retrospective object and numerical diagnostics

This CPU-only extension preserves the frozen RAG-06.2 implementation and outputs.
It uses validation gold only for retrospective analysis of already frozen
predictions. It does not retrieve evidence, construct prompts, generate answers,
repair predictions, infer factual truth, or establish RAVEC effectiveness.

**The real validation diagnostic execution is deferred until independent audit.**
The commands below are proposed commands, not a record of successful execution.

## Invocation

Use the existing environment with the evaluation extra (pandas). No new package,
model, tokenizer assets, network access or GPU is needed. Local Git objects must
include the historical experiment source commit.

```bash
python -B -m llm_kbc.rag_object_diagnostics --help
python -B -m llm_kbc.rag_object_diagnostics \
  --bundle "$ARCHIVE/standard_rag_validation_bundle.tar.gz" \
  --checksum "$ARCHIVE/standard_rag_validation_bundle.tar.gz.sha256" \
  --gold data/lm_kbc_2026/val.jsonl \
  --parent-analysis "$ARCHIVE/rag_error_analysis_v1" \
  --parent-archive "$ARCHIVE/rag_error_analysis_v1_verified_archive.tar.gz" \
  --output "$ANALYSIS_PARENT/rag_object_diagnostics_v1"
```

Run the same command with `--verify` to reconstruct completed output semantics
from the original inputs, without publication. All six path arguments remain
required. On Windows, use `.\.venv\Scripts\python.exe -B` and explicit quoted
paths; the CLI itself contains no machine-specific paths.

The destination must be new with an existing parent and must be separate from
the parent analysis and gold directory. Existing and symlinked output paths are
refused. Inputs and each generated/read diagnostic file are limited to 64 MiB;
the existing nested-archive limits also apply. Oversized outputs fail before
publication, without truncation.

## Pinned inputs and authority

| Input | Expected value |
|---|---|
| Transfer bundle SHA256 | `500ea5581673986344e3b47a3ed2ddaf0f1b0dec3d86a9da924107c1fab5b4e6` |
| Validation gold SHA256 | `ba86b53ac38eb4b23b80391b291e5987ff4bbfe79827596fc09751b1bb0ce2be` |
| Parent archive SHA256 | `2724f21cea2b3694a96aa0a1cbd74ce723e7e26e871d61df4119305c1d52c1aa` |
| Parent queries SHA256 | `aab74ec0780e9eaf3d8ce1a4440c7cf2efe2fab864bc360577261e7b1947c76f` |
| Parent summary SHA256 | `019c619d8a6144d861190e135b55c5edf3ba572f52075ca05763eae91f09bfd7` |
| Historical inference source | `f7db866d737a5ec8c96e4512fd274c2fb3f11836` |
| Official evaluator | `e079024b809568f28cded5537203dfd52f5b04ae` |
| Shared packing identity | `1e89f1f8f26edb040002865741e47b7cb49a148fc230439628a832642d8858f2` |
| Official numerical tolerance | 0.05 |

The CLI fixes these pins. The frozen `Expectations` library argument supports
explicit alternative fingerprints/counts for synthetic tests only; none are
inferred from supplied bytes or exposed as CLI overrides.

The pinned parent archive is an independent byte authority for **all three**
parent outputs, including `manifest.json`. Its internal SHA256SUMS inventory,
source snapshots, source revision and uncommitted-execution record are checked.
Parent self-reported output hashes alone are insufficient. The archive's exact
ten-file inventory is required. Current frozen parent source/test/docs bytes
must match the archived snapshots; preserve their line endings when checking out.

The existing archive reader and `_validate_run()` reconcile original prediction,
raw/failure/completion artifacts, model roster, source hashes against historical
Git objects, parsing/abstention, report provenance and all official aggregates.
Every parent query record and the complete parent summary are reconstructed in
memory and compared exactly. The publishing parent `analyze()` is never called.

The parent's execution HEAD predates its source commit: source was uncommitted
at execution. That historical HEAD and archived bytes remain intact rather than
being rewritten to the current commit. Historical inference dirty-flag causes
remain unverified. Archive consistency is not authorship/factual authentication
or local replay of native evidence and tokenizer verification.

## Stable identities and representation

Gold IDs are SHA256 of canonical JSON containing `identity_schema`, domain
`gold_group`, benchmark, split, exact gold-file SHA256, exact `SubjectEntity`,
exact `Relation`, and zero-based `gold_group_index`. Canonical JSON is UTF-8,
sorted keys, compact separators, no NaN, and one terminating LF. No identity
string is normalized. Query IDs use a separate `query` domain without the index.

All original alias strings and their ordered-array fingerprint are preserved.
The existing evidence diagnostic's one-based `object_index` equals this
`gold_group_index + 1`, exposed as `evidence_object_index`. IDs identify benchmark
groups, not globally resolved entities. Shared/identical aliases never merge groups.
The same group has the same ID across models; a changed dataset fingerprint does not.

Prediction IDs additionally bind model ID, experiment/run identity, prediction
file SHA256, query ID, retained index and normalized key. Retained predictions
preserve the first original representation and all original occurrence indices
and strings. Deduplication is the unchanged official normalization, even for
numeric relations and empty normalized strings. Duplicate occurrences are not
new scoring nodes. No model-generated alias defines a gold ID.

## String attribution

The graph has one node per gold group and retained normalized prediction.
Compatibility means exact equality under official `normalize_string()` with any
gold alias. This uses upstream NFKD/apostrophe/punctuation behavior, not the
different lexical-mention normalization in `rag_evidence_coverage.py`.

Deterministic iterative Hopcroft–Karp uses original-index traversal. Its maximum
cardinality must equal official TP. It has O(E sqrt(V)) matching complexity plus
O(V+E) reachability and O(V+E) graph storage; alias normalization adds input-text
cost. Explicit stacks avoid recursive DFS depth limits.

Orient nonmatching edges gold-to-prediction and matching edges
prediction-to-gold. Traverse from free gold nodes, and from free prediction nodes
in the reversed graph. Isolated nodes are `definitely_unmatched`; other nodes
reachable from free nodes on their own partition are `ambiguous`; remaining
nodes are `definitely_matched`. Status refers to **all maximum matchings**.

The separate witness field is a deterministic non-authoritative maximum
matching. Compatibility edges are not assignments, and some compatibility edges
belong to no maximum matching. Multiple compatible neighbors do not establish
matched-status ambiguity. A perfect graph can have nonunique partners while all
nodes are definitely matched. Exact FN remains G−TP, not the number of isolated
or definitely-unmatched gold groups. Every status population must accommodate
the official matching cardinality.

## Numerical credit and supplementary distances

The trace reproduces `numeric_true_positives()` after official first-occurrence
prediction deduplication: comma removal, Python float conversion, first gold alias,
original prediction/gold order, and first eligible unmatched gold satisfying
`abs(p-g)/g <= 0.05`. It records only actually visited groups; scanning stops at
credit. Skips identify already credited, unparseable first-alias and zero gold.

Zero gold never earns credit upstream. The signed gold denominator can credit
large discrepancies against negative gold, including infinity predictions.
NaN/infinities follow the actual upstream comparisons, not corrected arithmetic.
Statuses are `official_greedy_matched` and `official_greedy_unmatched`, not
maximum-matching invariance. Official G/P/TP and therefore FP/FN must agree
exactly with upstream and parent records before publication.

Each parsed value preserves its text, classification and finite value/float hex.
Positive/negative zero, unparseable, NaN and signed infinity remain distinct.
Official nonfinite comparison results are tagged, never emitted as JSON numbers.

Supplementary metrics are p−g, absolute error, absolute/signed relative errors
with denominator abs(g), p/g, g/p, and log10(abs(p))−log10(abs(g)). For finite
parsed operands, algebraic distances/ratios use exact `Fraction` representations
of the **parsed binary64 values**, with one rounding for finite JSON output.
Logs use Python math on those binary64 values. This supplementary arithmetic does
not replace the official floating-point comparison or reinterpret original strings
as exact decimal measurements.

Subtracting separately rounded binary64 logarithms can suffer cancellation for
very close magnitudes. For `g = 1e308` and `p = math.nextafter(g, 0)`, the reported
logarithmic difference is `0.0`, although a high-precision reference is approximately
`-8.6678e-17`. A zero logarithmic difference does not establish exact equality of
magnitudes. Signed deviation and the other existing diagnostics remain available;
the logarithmic calculation and its recorded policy are unchanged.

Every metric has `{value, reason}`. Zero denominators/log domains, unparseable or
nonfinite inputs, arithmetic overflow and underflow produce null with explicit
reasons. Official credit is retained regardless of distance eligibility.

Three populations remain separate:

1. Official credited pairs, including credit with undefined distances.
2. Unmatched gold anchors against all finite retained predictions.
3. Unmatched prediction anchors against all finite first-alias gold values.

Nearest selection compares exact rational absolute distances, avoiding false ties
when ordinary float subtraction overflows. All ties retain original index order;
already-credited counterparts are explicitly marked. Proximity never adds TP.
Each metric aggregates once per anchor only when defined and identical across
all tied candidates; otherwise `tie_undefined`/`tie_disagreement` is recorded.
Missing counterparts and absence of finite counterparts have different reasons.
Parent parsing status distinguishes malformed-generation abstention from parsed
empty responses, even when both yield an empty prediction list.

## Scale hypotheses and statistics

The fixed factors are 10^k for k=−6…+6 excluding zero, plus the area-only factor
`2.589988110336` and its reciprocal. [NIST's revised conversion factors](https://www.nist.gov/pml/us-surveyfoot/revised-unit-conversion-factors)
give one international square mile as 2,589,988.110336 square metres. This
reference and conversion statement were supplied in the approved task; no live
reference verification or network request was performed during implementation.

For positive finite operands, r=p/g flags a factor f when
`abs(r/f−1) <= 1/100`. This formula is evaluated exactly on parsed binary64
operands with rational factors and threshold; it is separate from official 5%
scoring. Decimal conversion constants and reciprocals are represented exactly
as rationals in the recorded policy. Multiple flags are retained.

Each candidate retains flags. Tied anchors additionally report any/all-candidate
flags. The any denominator requires at least one eligible candidate; the all
denominator requires every candidate to be eligible. Both have total population,
eligible and exclusion counts. Flags are scale hypotheses, not established unit
errors; predictions are never rescaled. Other factors and evidence interpretation
are deferred. Relation summaries contain only applicable factors: area conversion
factors are absent from capacity summaries rather than reported as tested zeros.

Summaries group each directional population by model and numerical relation.
Each metric records total, eligible and excluded-by-reason counts, median and
Type-7 q25/q50/q75/q90/q95: h=(n−1)q with linear interpolation. Interpolation uses
exact rational arithmetic on published finite observations before conversion.
Empty populations and unrepresentable quantiles have null values with explicit
`statistic_reasons`. Conditional statistics are not population-wide estimates.

## Artifacts, verification and publication

Only four files are produced:

- `objects.jsonl`: one model/query record including empty queries; parent record
  hash, query identity, raw-response hash, parsing status, original score, gold
  groups/IDs, prediction mappings, policy, compatibility edges and separate witness.
  String statuses and numerical greedy statuses have distinct policy labels.
- `numerical.jsonl`: one numerical model/query record including empty cases;
  parsed classifications, exact trace, statuses, and the three populations with
  per-candidate/anchor metrics and scale flags. Indices join to the corresponding
  object record; they are not independent semantic entity IDs.
- `summary.json`: unique query/group IDs, reconciled attribution counts and
  status populations, plus model/relation/population numerical summaries.
- `manifest.json`: schema/policy, all original/parent input fingerprints and
  expectations, parent execution HEAD, model order, record counts, evaluator,
  historical source/packing/dirty flags, current code fingerprints and environment,
  per-model run/prediction fingerprints and profile, output hashes and limitations.
  Relevant helpers include `candidate_audit.py`, the indirectly executed
  `bm25_retrieval.py` fingerprint validator, and
  vendored evaluator/license/provenance.

The inherited no-assignment-witness limitation is explicitly scoped to RAG-06.2's
count-first analysis. RAG-06.3 produces deterministic, non-authoritative maximum-
matching witnesses, separate from invariant matched-status attribution. All other
applicable parent limitations remain in the new manifest; the parent is unchanged.
Strict verification rejects missing or incorrect helper fingerprints, and a
synthetic execution-profile regression checks that every executed repository
helper is individually fingerprinted.

Records follow model roster, original gold-file order, then original object and
retained prediction indices. JSON is canonical and finite. No execution times,
wall-clock timestamps or temporary absolute paths enter analytical payloads.
Byte-identical replay requires the same source, inputs, execution HEAD and environment.

All validations and parity gates finish in memory before directory reservation.
Inputs and code are checked again; each payload uses atomic hard-link no-clobber
publication, with the completion manifest last. Interruptions can leave orphan
files but not a valid complete publication. Preserve failed directories and use
a new path. Hard-link support is required; this is not a distributed crash-durability
or multi-file transaction guarantee.

`verify()`/`--verify` requires original inputs and independently reconstructs all
diagnostic records, summaries, bindings and output hashes. It rejects rehashed
semantic contradictions, incomplete/extra files and malformed schemas. It is not
a checksum-only reader. A recorded execution HEAD may differ after an identical
code commit: its syntax/local Git existence is checked and all used code hashes
must match. Its historical execution authenticity is not reconstructed.
Frozen helper RecursionError/AttributeError failures are contained at this new
module's boundary; their original behavior remains unchanged.

## Deferred research and verification

Gold IDs support later alignment with historical raw articles, reconstructed
cleaned sections, eligible passages, frozen retrieved top-k and final shared
packed evidence. Native model serialization is a separate verification layer.
No stage mention coverage or retrieval causality is implemented here.

Retain retrospective-validation scope, unresolved historical dirty flags,
archive-only verification, benchmark incompleteness/alias ambiguity, and the
confounding of high cardinality with awardWonBy. Benchmark-unmatched predictions
are not automatically hallucinations. Object IDs are not resolved Wikidata IDs.

Tests use synthetic data only: exhaustive tiny-graph matching oracles, large
graphs, direct official numeric parity, numerical/tie/scale/quantile edge cases,
IDs, strict parent/archive checks, semantic tampering, deterministic replay and
publication failures. Production cohort counts are later sanity checks, never
hardcoded diagnostic results. Real execution awaits independent audit.
