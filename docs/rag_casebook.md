# Retrospective deterministic Standard RAG casebook (RAG-06.7)

This CPU-only analytical consumer illustrates frozen validation observations.
It does not generate answers, search evidence, rerun attribution or official
scoring, perform retrieval, correct predictions, or assign causal explanations.
Implementation and tests use synthetic fixtures. **Reference-cohort case
selection and casebook generation must wait for independent review.**

## Trusted inputs and validation scope

Four required archives have independently established production SHA256 pins:

| CLI path | Archive | Trusted SHA256 |
| --- | --- | --- |
| `--objects` | `rag_object_diagnostics_v1_verified_archive.tar.gz` | `cbaa280c12769b63a36637737e8b982d1a82266c45c340309f45b6a212ce09fc` |
| `--coverage` | `rag_validation_coverage_v1_verified_archive.tar.gz` | `665f508c114b9b3ffe298eaf2968832958906c7fbf1baea49e5036b456e35c3f` |
| `--cross-model` | `rag_cross_model_diagnostics_v1_verified_archive.tar.gz` | `9369801f0fa010633a8a8b27830298c3774f01bdc4933994839b2e28be9cf311` |
| `--bundle` | `standard_rag_validation_bundle.tar.gz` | `500ea5581673986344e3b47a3ed2ddaf0f1b0dec3d86a9da924107c1fab5b4e6` |

The CLI requires all four `--ROLE-sha256` arguments explicitly. Calculating a
hash from an arbitrary input or trusting an unverified sidecar does not establish
trust. Library `Inputs`, `Pins` and `Limits` permit explicitly pinned synthetic
fixtures without imposing the production cohort size. Paths are operational
arguments and do not enter deterministic analytical payloads.

The existing bounded streaming reader validates each analytical archive's outer
pin, complete internal checksum inventory, supported safe member paths and
completion-output fingerprints. The cross-model completion's embedded RAG-06.5
manifest and its three parent completions are checked using the existing
provenance validator. Actual object/coverage archives must match their embedded
parent inventories and completions, including source snapshots. RAG-06.2 and
RAG-06.5 archives are not required as separate runtime inputs. Their absent
payloads are not claimed to have been independently reconstructed.

The inference bundle uses its existing nested-model reader: four nested archives,
each with a sidecar and a payload checksum inventory. Nested fingerprints must
agree with recorded experiment provenance. Raw and parsed inputs have complete,
unique ordered query coverage; strict parsing is replayed only to validate their
correspondence. Original numeric-token normalization and malformed-response
abstentions are preserved. No inference or official evaluation is run.

Analytical-reader defaults are 1 GiB compressed/member, 2 GiB expanded,
16 MiB per JSONL line, 32 MiB metadata, 10,000 entries and 2,000,000 records.
The separate legacy inference-bundle reader retains its tighter per-archive
bounds: 64 MiB compressed, 128 MiB expanded, 16 MiB per member and 256 entries.
The 572 MB coverage archive uses the streaming analytical reader, not that
legacy reader. These limits reject unsupported inputs rather than truncate them.

Joins use exact query IDs and `(model_id, query_id)`; group joins additionally
use `gold_id`. Ordered aliases, their hashes, original zero-based gold-group
indices and one-based evidence indices remain unchanged. Prediction nodes use
the existing official normalization/first-occurrence identity helper; this does
not perform matching. Four-model shared projections are checked with the native
cross-model alignment validator, without constructing its large aggregates.
Recorded numeric credit and comparison traces remain authoritative.

Recorded relationships are also checked for internal semantic consistency.
For numerical attribution, the original text must reproduce the archived parsed
operand; the existing trace validator checks skip states, visited indices,
comparison arithmetic and credited indices. It preserves binary64 arithmetic,
the official signed denominator, zero-gold skips and nonfinite quirks. This
validates the recorded scan without generating a new greedy assignment or score.

String edges must be the complete ordered compatibility graph implied by the
official-normalized aliases and retained prediction keys. Node occurrences and
identities remain bound to the original predictions. No maximum matching or
alternating-reachability classification is rerun; the recorded witness remains
non-authoritative even when every edge is compatible.

Numerical evidence witnesses use the separate frozen coverage definition:
finite Decimal operands with exact rational arithmetic, an absolute gold
denominator for 5% coverage, and exact-only matching at zero. Each recorded token
must agree with its normalized value, original alias and exact/tolerance policy.
The distance must equal `str(abs(Fraction(observed) - Fraction(gold)))`, including
canonical `0` for an exact match; equivalent but noncanonical fraction strings
are rejected. This checks an existing observation, not a new evidence search,
unit conversion or recomputation of coverage. These validation checks do not
change the selection policy, case schema or methodology version.

## Frozen policy: rag-casebook-selection-v1

Selection seed is integer `0`. A candidate contains only `slot`, `query_id`,
`Relation`, nullable `gold_id`, nullable `model_id` and `unit`.

Let S be a fully resolved string group with shared failure and eligible
`string_aliases`; P is its recorded five-stage any-alias body coverage pattern.

| Slots | Predicate | Analytical unit |
| --- | --- | --- |
| A1 | S, P=`00000`, `full_candidate_availability`, raw `verified_nonempty`, raw status `absent`, no excluded raw observation | Gold group |
| A2 | S, P=`00000`, `unresolved_discovery` | Gold group |
| A3 | S, P=`00000`, `partial_candidate_availability` or `resolved_no_usable_evidence` | Gold group |
| B1–B3 | S, P=`10000` | Gold group |
| C1–C3 | S, P=`11100` | Gold group |
| D1–D3 | S, P=`11111` | Gold group |
| E1–E3 | Fully resolved eligible string group, at least one M, packed status `absent` or `ambiguous_only` | Gold group |
| F1 | U, positive finite gold, unique nearest counterpart, recorded visited/rejected comparison for that counterpart, published defined ARE in `(0.05, 0.10]` | Model–gold |
| F2 | U, unique nearest counterpart, published defined ARE >= 1 | Model–gold |
| F3 | U, nonempty recorded `all_factors`, all counterpart candidates scale-eligible | Model–gold |
| F4 | M, eligible exact any-numeric-alias coverage, no unambiguous exact packed coverage | Model–gold |
| F5 | U, eligible tolerance any-numeric-alias coverage, unambiguous tolerance packed coverage | Model–gold |
| G1–G4 | Exactly one M and three U, one slot per model in frozen model order | Gold group |
| H1 | All four TP < gold cardinality; `awardWonBy`, cardinality > 100 | Query |
| H2 | Same incomplete-credit condition; `awardWonBy`, cardinality 21–100 | Query |
| H3 | Same incomplete-credit condition; non-award, cardinality 6–20 | Query |

U/M refer to recorded definite attribution, not new factual judgments. Ambiguous
attribution is not coerced into U or M. Numerical proximity refers to existing
diagnostics, not an assignment; counterpart credit, ties and comparison indices
remain in each selected case. Undefined metrics do not satisfy numeric thresholds.
No numerical operands are reparsed to create new diagnostics or matches.

Allocate exactly in this order:
`G1..G4, F1..F5, H1..H3, D1..D3, B1..B3, C1..C3, A1..A3, E1..E3`.

At most one case per query and at most four awards are selected. Rank remaining
candidates by the tuple:

1. Number already selected for this relation in the current category.
2. Number already selected for this relation globally.
3. Selection-key SHA256 (lexicographically ascending hexadecimal).
4. Exact `query_id`, then `gold_id or ""`, then `model_id or ""`.

The selection key hashes this exact JSON object:

```json
{"gold_id":null,"model_id":null,"policy_version":"rag-casebook-selection-v1","query_id":"...","seed":0,"slot_id":"H1"}
```

Use sorted keys, compact separators, Unicode UTF-8, no BOM/NaN/Infinity and one
terminating LF. H candidates have no focal group or model. Other group candidates
have a gold ID; only F candidates have a focal model. Different model–gold
candidates remain separate until eligibility and allocation are determined.
Case IDs hash the canonical object containing `policy_version`, `slot`,
`query_id`, `gold_id`, `model_id`. Extra evidence never enters either identity.

Per-slot accounting contains original eligible candidate count, distinct queries,
analytical unit, prior-query exclusions, award-cap exclusions, selected count and
shortfall reason. Exclusion buckets are disjoint: prior-query exclusion is applied
first. There is no quota relaxation, cross-category refill, manual replacement or
preference for interesting text. Every case records all eligible memberships for
its query, with each membership's focal identities. Maximum size is 27 queries;
shortfalls are valid, not errors. Empty-gold queries remain in input coverage but
cannot supply a focal gold group. They do not receive invented coverage scores.

## Enrichment, outputs and missing evidence

Selection is completed before witness enrichment. Original parsed predictions,
raw generations, recorded official TP/FP/FN, attribution edges and numerical
traces enrich all four models. A maximum-matching witness is explicitly
non-authoritative; definite group credit does not imply a uniquely responsible
prediction. H records have `focal_gold=null`, `coverage=null` and an exact gold
inventory reference, never an arbitrarily chosen representative gold group.

The coverage archive has evidence-unit metadata and bounded normalized witness
excerpts, **not full historical text or packed messages**. Case records state
this incompleteness explicitly. All focal witness references and witness bodies
are retained once. Evidence-unit metadata retains historical page/revision IDs,
source URLs and any recorded enclosing source spans. Heading/title observations
remain separate. Original literal heading-like text inside a passage is not
removed. No exact normalized-to-original alignment is invented.

For H cases retain a query-wide witness inventory reference/count and only the
four smallest witness IDs as deterministic previews. Markdown shows at most
four excerpts per case, sorted by witness ID, with omitted counts. Focal case
machine records retain all witnesses even when Markdown omits excerpts.
Normalized offsets are half-open Unicode-codepoint positions in the normalized
unit, not raw historical text. Ambiguity, excluded observations and placeholder
origin uncertainty are preserved. Unknown ranks/scores remain unknown; only
frozen retrieved ranks and packed positions are presented.

| Output | Contents |
| --- | --- |
| `cases.jsonl` | Slot-ordered case identities, all overlapping memberships, exact query/focal identities, four model records, coverage, witnesses, source/inventory references, incompleteness and limitations |
| `casebook.md` | Deterministic escaped presentation, original raw responses and bounded normalized excerpts; no automatic human explanations |
| `manifest.json` | Completion, policy, seed, ordered models, validation fingerprint, all trusted inputs, candidate accounting, code/environment and output hashes |

Source/model strings in Markdown are escaped in HTML text/preformatted elements,
so model markup is not executed. Canonical analytical serialization has no new
wall-clock timestamps, runtime measurements or machine-specific operational
paths. Source-record fingerprints still refer to exact original bytes.

Later full-context enrichment requires a separately reviewed frozen evidence
input contract. It must preserve the selected identities, retain explicit mode
provenance and never trigger reselection. Optional text is not a selection input.

## CLI and verification (proposed after independent review)

Existing Python 3.11+ CPU project environment suffices; no new dependencies,
models, tokenizer downloads or GPU are required. The imported frozen coverage
utilities use the project's already installed preprocessing/evaluation extras.
The output parent must exist and the destination must be fresh.

```powershell
$a = 'C:\Users\user\Downloads'
$casebookArgs = @(
  '--objects', "$a\rag_object_diagnostics_v1_verified_archive.tar.gz",
  '--objects-sha256', 'cbaa280c12769b63a36637737e8b982d1a82266c45c340309f45b6a212ce09fc',
  '--coverage', "$a\rag_validation_coverage_v1_verified_archive.tar.gz",
  '--coverage-sha256', '665f508c114b9b3ffe298eaf2968832958906c7fbf1baea49e5036b456e35c3f',
  '--cross-model', "$a\rag_cross_model_diagnostics_v1_verified_archive.tar.gz",
  '--cross-model-sha256', '9369801f0fa010633a8a8b27830298c3774f01bdc4933994839b2e28be9cf311',
  '--bundle', "$a\standard_rag_validation_bundle.tar.gz",
  '--bundle-sha256', '500ea5581673986344e3b47a3ed2ddaf0f1b0dec3d86a9da924107c1fab5b4e6',
  '--output', "$a\rag_casebook_v1"
)
.\.venv\Scripts\python.exe -B -m llm_kbc.rag_casebook @casebookArgs
# A separate fresh process, with identical immutable inputs and source:
.\.venv\Scripts\python.exe -B -m llm_kbc.rag_casebook @casebookArgs --verify
```

Do not execute the reference command during implementation. For a replay, use
a distinct fresh destination and another Python hash seed. Completion is
published last, after payload hashes and source/input checkpoints. Interrupted
directories cannot verify and cannot be reused automatically. Strict `--verify`
reconstructs selection, enrichment and presentation from original trusted inputs,
rejecting even consistently rehashed output changes. It does not claim another
native evidence/tokenizer replay or rerun frozen upstream scoring/matching.

All repository Python helpers and vendor provenance/license files receive raw
source-byte fingerprints. Historical source bindings remain distinct. Hashes
do not attest already-loaded code; use immutable source/input copies and separate
fresh generation, verification and replay processes. Residual filesystem races
and change-and-restore attacks are not eliminated.

## Human annotations and limitations

Keep annotations in a separate, human-managed document keyed by immutable
`case_id`. Suggested fields: `verified_observations`, `interpretation`,
`alternative_explanations`, `supporting_references`, `uncertainty`, `annotator`,
`annotation_revision`. Unknown or conflicting explanations must remain explicit.
Do not edit deterministic casebook files to insert interpretations.

Mentions do not establish relational support, factual truth or inferability.
Missing coverage does not establish missing knowledge; covered failures do not
prove ignored evidence. Exclusive successes do not establish uniquely learned
facts. Scale flags do not prove unit errors. All models record a 512-token
generation budget, but generated-token counts and stopping reasons remain absent;
an unclosed array does not establish exhaustion. Historical dirty flags, native
replay limitations, shared-evidence dependence, validation-selection bias and
relation/cardinality confounding remain. Case studies do not establish RAVEC
effectiveness or novelty.

## Resources and tests

The reference coverage archive expands to approximately 572 MB, including a
430 MB query inventory. Analytical archives are streamed and only wanted members
are spooled to anonymous files outside the repository. Compact query memberships,
shared unit metadata and witness-reference indexes are held in memory; witness
bodies are streamed, retaining selected focal bodies and bounded H previews.
Only selected large query inventories are retained in a second pass. This is
not an out-of-core implementation for arbitrary corpus sizes. Existing archive,
line, metadata and record limits fail closed instead of silently truncating.

Synthetic resource measurements are reported separately by the tests. They do
not establish full-cohort runtime or peak memory. No real selection is authorized
before independent audit. Conservative CPU/RAM/scratch provisioning remains an
operational estimate, not an observed production requirement.
