# RAG-06.4: five-stage validation evidence mentions

This separate, CPU-only retrospective diagnostic preserves the three-stage
training diagnostic and all completed experiments. Gold is used only to inspect
an already frozen evidence chain. A mention is **not** relational support,
factual correctness, inferability, or causal attribution. No predictions enter
the matching algorithm; retrieval–generation joins are outside this milestone.

Implementation testing uses synthetic artifacts only. Real pilot/full execution
must wait for independent audit and controlled Aristotle preparation.

## Inputs and production authority

`python -B -m llm_kbc.rag_validation_coverage --help` needs no GPU or model.
Use the existing environment with the evaluation and preprocessing extras;
`mwparserfromhell==0.7.2` must already be installed. No new dependency is required.
Local Git objects must include historical inference commit
`f7db866d737a5ec8c96e4512fd274c2fb3f11836` and the explicitly bound collector
source revision `9d2b8d11ac7ed25b32b72da307a79bd901546bcb` described below.

The CLI fixes the independently recorded production hashes in `PINS` and
`Profile`: validation gold/identity projection/identity manifest, discovery and
manifest, corpus and manifest, passages and manifest, preprocessing diagnostics,
assembly manifest, frozen checksum inventory, retrieval and manifest, contexts
and manifest/configuration, object archive and archived `objects.jsonl`.
Expected validation query count is 475 and frozen checksum entry count is 13,827.
These are input-contract checks, **not expected coverage results**. Synthetic
library tests explicitly supply another immutable `Profile`; the CLI does not
offer overrides for production pins or counts.

The identity manifest is an independently pinned JSON object. No invented
identity-manifest schema is assumed. The actual identity rows must contain only
`SubjectEntity` and `Relation` and exactly match the complete ordered gold
projection. Empty/duplicate/unknown pilot selections are rejected.

The verified object archive and external checksum must agree. Its exact payload
inventory, internal checksums, completion output hashes, cohort provenance and
independently pinned objects bytes are checked. Every model's complete ordered
gold identities/aliases must agree with gold. Prediction values/statuses are not
matching inputs and are not diagnostic outputs.

Every entry of `frozen_corpus_SHA256SUMS` is freshly verified, including referenced
article-store and revision-cache files. Inventory paths must remain beneath the
explicit checksum root (default: inventory parent). All required assembly files
and every article-store/revision-cache file must be listed; file presence alone is insufficient.
This full revalidation remains an Aristotle execution gate, not a local result.

Consumed discovery-cache envelopes are additionally bound by relative
`<request-key>.json` identities and exact SHA256/byte counts in the completion
manifest's `discovery_cache` map. Their authorities are the request hashes and
envelope hashes in the independently pinned discovery records; native offline
replay still validates the request, response and selection semantics. Repeated
references to the same cache entry share one binding. Unconsumed cache files are
not evidence inputs and are not added to this map.

Native readers verify discovery/cache replay, aggregate/store/cache evidence,
passage eligibility, frozen rankings and logical contexts. Existing reader BM25
reconstruction is integrity verification only; no alternative rankings are made.
No live acquisition, retries, pagination, model loading or tokenizer loading is
performed. Structural context validation does not establish native token counts.

Historical discovery, assembly, retrieval and context implementation hashes are
checked by stage against Git source. The default source reference remains
`f7db866d737a5ec8c96e4512fd274c2fb3f11836`. Executing native helper source must
match that reference after **only** CRLF-to-LF checkout handling, except for the
single historical producer binding below. Exact preprocessing source equality,
pinned parser/configuration and byte-for-byte regeneration of passages and
diagnostics remain mandatory. Historical producer hashes are never replaced.

The original single-revision assumption rejected the real frozen discovery
artifact because its collector source predates the assembly collector. The
`frozen-discovery-v2-collector-compatibility-v1` policy permits exactly:

| Binding | Required value |
|---|---|
| Stage/schema | `discovery` / `wikipedia-article-discovery-v2` |
| Actual discovery manifest SHA256 | `d963621d70245814bf631604f38ab6be7cb64788d12c6855832162f113f7d274` |
| Historical helper path | `src/llm_kbc/wikipedia_collect.py` |
| Recorded historical SHA256 | `9d980c14fefc7d279987a43043a55dce5cb4418117b6009b6abc35e6d27fa872` |
| Historical helper source revision | `9d2b8d11ac7ed25b32b72da307a79bd901546bcb` |
| Required execution source reference | `f7db866d737a5ec8c96e4512fd274c2fb3f11836` |
| Execution reference collector SHA256 | `ad3b0c87bbe7e6ce04f66214ec2298615582dd51a401c516c32bd28196052bac` |

The exception hashes the original manifest bytes, compares the supplied parsed
manifest to those bytes, verifies both exact Git source hashes, and requires the
current collector to equal the later source under the existing LF/CRLF rule.
It additionally executes the native discovery loader offline against the original
discovery records, selected articles and caches, compares its returned manifest,
and rechecks the manifest fingerprint. A stage name, self-reported pin or matching
Git blob alone cannot authorize compatibility. Missing/corrupt caches, altered
selection or unsupported bindings fail closed. No network fallback occurs.

Source inspection established that the collector changes add versioned hidden
historical revision availability handling in `article_outcome()` and its policy
validator/constants. Discovery instead uses unchanged cache, JSON, timestamp,
ID/title and exception behavior; it never invokes that revision classifier.
This is a specific reviewed dependency-path justification, complemented by native
offline reconstruction, not a general equivalence claim between collector versions.
Assembly continues to use the later collector and its recorded availability policy.
The older revision identifies a helper source blob, **not** the complete discovery
execution commit. Unknown stage/helper/hash combinations remain rejected; this is
not a configurable historical-hash allowlist. Do not edit frozen manifests.

`manifest.json.historical_source.files[stage][helper]` now distinguishes stage,
recorded hash, historical source revision/path/Git blob hash, current source
reference/hash and exact current checkout hash, plus the compatibility policy.
The exception includes its fixed justification/scope and successful native-replay
status. The top-level `commit_scope` identifies the default reference rather than
claiming a common execution commit for all stages. No local paths or timestamps
enter this provenance. Semantic verification reconstructs these fields.

Synthetic compatibility tests explicitly mock only the fingerprint boundary for
the unavailable production manifest bytes while replaying real synthetic caches
and actual pinned Git sources. They do not prove that the real manifest or full
Aristotle chain has passed the revised implementation. PINS, CLI and production
Profile are unchanged. The four analytical payloads are expected to remain
byte-identical for unaffected fixtures; manifests change only for policy/source
provenance and implementation fingerprints. A new audited transfer and controlled
pilot are still required; previously transferred source bytes remain untouched.

Original per-model historical dirty flags are retained from the pinned archive;
the new execution also records its own Git HEAD and dirty flag. Those execution
flags are historical records, not reconstructed explanations of their causes.

## Five stages

| Stage | Exact scope |
|---|---|
| `historical_raw` | Successful query-associated historical revisions, including zero-passage documents; separate raw body slices between top-level heading spans |
| `cleaned_sections` | Frozen cleaner output per section; never concatenated passages |
| `eligible_passages` | Exact query-specific native evidence pool |
| `frozen_retrieved` | Frozen hits, preserving ranks, scores, identities and text |
| `shared_packed` | Retained decoded `evidence[i].text`, identical to the corresponding frozen hits |

Raw body slices preserve original characters and offsets and never concatenate
separated fragments. Article title and raw heading observations are separate
from body coverage. Cleaned sections exclude heading nodes according to the
frozen cleaner. Literal text already inside frozen passage bodies is never
removed, even when it resembles a heading or preprocessing label.

Each distinct document undergoes two independent frozen AST passes: passage and
diagnostic regeneration, then cleaned-section reconstruction. Regenerated
passages and diagnostics must exactly equal archived records. The results are
shared across associated queries; they are not recomputed per gold object/model.
Source blocks are enclosing provenance, not exact raw-to-cleaned alignment.

Zero-passage documents retain raw/cleaned units, including empty units. Unresolved,
unavailable, excluded and zero-passage outcomes retain native reasons. Verified
empty evidence is different from missing/corrupt evidence: the latter cannot
publish a completed analysis. Stage availability is `verified_nonempty` when
at least one body has non-whitespace text, otherwise `verified_empty`.

## Matching policies

String matching reuses NFKC, Unicode casefolding, collapsed whitespace, retained
accents/punctuation and Unicode letter/mark/number/underscore boundaries. There
is no fuzzy matching, alias generation or cross-unit concatenation. Primary
means first dataset alias, not a claim of canonical real-world naming.

Shared normalized aliases, short aliases, short uppercase codes and the existing
fixed common-word list remain ambiguous. Normalization-equivalent aliases share
the union of ambiguity reasons. Original alias indices, duplicates and ordering
remain traceable. Ambiguous-only occurrences do not establish coverage but their
syntactically eligible groups stay in denominators. Empty/malformed aliases fail;
punctuation-only string aliases are explicitly unsupported.

Numerical relations have separate `numeric_exact_*` and `numeric_tolerance_*`
primary/any-alias policies. The existing conservative grammar accepts attached
ASCII signs, ASCII digits after normalization, decimal points and correctly
grouped thousands commas. Scientific notation, decimal commas, malformed
grouping, separated signs, embedded identifiers, URL/expression components and
other inherited excluded fragments are not repaired. Unsupported numeric gold
has explicit ineligibility reasons and never falls back to string matching.

Accepted values are parsed directly as `Decimal`. Exact matching tests equality.
Supplementary tolerance matching tests `abs(m-g) <= abs(g)/20`, using exact
rational coefficients derived from Decimal; Decimal context precision cannot
change a decision. Zero permits exact zero only; negative gold uses its absolute
value. No unit conversions or rescaling occur. This is supplementary mention
coverage, **not** official numerical scoring or one-to-one entity attribution.
Multiple distinct gold values can have overlapping tolerance windows.

All occurrences, including overlaps and excluded/ambiguous observations, are
retained for matching aliases. Marker shape alone never establishes generated
origin. The placeholder-origin policy records these classifications:

- `literal_historical`: a marker in raw body/heading/title text, or a marker in
  a cleaned source block whose emitted text exactly equals its historical raw
  source slice. These observations remain eligible for mention coverage.
- `generated_preprocessing`: an entire emitted source block exactly equals the
  frozen cleaner's ` [UNPROCESSED {kind}] ` result, with a matching `unprocessed`
  event, exact source-block identity, original raw text and raw-text checksum.
  Only overlaps with these proven generated spans receive the exclusion
  `proven_generated_placeholder`. Witnesses retain the event fingerprint and
  source-block provenance.
- `unresolved`: marker-shaped text without this proof. It remains a lexical
  observation with the explicit `placeholder_origin_unresolved` flag. An
  unrelated event, or a marker string identical to another generated occurrence,
  cannot supply the missing proof. Nested/mixed rendered blocks are deliberately
  unresolved when the frozen diagnostics lack an exact emitted-span contract.

The retained `literal_placeholder_marker_overlap` flag describes overlap with
marker-shaped text, a projected fragment or a conservative uncertainty envelope,
not historical origin; `placeholder_origin.classification` supplies the explicit
origin decision.

All marker intervals are detected in the complete normalized cleaned section,
including unresolved intervals. NFKC, casefolding and whitespace collapse are
applied before detection, as for matching. Whole-block source proofs enrich only
exactly aligned complete marker intervals; a failed alignment or a marker crossing
rendered block boundaries remains unresolved without an invented raw span.

Intervals use half-open normalized Unicode-codepoint offsets. Every intersecting
interval is clipped to the passage word window, including partial intersections.
A fragment such as `template]` or `100]` retains its unresolved annotation even
when `[UNPROCESSED` falls outside the window. If normalized section/window
alignment cannot be established, the entire normalized window is conservatively
annotated `unresolved`, with `projection: unverified-normalized-section-window`;
this is an uncertainty envelope, not an exact marker or historical source span.
The original passage text is retained.

An observation intersecting any unresolved component is classified `unresolved`,
even if another component is proven literal or generated. Component intervals
and available proofs remain in `placeholder_origin.source_blocks`; unresolved
components need not have a `source_block` field. Only when every intersecting
component is resolved can the observation be wholly literal. An independently
proven generated overlap still receives `proven_generated_placeholder`, including
a mixed generated/unresolved observation; uncertainty alone never excludes one.
The versioned placeholder policy is recorded in the completion manifest.

Stages 3–5 reuse the same passage unit and origin interpretation. Repeated
identical markers with different source blocks remain separate observations.
This narrow source-block proof does not establish a general exact raw-to-cleaned
alignment. Document-level events still carry no exact origin claim for other
text. Generated table labels and all frozen body text remain unchanged; retained
lexical observations never establish factual or relational support.

Compared with the pre-remediation implementation, literal and unresolved marker
observations can now establish unambiguous mention coverage when the alias is
otherwise eligible. Proven generated observations remain excluded, including
partial markers in passage windows. Marker-bearing unit/witness identities and
affected coverage summaries can consequently change. Unaffected observations
retain the same matching, identity, coverage and denominator semantics.

The Phase C.3 correction specifically restores missing uncertainty on chunked
markers and prevents partial literal proof from concealing another unresolved
component. Relative to the pre-C.3 snapshot, the confirmed reproduction fixtures
retain coverage, eligibility, transitions and denominators. Their origin
annotations, marker-bearing unit/witness fingerprints and dependent references
change. Unaffected analytical payloads remain byte-identical; manifests record
the revised policy and implementation fingerprints. This differs from the earlier
false-exclusion correction described above, which intentionally changed coverage.

## Output contracts and aggregation

| File | Contract |
|---|---|
| `queries.jsonl` | Original input order/index, exact query ID, gold count/IDs, native source availability, per-stage unit inventories and rank/packed-position maps; title/heading inventory separate |
| `objects.jsonl` | Once per unique gold group in original group order; original aliases and fingerprints, original alias indices, applicability/eligibility, six named policy views, five-stage patterns and heading observations |
| `witnesses.jsonl` | Deterministic witness IDs; query/gold/alias/unit provenance, text hashes, normalized half-open Unicode-codepoint offsets, bounded excerpts, ambiguity/exclusion/origin flags, stage positions and exact numeric distance fractions |
| `summary.json` | Independently reconstructible object-micro and query-macro coverage, explicit denominators, patterns and all adjacent transitions |
| `manifest.json` | Completion marker, policies, selected scope/queries, input/inventory/consumed-discovery-cache fingerprints, historical source bindings, all package helper fingerprints, environment and output hashes |

The exact RAG-06.3 `gold_identity()` contract is reused, including original
zero-based group index and one-based `evidence_object_index`. IDs identify gold
groups, not globally resolved entities. Each group is counted once, not four
times across models. Witnesses shared by primary/any-alias views or identical
passage bodies across stages are referenced rather than repeatedly serialized.
Full article text is not copied into object records.

Patterns can gain/lose coverage between raw, cleaned and constructed stages.
Stages 3->4->5 are subsets of unchanged bodies; an unambiguous coverage gain
fails the subset invariant. All transition counts are descriptive, never causal.

For every named policy, applicability is separate from unsupported alias grammar.
Micro coverage divides covered by eligible groups. Query-macro averages each
query's eligible-group fraction, excluding only queries with zero eligible
groups. Ambiguous groups remain eligible. Empty-gold queries remain in accounting
without an artificial coverage score. Verified-empty evidence remains in cohort
denominators; separate evidence-available summaries select verified-nonempty
stage bodies and report their own denominators. Overall, relation, cardinality,
joint relation/cardinality and source-availability strata are reported. High
cardinality and `awardWonBy` are confounded; stratification does not resolve that.

Canonical output is UTF-8, sorted compact JSON keys, no nonfinite JSON constants
and a terminating LF. No wall-clock time, runtime measurement or absolute input/
output paths enter deterministic payloads. Scope and pilot identity-file hashes
are explicit. Reordered pilot lists do not reorder the frozen dataset.

## Publication, verification and resource bounds

Outputs require a fresh destination with an existing parent, outside protected
inputs/stores/caches. Symlinked paths are rejected. Exclusive directory creation
prevents concurrent publishers from sharing a destination. Each file uses the
existing no-clobber hard-link publisher; a completion manifest is published last.
An interruption may leave an orphan directory; preserve it and use a new name.
An orphan cannot pass strict verification and is never silently resumed.

All required upstream byte bindings and current helper sources are checked at
three checkpoints: before analytical processing, after processing, and after
payload publication immediately before completion publication. Each checkpoint
rechecks independently pinned inputs, the frozen inventory and all referenced
files, consumed discovery caches, and source fingerprints. Within a checkpoint,
the same resolved file is hashed only once even if it belongs to multiple input
categories; hashes are never reused across checkpoints. Published analytical
payloads must also equal the expected bytes before completion. Missing, replaced
or corrupted required inputs prevent completion; consistently rehashed downstream
artifacts cannot supersede independent production pins.

**Upstream inputs must remain immutable throughout analysis and publication.**
Repeated hashing detects persistent mutations at these checkpoints; it is not
an atomic filesystem snapshot or a guarantee against every time-of-check/time-
of-use race. No filesystem locking/isolation is introduced. Stronger guarantees
require operationally isolated read-only snapshots, not claims about hashing.

`--verify` regenerates coverage, witnesses and summaries from the original frozen
inputs and compares exact bytes and provenance. Consistently rehashed output
contradictions are rejected. It is not checksum-only verification. An existing
execution Git HEAD remains historical metadata when identical code is verified
after a later commit. No extra output files are accepted.

All package Python sources and vendored evaluator license/provenance are
fingerprinted, intentionally a conservative superset of executed helpers.
Synthetic execution profiling tests check that executed repository files are
covered, including indirect BM25 and aggregation helpers. Current source bytes
are rechecked after analysis and before completion publication. Historical dirty-flag causes
remain unverified; structural evidence replay does not reconstruct native model
serialization or independently authenticate historical authorship.

Limits fail closed: 1 GiB per input/output file, 200,000 inventory entries,
4,096 alias/numeric-fragment characters, and 2,000,000 witnesses. The inherited
bounded archive reader separately permits 64 MiB compressed/128 MiB expanded,
16 MiB per archive member and 256 archive entries; it is used only for the small
object archive, not corpus/passages. No occurrences are silently truncated.

Native validators materialize large JSON structures and may repeat upstream
validation. Normalized units are reused by stable ID; query/group matching
results and offsets are cached. Full-run CPU/RAM/runtime are unmeasured. The
100.8 MB corpus, 160.1 MB passages and 176.0 MB diagnostics are not subject to the
old diagnostic's 64 MiB file limit. Do not equate on-disk size with peak RAM.
The publication checkpoint adds one full hashing pass over the 13,827-entry real
inventory and the other bound inputs. It does not repeat native ranking or AST
reconstruction. Source-block origin proofs reuse reconstructed sections/events;
normalization and word windows for marker-bearing sections are cached per
document. Actual Aristotle runtime and RSS remain unmeasured.

## Proposed Aristotle execution after independent audit

The following operational paths were supplied by manual inventory, not accessed
by this implementation task. They are CLI configuration, not hardcoded defaults.
Use a checkout containing this module and the pinned historical Git objects.
Keep outputs/archive destinations on writable storage outside frozen artifacts.

```bash
ROOT=/scratch/m/mbatsir/llm-kbc
RECOVERY="$ROOT/corpus-validation-availability-v2-tDb7IN"
DISCOVERY="$ROOT/discovery-validation-v2-Ik0TAx"
CONTEXT="$ROOT/context-packing-validation-sx5OaD"
# Set these explicitly to transferred, independently verified archive locations.
OBJECT_ARCHIVE=/path/to/rag_object_diagnostics_v1_verified_archive.tar.gz
OBJECT_CHECKSUM="$OBJECT_ARCHIVE.sha256"

ARGS=(
  --gold data/lm_kbc_2026/val.jsonl
  --validation-identities "$ROOT/validation-identities-v1-pmc6k5/validation_identities.jsonl"
  --identity-manifest /path/to/verified/validation_identity_manifest.json
  --discovery "$DISCOVERY/discovery.jsonl"
  --discovery-cache-dir "$DISCOVERY/cache"
  --assembly-dir "$RECOVERY/cold"
  --store-dir "$RECOVERY/articles"
  --revision-cache-dir "$RECOVERY/revision_cache"
  --frozen-checksums "$RECOVERY/frozen_corpus_SHA256SUMS"
  --checksum-root "$RECOVERY"
  --retrieval "$ROOT/rag-bm25-validation-gHzp5n/retrieval.jsonl"
  --contexts "$CONTEXT/contexts.jsonl"
  --context-config "$CONTEXT/config.json"
  --object-archive "$OBJECT_ARCHIVE"
  --object-checksum "$OBJECT_CHECKSUM"
)

# Pilot: existing explicit subject/relation-only identity list, new destination.
python -B -m llm_kbc.rag_validation_coverage "${ARGS[@]}" \
  --pilot-identities /path/to/approved_pilot_identities.jsonl \
  --output-dir "$ROOT/diagnostics/rag_validation_coverage_pilot_v1"

# Full run: omit pilot selection; still verifies all frozen inventory entries.
python -B -m llm_kbc.rag_validation_coverage "${ARGS[@]}" \
  --output-dir "$ROOT/diagnostics/rag_validation_coverage_v1"

# Strict semantic verification: same inputs/scope, existing completed destination.
python -B -m llm_kbc.rag_validation_coverage "${ARGS[@]}" --verify \
  --output-dir "$ROOT/diagnostics/rag_validation_coverage_v1"
```

The exact identity-manifest filename and transferred archive/checksum locations
still need to be supplied; the CLI independently checks their pinned bytes.
Create only the output parent beforehand. For pilot verification, retain the
same `--pilot-identities` argument. A pilot validates the entire frozen chain,
then matches only selected queries, retaining original input indices.

After audited execution, replay into another fresh destination and byte-compare
all five files. Archive the original outputs, exact source/test/docs snapshots,
Git identity and code fingerprints with internal SHA256SUMS and an external
archive hash. Independently extract and verify the bundle. This module does not
automatically archive, transfer, retrieve, or repair anything.
