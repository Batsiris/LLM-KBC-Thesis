# Retrospective cross-model failure diagnostics (RAG-06.6)

This standalone CPU consumer asks which **recorded gold groups** models jointly
miss or credit, how complementary their credited groups are, and how these
patterns associate with frozen mention coverage. It does not rematch answers,
rescore predictions, inspect evidence text, perform retrieval, or run models.
It is a retrospective validation diagnostic, not a model-selection experiment
or causal explanation.

## Input and validation

The only runtime data input is the independently verified RAG-06.5 archive:

`rag_retrieval_generation_diagnostics_v1_verified_archive.tar.gz`

SHA256: `3d7c2ace88c36bd44f5d43da08a56d91cc5584b63ca7a1ebb3e97e5503cbb537`.

The consumer uses the actual `diagnostics/{queries.jsonl,objects.jsonl,summary.json,manifest.json}`
prefix, the archived RAG-06.5 source snapshot, and internal `SHA256SUMS`.
Other safe inventoried files may be present. The three older analytical archives
are **not required on disk**. Their recorded inventories, completion manifests,
pins, model profiles, dataset binding, evaluator provenance and historical
packing/source bindings are checked through the embedded RAG-06.5 provenance.
The independently trusted outer fingerprint is essential: this does not
independently reconstruct absent parent payloads from their recorded hashes.
Each of the three embedded completion manifests is independently serialized
using the upstream canonical UTF-8/LF writer, and both its byte count and SHA256
must match its recorded manifest inventory entry. Parent output and cross-source
bindings are additionally preserved. The supported RAG-06.5 v1 root has exactly
15 required fields and no optional fields; unknown/missing fields, malformed
fingerprints, replay booleans, limitations or environment fields are rejected.
The recorded environment contains only the nonempty Python-version string.

The bounded upstream streaming archive reader rejects traversal, path aliases,
links/devices, duplicates, unsupported/chained PAX headers, incomplete termination
and checksum inconsistencies. Default limits are 1 GiB compressed/member,
2 GiB expanded, 16 MiB per JSONL line, 32 MiB metadata, 10,000 archive entries
and 2,000,000 records. Limits fail closed, never truncate. The Python API accepts
an explicit `Limits` instance for synthetic/resource tests.

A dedicated validator checks the RAG-06.5 manifest schema, rather than passing it
through the older incompatible manifest reader. There must be exactly four
unique models in the recorded upstream order, with complete model-major query
and gold populations. Query indices are contiguous and one-based; gold-group
indices are original zero-based indices and evidence indices are one-based.
Gold IDs reuse `gold_identity()` with the exact validation SHA256, subject,
relation and group index. Aliases preserve their exact order and bytes.

All model rows are individually validated and shared query/group fields compared.
Only outcome-dependent flags are removed from shared policy projections; those
flags are still independently checked against the recorded outcomes. Official
counts, attribution bounds, FP/FN, parsing, alias hashes, policy eligibility,
stage statuses and patterns are reconciled. The upstream summary is reconstructed
with the existing pure aggregation helper and must agree exactly. No official
matching or F1 implementation is introduced here. Recorded p/r/F1 are retained,
not recomputed. Required unverifiable evidence blocks publication, consistent
with the frozen RAG-06.5 input contract; verified-empty evidence is accepted and
distinct from unsupported/not-applicable matching and ambiguous mentions.

The reference cohort has 475 queries, 1,971 unique groups, 1,900 model-query
records and 7,884 model-gold records. These are external sanity checks, not
constants used to manufacture results. Synthetic cohorts may have other sizes.

## Correctness, pairs and query diagnostics

Outcomes in upstream model order are `M` (definitely credited), `U` (definitely
uncredited), or `A` (ambiguous gold attribution). Every unique group retains its
ternary vector, definite matched count, possible interval `[M, M+A]`, shared
coverage and source references. Fully resolved groups have shared success
(`MMMM`), shared failure (`UUUU`), exclusive success (one M) or exclusive failure
(one U). Unresolved groups have null shared flags; A is never coerced to U/M.

All 16 binary patterns, including zeros, and matched-model counts 0–4 use the
same fully resolved four-model cohort. Unresolved ternary patterns are separate.
Each of the six unordered pairs reports MM/MU/UM/UU on both its pair-resolved
cohort and the common four-model resolved cohort. Directional complementary
successes are MU and UM. Failure intersection is UU; union is UU+MU+UM;
Jaccard is UU/(UU+MU+UM), null when the denominator is zero. These concern
missed gold groups, **not false-positive candidate overlap**.
`excluded_groups` is relative to each cohort view; `excluded_ambiguous` counts
ambiguity in the pair's two positions in both views. The common view can also
exclude groups ambiguous only in another model, captured by `excluded_groups`.

Each unique query retains four official count/metric records, original parsing
statuses/errors, attribution references and the existing six count-based primary
categories. Complete nonempty success requires TP=gold=predicted>0. Incorrect
abstention requires nonempty gold and zero scoring predictions. Parsed-empty
and parse-failure abstention remain orthogonal to the scoring category, including
on empty gold. Category, parsing and gold-outcome agreement are separate.
A known M/U difference establishes gold-outcome disagreement; otherwise A leaves
agreement unknown. Empty-gold queries have no artificial gold outcome. Equal
counts or categories do not establish equal prediction strings or credited sets.

## Observed-coverage oracle

All 15 nonempty subsets use the identical fully resolved common cohort.
A group is covered if any selected model is M. Each subset reports covered count,
denominator, micro and query-macro coverage, gains over each individual on that
cohort, and marginal additions of remaining models. Subset masks use model-order
bit positions 0–3. Subset monotonicity is checked. The best individual within a
subset is chosen by covered count, with upstream order breaking ties; gain in
query-macro over the independently best query-macro score is also reported.
Exclusive contribution is all-model coverage minus coverage without that model.
Marginal contributions from the empty subset equal individual coverage.

Separate full-cohort ambiguity bounds use any definite M (lower) and any M/A
(upper). They need not be jointly attainable. The oracle is a gold-aware
**observed-coverage envelope**, not executable ensemble performance, official
merged-prediction recall, precision/F1, guaranteed routing gains or an upper
bound on every possible future method.

## Evidence and denominators

All six existing policies and five existing stages are consumed unchanged:
string primary/any-alias, numeric exact primary/any-alias, numeric 5%-tolerance
primary/any-alias; raw, cleaned, eligible, retrieved and shared-packed stages.
No numerical or lexical matching occurs here. Official numerical-credit quirks
and the distinction between credit and evidence mention remain upstream facts.

Shared coverage is counted **once per unique gold group**. For every policy and
stage the summary includes coverage given correctness pattern, pattern given
observation status, coverage given resolved matched-model count, and shared
failure/success and exclusive success conditioned on covered, absent,
ambiguous-only, or no-unambiguous-coverage (absent + ambiguous-only). Unsupported
and not-applicable observations have separate accounting. Unresolved attribution
is retained in pattern/coverage summaries and explicitly excluded from definite
outcome conditionals. Five-stage patterns among shared failures are also reported.

Each stage has a cohort view and a relevant-stage verified-nonempty conditional
view. Verified-empty evidence remains in cohort eligible denominators.
Ambiguous-only observations are eligible but not covered. Applicable unsupported
policies are accounted for separately, not counted as eligible absent mentions.
Applicability and primary/any-alias eligibility are independently derived from
the original ordered aliases using the frozen coverage helper, including its
Unicode normalization and conservative numerical grammar. This performs no
mention matching. Covered-bit and observation-presence implications are checked
for eligible → retrieved → packed subsets. A covered observation may become
ambiguous-only; an absent observation cannot appear in a later subset. Raw,
cleaned and eligible stages have no imposed monotonicity.

Coverage-given-pattern tables include patterns present in their eligible cohort.
Each pattern-given-status table instead uses exactly the patterns in that status
population, including unsupported and not-applicable groups and ternary patterns.
Counts conserve its denominator; nonempty micro and query-macro probabilities
each sum to one (floating-point comparisons use absolute tolerance 1e-12).
An empty population has an empty distribution, rather than fabricated patterns;
individual zero-denominator rates elsewhere remain null. No ambiguous outcome
is coerced to credited or uncredited.
The cohort-level correctness table always contains all 16 resolved patterns.

### Cross-policy invariant matrix

These are validation implications of the frozen upstream matcher, not new
matching rules. They apply independently to all five stages and to the separate
heading/title observations. `C`, `A` and `N` mean covered, ambiguous-only and
absent; `X` is the independent excluded-observation flag. Covered and excluded
observations may coexist. No witness identifiers are reconstructed or compared.

| Policy pair or scope | Preconditions | Required analytical semantics | Permitted differences | Frozen source |
| --- | --- | --- | --- | --- |
| Primary → any-alias, for string, numeric exact and numeric tolerance | Corresponding policy family | `C→C`, `A→C/A`, `X→X`; primary eligibility implies any-alias eligibility | An absent/unsupported primary may gain observations through additional eligible aliases; no unconditional equality | `rag_retrieval_generation_diagnostics.py:722–728`; `rag_validation_coverage.py:619–622` |
| Primary = any-alias | Exactly one original alias | Equal applicability, eligibility, patterns and all compact stage observations, including `X` | Policy names/identifiers and provenance need not be equal; outcome flags remain independently validated | `rag_validation_coverage.py:621–622,674–679` |
| Primary = any-alias, effective-selection closure | Eligible matching-key sets are identical | Same semantic equivalence, including invalid trailing aliases or normalization-equivalent repetitions | Distinct eligible keys may add observations | `rag_validation_coverage.py:567–577,587–603,621–622`; `rag_evidence_coverage.py:190–203` |
| Numeric exact → numeric tolerance, separately for primary and any-alias | Same applicability and eligibility | `C→C`, `A→C/A`, `X→X` | Tolerance-only observations remain valid for nonzero targets | `rag_validation_coverage.py:561–564,587–603,630–678` |
| Numeric exact = numeric tolerance | Eligible target selection is empty or contains only zero | Equal compact semantics; tolerance cannot add a nonzero mention at zero gold | Multi-target selections containing nonzero values retain containment only | `rag_validation_coverage.py:561–564` |
| Unsupported or not applicable | No eligible selected alias | No covered, ambiguous or excluded observation | Kept in their existing separate denominator/status accounting | `rag_retrieval_generation_diagnostics.py:704–712` |
| Verified-empty body evidence | Stage has no body evidence units | No covered, ambiguous or excluded body observation | Separate heading/title observations are not body evidence | `rag_validation_coverage.py:624–625,630–678`; `rag_retrieval_generation_diagnostics.py:514–565` |
| Eligible ← retrieved ← packed | Subsets of unchanged passage occurrences | Later `C`, `A` or `X` requires its corresponding earlier presence; `A` may follow `C` | Valid losses allowed; raw/cleaned transitions are not constrained | `rag_retrieval_generation_diagnostics.py:714–721` |

Effective keys use the existing alias inventory's normalized strings or the
upstream helper's exact Decimal keys, without an integer-string conversion
limit after Unicode expansion. This only
identifies equivalent selections; it neither changes aliases nor matches new
evidence. Upstream unions ambiguity reasons for equal keys, so case/representation
changes cannot make these equivalent selections analytically different. Numerical
containment inherits the absolute denominator and exact-zero rule. No unit
conversion, numeric repair, official scoring change or new factual inference is
performed. Transitive implications follow from the listed edges; numerical
witness IDs themselves can legitimately differ between exact and tolerance.

Applicable rates store numerator, denominator, micro, query_macro and
contributing_queries. Object query-macro is the mean within-query eligible
fraction over queries with positive applicable denominators; it is **not the
official evaluator's macro recall**. Query-level rates count queries, not groups.
Empty-gold queries remain in query accounting but receive no object coverage
score. Parse-failure queries are never silently removed.

The same diagnostics are stratified by relation, existing cardinality bin, joint
relation/cardinality, source availability, ordered five-stage availability profile
and ordered four-model parsing profile. Policy/stage conditioning is nested in
each cohort. A separately labeled supplement excludes numeric relations and
`awardWonBy`; it is not a replacement official benchmark score. High cardinality
and relation type remain confounded. Shared evidence is not independent across
models; no significance testing or causal attribution is supplied.

## Outputs, provenance and execution

Exactly four artifacts are published:

| File | Contents |
| --- | --- |
| `groups.jsonl` | One unique gold group, aliases/identities, ordered model outcomes, shared policies, correctness and exclusive-success flags |
| `queries.jsonl` | One ordered query, all four model records and orthogonal agreements/parsing/scoring diagnostics |
| `summary.json` | Reconstructible correctness, pairwise, oracle, query and evidence-conditioned aggregates/strata |
| `manifest.json` | Completion, schema/policy, trusted input, embedded upstream provenance, environment, code and output fingerprints, limitations |

Serialization is sorted-key compact Unicode UTF-8, LF terminated, without NaN
or Infinity. Model, query and group ordering follows the frozen input. There are
no wall-clock times, temporary paths or runtime measurements in analytical
payloads. Package source files (including indirect executed helpers), vendor
license and provenance receive actual raw file-byte hashes. These are **not Git
blob hashes**: CRLF/LF differences are neither normalized nor treated as
byte-identical upstream execution. Recorded upstream code hashes remain distinct
from current diagnostic hashes. The local Python version is recorded separately
from the upstream execution environment.

Example PowerShell commands (proposed for after independent audit; no production
analysis is performed by implementation tests):

```powershell
$archive = 'C:\Users\user\Downloads\rag_retrieval_generation_diagnostics_v1_verified_archive.tar.gz'
$pin = '3d7c2ace88c36bd44f5d43da08a56d91cc5584b63ca7a1ebb3e97e5503cbb537'
$output = 'C:\Users\user\Downloads\rag_cross_model_diagnostics_v1'
.\.venv\Scripts\python.exe -B -m llm_kbc.rag_cross_model_diagnostics --archive $archive --expected-sha256 $pin --output $output
.\.venv\Scripts\python.exe -B -m llm_kbc.rag_cross_model_diagnostics --archive $archive --expected-sha256 $pin --output $output --verify
# A third fresh process, with identical immutable source/input bytes, for replay:
$env:PYTHONHASHSEED = '451'
.\.venv\Scripts\python.exe -B -m llm_kbc.rag_cross_model_diagnostics --archive $archive --expected-sha256 $pin --output ($output + '_replay')
```

The output parent must exist and the destination must be fresh. Inputs are
validated before the destination is exclusively reserved. Each payload uses the
existing no-clobber publisher; the completion manifest is last. Interrupted
directories are not completed analyses and are never reused automatically.
Strict verification rebuilds every analytical payload and the manifest from the
trusted original archive and compares exact bytes/fingerprints, rejecting even
consistently rehashed semantic changes. Checksum-only inspection is not semantic
verification. Inputs and code must remain immutable; checkpoints cannot eliminate
filesystem races, malicious change-and-restore or provide a transactional
filesystem snapshot.
Disk-byte fingerprints do **not** attest the identity of already-loaded Python
code. Use independently pinned immutable execution-source copies throughout
each invocation. Controlled generation, strict verification and deterministic
replay must each use a **separate fresh Python process** as above. Same-process
verification cannot resolve a loaded-code/disk-byte discrepancy. Source
checkpoints and executed-helper fingerprints remain useful under this immutable
source assumption, but are neither atomic immutability nor loaded-bytecode
attestation. Keep the source copy unchanged until all processes have exited.

## Resources and remaining limitations

CPU and installed project dependencies suffice; no model/GPU/network assets are
needed. Archive members are streamed and only required analytical members are
spooled to temporary storage outside the repository. Parsed compact records,
shared projections, stratified summaries and serialized outputs are held in RAM.
The summary repeats conditional metrics across strata; numerous parsing/availability
profiles increase size and work. No full-reference runtime or peak-RAM claim is
made before controlled execution. `--verify` performs another complete rebuild.
Synthetic timings from implementation tests are reported separately and do not
predict real-cohort performance. There is no subset/pilot resealing or silent
truncation mode.

A local synthetic measurement (17 queries including empty gold, 16 groups
covering all binary patterns, four models) took 7.406 seconds for alignment,
aggregation and serialization under `tracemalloc`. Peak traced Python allocation
was 34,607,365 bytes and summary size was 7,710,960 bytes. This excludes imports
and archive I/O, is not process peak RSS, and is not a full-cohort estimate.

Limitations include retrospective observational analysis, validation-selection
bias, relation/cardinality confounding, dependent shared evidence, inherited
official numeric-credit quirks, no independent factual correctness assessment,
no false-positive overlap analysis, unresolved historical dirty flags, and no
native evidence/tokenizer/inference replay. Mention presence does not establish
relational support or causality. No real-cohort run is authorized until the
independent implementation audit.
