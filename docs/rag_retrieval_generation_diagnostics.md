# Retrospective retrieval–generation diagnostics (RAG-06.5)

This independent CPU-only consumer joins the pinned RAG-06.2 prediction,
RAG-06.3 object attribution and RAG-06.4 five-stage lexical coverage archives.
It performs no acquisition, retrieval, generation, new evidence-wide mention
search or scoring. Recorded observation contracts are checked with the existing
coverage helpers; no alternative coverage population is generated.
Previous modules, artifacts and official evaluation semantics remain unchanged.
The implementation has synthetic tests; real execution requires independent
audit and controlled preparation. No validation diagnostic results are claimed
here.

## Interface and trust boundary

```bash
python -m llm_kbc.rag_retrieval_generation_diagnostics \
  --prediction-archive /archive/rag_error_analysis_v1_verified_archive.tar.gz \
  --object-archive /archive/rag_object_diagnostics_v1_verified_archive.tar.gz \
  --coverage-archive /archive/rag_validation_coverage_v1_verified_archive.tar.gz \
  --output /analysis/retrieval_generation_v1
```

The destination must be fresh and its parent must exist. Repeat the command with
`--verify` and the same output path for analytical-join semantic verification.
Do not execute the real command before independent audit.

The CLI defaults are independently supplied SHA256 pins, not hashes copied from
untrusted manifests:

| Archive | SHA256 |
| --- | --- |
| Prediction | `2724f21cea2b3694a96aa0a1cbd74ce723e7e26e871d61df4119305c1d52c1aa` |
| Object | `cbaa280c12769b63a36637737e8b982d1a82266c45c340309f45b6a212ce09fc` |
| Coverage | `665f508c114b9b3ffe298eaf2968832958906c7fbf1baea49e5036b456e35c3f` |

`--prediction-sha256`, `--objects-sha256`, and `--coverage-sha256` permit explicit
alternative externally trusted archives. Library callers use immutable
`Inputs`, `Pins` and `Limits`. Cohort sizes are reconstructed, never fixed at
475/1,971. Synthetic tests supply their own hashes. Changing trust pins changes
the trusted input cohort; calculating a new hash is not independent validation.

Every regular payload is streamed and hashed. The internal `SHA256SUMS` must
cover all regular members except itself. Required completion manifests and all
analytical output fingerprints are verified. No archive member paths are
extracted to disk: selected analytical files are spooled to anonymous numeric
names in an automatically cleaned temporary directory.

Supported archive features are regular files, directories and bounded local PAX
headers (`path`, `mtime`, `atime`, `ctime`). One leading `./` is accepted, with
canonical path collision detection. Traversal, case aliases, duplicate paths,
links, sparse files, devices, global/chained PAX and GNU extension records fail
closed. Local PAX is parsed iteratively, without recursive extension handling.

Default limits: 1 GiB compressed, 2 GiB expanded, 1 GiB per member/output,
16 MiB per JSONL line, 32 MiB per manifest/checksum inventory, 64 KiB local PAX,
10,000 tar headers and 2,000,000 records per JSONL file. Limits are explicit in
the completion manifest; violations fail rather than truncate. These support
the observed approximately 572 MB expanded archive and 4.65 MB query lines.
Unsupported transfer formats require a separately reviewed change.

## Identity and provenance validation

RAG-06.3 objects are nested within model-query records; RAG-06.4 objects are
model-independent flat gold-group records. Joins use `(model_id, query_id)` and
`(model_id, query_id, gold_id)`, with `(query_id, gold_id)` for coverage. They do
not use row position as the join key. Output order is the verified model roster,
then the complete one-based input-index order, then original gold-group index.

The consumer checks exact identities, original aliases/order and alias hashes,
zero-based group and one-based evidence indices, query cardinalities, complete
model/query/group populations, parent-record hashes, official score agreement,
parsing/raw-response bindings, numerical attribution headers, evaluator
provenance and tolerance, model profiles and experiment bindings, validation
fingerprints, shared packing identity, historical source reference and dirty
flags. Archived diagnostic source snapshots must match their recorded hashes.
Historical stage-specific source compatibility records remain embedded unchanged
in upstream manifest provenance; this consumer does not rerun their native
verification.

Model-profile identities must equal their model roster keys. Base-model
revisions and the shared historical source reference must be immutable
40-character lowercase hexadecimal commits. Repeated provenance must agree;
the three analytical execution commits may legitimately differ. An optional
`tokenizer_revision`, when present, must also be an immutable 40-character
lowercase hexadecimal commit. Older profiles may omit it, and it need not
equal the base-model revision. Repeated profiles must still agree exactly.

Coverage witness IDs and provenance are checked against query unit inventories.
Policy witness references must resolve to the correct group, alias, stage and
matching policy. Status, coverage and exclusion decisions must agree with the
referenced upstream observations. The query-wide upstream alias-inventory
helper reconstructs eligibility and ambiguity, including shared and
normalization-equivalent aliases. Primary observations must occur in their
corresponding any-alias policy. This requirement applies within string,
numeric-exact and numeric-tolerance pairs; it does not equate exact and
tolerance witness IDs. Bounded excerpts, numerical context exclusions and
recorded placeholder-origin intervals/proofs are checked without inventing
unseen source spans. Proven generated-origin exclusions remain exclusions;
unresolved origin alone remains eligible. Orphan witnesses are rejected.
No original evidence is searched again. Eligible/retrieved/packed memberships and
policy-specific witness occurrences must obey subset relationships. Early raw
and cleaned stages may have gains or losses.

Channels are explicit: `raw_body`, `cleaned_body`, and `passage_body` belong to
their respective body stages; `raw_heading` and `title_metadata` belong only to
heading/title observations. Heading-like text already inside `passage_body`
remains body evidence. An absent inventory or an inventory of empty-byte
contents cannot be declared nonempty. Constructed passages are nonblank, so
their nonempty inventories cannot be declared empty. A `passage_body` with the
known empty-byte SHA256 is rejected in all three passage stages, even if its
availability is declared empty. Truly empty passage inventories remain valid.
Raw/cleaned inventories
can include blank or whitespace-only sections: a nonempty inventory alone does
not establish nonempty text. Without original text, hashes cannot distinguish
arbitrary whitespace from nonblank content. These declarations remain bound to
the pinned native-verified coverage archive; a recorded body witness requires
nonempty availability. This consumer does not claim independent native replay.

## Diagnostic axes and flags

Official string attribution is `definitely_matched`, `definitely_unmatched` or
`ambiguous` across maximum-cardinality matchings. Numerical attribution retains
`official_greedy_matched` and `official_greedy_unmatched`. Numerical credit does
not assert matchability across alternative orderings. Attribution must reconcile
with official TP counts and its recorded supporting structure. For strings, the
existing maximum-matching helper operates only on recorded compatibility edges.
A vertex is definitely matched iff removing it lowers maximum cardinality,
definitely unmatched iff isolated, and otherwise ambiguous. Both partitions
and the separate non-authoritative witness are checked. Both witness indices
must be exact integers (excluding booleans), within graph bounds, unique within
each partition and on recorded edges. Any valid maximum witness is accepted;
its arbitrary selection does not determine invariant attribution. No lexical
prediction matching is rerun.

Numerical statuses must agree with unique ordered credits, scan indices, skip
reasons and comparison outcomes in the recorded official trace. Archived
operand classifications, numeric values and canonical binary64 `float_hex`
representations must agree, including signed zeros. Comparison values,
nonfinite tags and strict Boolean outcomes must agree with the recorded
operands under the original `abs(prediction - gold) / gold <= 0.05` operation.
This checks the archived intermediate using recorded operands: it does not
parse prediction strings, regenerate official scores or repair attribution.
The signed denominator, skipped zero gold, NaN and signed infinity behavior
are preserved. This trace check is separate from the absolute-denominator
Decimal tolerance used for evidence mentions.

Lexical states remain `covered`, `ambiguous_only`, `absent`, `unsupported` and
`not_applicable`, independently of parsing and evidence availability. The six
policies remain separate. Primary presentation is `string_aliases` for strings
and `numeric_exact_primary` for numbers. String primary, numerical exact-alias
and both tolerance policies are sensitivity analyses. Decimal mention decisions
are consumed unchanged; official numerical scoring quirks are not substituted
for them.

For eligible groups with definite outcomes, eight Boolean flags are recorded:

1. Unmatched without unambiguous raw coverage.
2. Unmatched with raw-to-cleaned coverage loss.
3. Unmatched with cleaned-to-eligible coverage loss.
4. Unmatched with eligible-to-retrieved coverage loss.
5. Unmatched with retrieved-to-packed coverage loss.
6. Unmatched with packed coverage.
7. Matched with packed coverage.
8. Matched without unambiguous packed coverage.

Ineligible or attribution-ambiguous flags are `null`, not false. Flags overlap;
they do not partition errors or identify root causes. Five-stage patterns and
statuses, including heading observations and excluded-observation indicators,
remain available. “Without unambiguous coverage” combines absent and
ambiguous-only states; separate strata prevent that combination being mistaken
for no observation. Generated-origin and unresolved-origin decisions remain in
the upstream coverage record and witnesses, referenced by fingerprints.

## Metrics and denominators

Every ratio has `numerator`, `denominator`, `micro`, `query_macro`, and
`contributing_queries`. Query macro averages within-query fractions only across
queries with positive relevant denominators. Fractions are accumulated exactly
before conversion to JSON floats. Zero denominators produce null metrics.

For each model and policy:

- `matching_given_covered/absent/ambiguous_only/without_unambiguous` measures
  definite matched groups over definite matched plus definite unmatched groups
  in that packed-coverage stratum. Total eligible and attribution-ambiguous
  counts are also reported.
- `packed_given_matched/unmatched` measures covered groups over eligible groups
  with that definite outcome. Complementary `without_packed_given_*` rates are
  reported separately.
- For each adjacent transition, `incidence` is unmatched groups covered before
  and uncovered after, divided by all eligible unmatched groups.
  `conditional_start` uses eligible unmatched groups covered before as its
  denominator. `all_eligible` provides the fixed gold-cohort denominator.
- Each flag has a fixed all-eligible denominator and an `outcome_conditioned`
  ratio using its matched/unmatched outcome denominator.

`cohort` retains verified-empty evidence. `evidence_available` restricts packed
metrics to nonempty packed evidence, raw flags to nonempty raw evidence, and
transition metrics/flags to nonempty evidence at both endpoints. Thus
conditional denominators differ by metric. Accounting preserves overall policy
eligibility and separately records `packed_eligible`; query-level availability
counts include empty-gold queries. Unsupported and not-applicable populations
are explicit. Patterns are cohort-wide inventories, including in the
conditional view, rather than silently redefined populations.

Results are stratified by model, relation, cardinality, joint
relation/cardinality and parsing status. Parsing failures remain separate from
successfully parsed empty responses. Empty-gold queries remain in accounting
and official FP counts but receive no artificial object-level coverage score.
There is no pooled four-model coverage estimate or significance testing.

Official FP counts and prediction attribution IDs/statuses are retained at the
query level. No gold coverage is assigned to unmatched prediction candidates.
Candidate-level evidence analysis requires a separate methodology.

## Output and verification contract

Canonical UTF-8 JSON uses sorted keys, compact separators, LF record endings,
Unicode preservation and no non-finite numbers.

- `queries.jsonl`: model/query identity, ordered gold IDs, source availability,
  stage availability, official score and FP/FN, parsing/error/raw hash,
  attribution and flag counts, prediction attribution references and upstream
  query/object record fingerprints.
- `objects.jsonl`: one model/gold-group instance; identity, exact aliases,
  official attribution, parsing, availability, six policy status/pattern/flag
  records, and original coverage/object record fingerprints.
- `summary.json`: independently reconstructible counts and ratios, explicit
  denominators, cohort/conditional views and descriptive strata.
- `manifest.json`: completion, policy/resource configuration, trusted archive
  pins, full archived payload fingerprints and upstream completion manifests,
  current package/helper and vendor-file fingerprints, Python version,
  verification scope and output fingerprints.

No full evidence inventories or witness payloads are duplicated across models.
Qualitative analysis resolves the recorded group/policy/stage against the
original pinned coverage archive. Volatile timestamps, output paths and runtime
measurements are excluded from deterministic payloads. Upstream historical
metadata is retained as recorded.

Inputs and executed source are fingerprinted across processing and publication
checkpoints. Validation precedes exclusive output-directory reservation.
Individual files use the existing fsynced, hard-link, no-clobber publisher;
the completion manifest is last. Interrupted outputs have no accepted
completion. A concurrent publisher cannot reuse the reserved directory. Failed
partial directories are retained; use a fresh destination for a retry.
After published payload fingerprints are verified, the final code/input
checkpoints run immediately before manifest publication. A persistent input
change in the former output-verification window now prevents completion.
These ordinary filesystem checks do not establish an atomic snapshot: a race
after the last check or a change-and-restore attack remains possible. Inputs
must be immutable throughout execution and subsequent strict verification.

`--verify` reconstructs the complete join, flags, summaries and manifest from
the trusted archives and compares every output. Rehashing an edited output does
not establish semantic validity. Verification requires unchanged diagnostic
code, configuration and recorded Python environment. It is analytical-join
semantic reconstruction, not original native evidence/tokenizer replay.

## Resources, testing and limitations

The large coverage JSONL is streamed one record at a time; unit provenance is
deduplicated and query-local memberships retained. Witness indexes retain the
fields necessary for reference validation, not full excerpts. Joined objects
and output bytes remain in memory. Summary construction repeatedly traverses
these small analytical populations. Full-cohort peak RAM, runtime and output
sizes have not been measured; temporary spool space must accommodate the
selected upstream payloads (approximately 572 MB for the observed coverage
archive, plus the smaller analytical archives). This is not a constant-memory
pipeline.

Recorded-graph validation reuses the maximum-matching helper for vertex-removal
checks on incident vertices. Its cost grows with graph size; actual full-cohort
resource use remains unmeasured. This does not change attribution semantics.

```bash
python -B -m pytest tests/test_rag_retrieval_generation_diagnostics.py -q
```

Tests use synthetic archives only, including independent hand-counted metrics,
identity/provenance contradictions after resealing, ambiguous attribution,
lexical ambiguity, numerical policies, nonmonotone coverage, missing evidence,
subset invariants, safe archive handling, a 65 MiB member, publication failures,
rehashed output tampering, hash-seed replay and executed-helper profiling.

Mentions do not prove relational evidence, correctness, inferability or causal
failure. Numerical proximity does not prove unit correctness. Matched answers
without mentions do not prove parametric knowledge use. Validation diagnostics
must not become runtime gold features or held-out test tuning. The validated
cohort concentrates 1,458 of 1,971 gold groups in ten `awardWonBy` queries;
relation and high cardinality are confounded. Historical dirty-flag causes,
native tokenizer verification and exact raw-to-cleaned alignment limitations
remain upstream limitations. Files must remain immutable: hash checkpoints
cannot eliminate residual filesystem races or deliberate change-and-restore
attacks. This module does not reconstruct original evidence or rerun prior
analyses, and proposes no RAVEC changes.

RAG-06.2 did not individually fingerprint its `candidate_audit.py` aggregation
helper. Later object/coverage provenance includes it, and this consumer
fingerprints the whole package. Those later bindings do not retroactively
remove the earlier provenance omission.
