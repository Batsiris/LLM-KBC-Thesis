# RAG-04.5.3: offline evidence mention diagnostics

`llm_kbc.rag_evidence_coverage` is a **post-hoc, training-gold-aware diagnostic**,
separate from retrieval and inference. It measures lexical/numeric mentions, not
semantic support, official LM-KBC precision/recall/F1, or verified answer coverage.
No network, parser execution, model, GPU, or additional dependency is needed.
It does not modify evidence, rankings, predictions or the official evaluator.

## Validated inputs and scope

Supply a labeled `train.jsonl`, completed query-specific retrieval JSONL and its
manifest, assembly, discovery JSONL/cache, article store and revision cache.
The existing `load_retrieval()` and `load_evidence_pools()` readers independently
verify assembly/store/cache links, query provenance, exact scores/rankings,
eligibility and fingerprints. The diagnostic rechecks inputs before publication.
Missing/corrupt archives fail; an orphan retrieval is never accepted.

Training bytes must match `--expected-train-sha256`, default
`ad37cd30d1ff4b9f1ef2579b25e64093b202c40da11e8c412e13386f1e5d332e`.
An explicit alternative fingerprint permits synthetic fixtures, not an implicit
fallback to unpinned data. Only a file named `train.jsonl` (also after symlink
resolution) is accepted. Fingerprints, rather than the filename alone, establish
which labels were used. The strict existing gold-record validator checks nested,
nonempty string alias groups; `[]` is valid. Duplicate exact or NFKC/casefold/
whitespace-normalized training identities fail. All records are validated before
query alignment. Each query must align to exactly one **exact**, unchanged
subject/relation identity in the explicit `lm-kbc-2026` namespace. No fuzzy or
normalized identity joins, gold-derived article selection, or answer repair occurs.
Only query-aligned gold objects contribute to metrics; other training records are
not implicitly evaluated. Unknown namespaces are rejected in this LM-KBC-specific
diagnostic, without restricting the generic query/retrieval components.

The three stages are independent:

- **Raw:** original corpus text for query-selected, successfully collected
  historical documents, including selected documents with zero processed passages.
  This deliberately exposes possible complete cleaning losses. Unavailable and
  policy-excluded sources have no corpus text and are not substituted. Raw IDs and
  full availability/outcome records make this distinction from processed-pool
  eligibility explicit. Unrelated global documents are never searched.
- **Processed:** all validated, query-eligible passages, individually searched in
  passage-ID order. Text is never joined across passages or documents.
- **Retrieved:** original validated hits, retaining ranks, text and provenance.
  There is no reranking, filtering or regeneration.

Raw matches need not contain processed matches: cleaning can change entity or
quantity representations. Raw wikitext also contains citations, metadata and
unexpanded templates; raw lexical occurrence is particularly weak evidence of
semantic support. Historical revision time is not fact validity, and a historical
content cutoff does not make live-index article discovery historical.

## Matching policy (`rag-evidence-coverage-v3`)

V3 replaces the provisional, uncommitted diagnostic V1/V2 schemas. Its reader
rejects both older diagnostic versions rather than treating them as equivalent.
V3 adds `normalized_text_length` to each witness, tightens expression atoms to
respect valid numeric grammar and punctuation boundaries, and versions bounded
excerpt validation explicitly. Regenerate diagnostics at fresh paths; do not edit
old bundles. Discovery, assembly and retrieval versions/artifacts are unchanged.

Both views count **gold-object groups**, never aliases or matching passages:

1. `primary` uses the first supplied alias, a reproducible **primary-label proxy**,
   not a claim that the label is canonical.
2. `aliases` considers every distinct supplied alias in original order.

Normalize an entire individual source and each alias using NFKC, casefold, then
Unicode whitespace collapse (`" ".join(text.split())`). Retain accents and
punctuation. There is no transliteration, accent stripping, fuzzy matching or
entity resolution. A textual match requires that the preceding and following
characters are neither Unicode letters/marks/numbers nor underscore. Thus `Paris`
does not match `Parisian`, `ID_Paris`, or `Paris2`. CJK substrings with adjacent
letters are conservatively rejected. Compatibility forms and German sharp-s
casefold expansions can match; punctuation variants require supplied aliases.
Overlapping occurrences are examined independently: an invalid boundary at one
start cannot consume a later valid occurrence (`XBora Bora Bora` matches the
second `Bora Bora`). Identical witness locations for the same alias/source are
not duplicated, and multiple mentions still count as one covered gold object.

Ambiguity is explicit and conservative, not a calibrated disambiguator:

- Normalized aliases shared by multiple gold objects **within the query**.
- Aliases with at most three alphanumeric characters.
- Uppercase aliases with at most five alphanumeric characters.
- Exact normalized entries in the fixed, versioned common-word list in `POLICY`
  (including `may`, `march`, `reading`, `will` and several function words).

Ambiguity reasons are unioned within each object's normalization-equivalent alias
class before either matching view is evaluated. Thus `NYSE`, `nyse`, `Nyse` and
compatibility-equivalent Unicode spellings share the uppercase-code flag if any
supplied variant triggers it. Changing their order cannot bypass that flag.
Original aliases/order and the first-label proxy are preserved; a different
full-name alias such as `New York Stock Exchange` can independently establish
alias-expanded coverage. Shared-alias detection across objects remains separate.
Each object's alias inventory records flags even if no mention is found.
Ambiguous witnesses remain in the output but **do not contribute to covered
counts**. A different unambiguous alias can establish mention coverage for that
object. Shared alias occurrences may appear under several objects as flagged
observations, never as multiple unambiguous covered objects. The finite word/code
heuristics miss some ambiguous names and flag some genuine short names. They
cannot resolve homonyms, entity identity or relation direction. Unflagged does
not mean semantically unambiguous. Repeated aliases/hits cannot inflate the
object numerator; witness counts can exceed object counts.

### Numeric relations

For `hasArea` and `hasCapacity`, use a **separate** exact `decimal.Decimal` policy.
Official evaluation's permissive float parser and 5% tolerance are deliberately
not reused: approximate prediction correctness is different from a textual
numeric mention. No tolerance view is implemented.

After the same Unicode/case/whitespace normalization, accept ASCII signed integer
or decimal tokens, with either no grouping or valid comma groups of three digits:
`5556 == 5,556`, `7500 == 7,500`, `15.4 == 15.40`. No float rounding occurs.
No exponent notation, decimal commas, space-grouped thousands, leading-dot
decimals, fractions, unit conversion, scale correction or tolerance is inferred.
Unsupported numeric gold aliases are explicitly listed in the alias inventory
and never fall back to textual matching. Shared exact numeric values across gold
objects are flagged as ambiguous as well.

Scan maximal numeric-looking fragments; invalid grouping is never repaired or
split into guessed values. A single final comma/period can delimit a valid token
when followed by a nonword boundary or end, so `5,556, 7,500` and `5,556. 7500
spectators` each contain two independently recognized quantities. Punctuation
prevents the whitespace-grouping check from crossing that delimiter. Genuine
space-grouped fragments (`5 556`) remain excluded. Ordinary `15.4 km²`,
`Area:15.4` and `5,556-seat` prose is supported.
Signed list items are independent too: `5,556, -7,500`, `5,556, +7,500` and
`5,556. -7500 was recorded.` retain their signed values. Expression atoms use the
same valid integer/decimal/grouping grammar and cannot consume a trailing list
comma or sentence period. Actual `5,556 - 7,500` and `5,556 + 7,500` remain
excluded arithmetic components.
The separate scientific-like exclusion still recognizes unsupported mantissas
such as `5. e3`; this does not parse, repair or expand them into values.

Valid numeric tokens in unsupported contexts remain **excluded observations**:

- Numeric components of arithmetic, fractions, ranges and scientific-like forms,
  including spaced `15.4 + 5`, `15.4 / 5`, `5 - 10`, `5 e3`, `5 x 10^3` and
  Unicode multiplication/division/dash variants. No expression is evaluated.
- Components of `http://`, `https://`, `ftp://`, protocol-relative `//` and `www.`
  URL spans, including query parameters and fragments. This is an explicit
  lexical URL recognizer, not a complete URI parser for all possible schemes.
- Embedded identifiers, unsupported immediate numeric punctuation, separated
  signs and whitespace-adjacent numeric fragments.

Each retained observation has sorted `exclusion_reasons`: `url_component`,
`numeric_expression_component`, `embedded_numeric_token`,
`unsupported_numeric_boundary`, `ambiguous_space_grouping` or `separated_sign`.
None contributes to unambiguous coverage, even if its exact Decimal value equals
the gold alias. Entirely malformed fragments have no valid numeric candidate and
therefore no fabricated numeric witness. No notation expansion, tolerance,
scaling, unit conversion or semantic interpretation is performed. The grammar is
conservative and finite; unsupported representations can cause false negatives,
and a standalone equal number can still be unrelated to the requested entity,
relation or units. Nearby context is retained for manual inspection.

### Witness locations and preprocessing diagnostics

Witnesses retain document/revision/page IDs, source URL/hash, passage ID where
applicable, retrieved rank, alias/numeric value, evidence stage, ambiguity and
exclusion reasons, normalized match
offsets, normalized-text SHA256, `normalized_text_length`, and up to 80 normalized
characters on each side. The length counts Unicode codepoints in the complete
normalized source, not original characters, bytes or words; normalization can
change length. This one additional scalar distinguishes actual source edges from
excerpt cuts, including an excerpt with exactly 80 characters after the match.
Offsets are half-open **Unicode codepoint indices into normalized text**, not
original wikitext or byte offsets. `excerpt_start` locates the excerpt within that
normalized text. Normalize the referenced original document/passage to reproduce
the witness exactly; normalization can alter both spelling and length.

### Complete-source classification versus bounded validation

The producer classifies every numeric observation against the **complete
normalized source**. An excerpt is never reinterpreted as a separate complete
document. The reader derives lower/upper bounds on exclusion reasons:

- **Required:** visible context proves the exclusion. It must be recorded.
- **Contradicted:** visible context disproves it. It must not be recorded.
- **Unverifiable:** a relevant dependency reaches a clipped edge. The recorded
  classification is retained without claiming reconstruction of unseen content.

Stored reasons must contain every required reason and no reason outside the
possible set. Complete excerpts therefore enforce the numeric policy exactly.
Immediate token boundaries and separated signs are observable within the fixed
context. URL membership is proven by a visible URL prefix; it is disproven by a
complete prefix or a visible URL terminator before the token. A clipped open URL
prefix remains unknown. The same distinction applies to whether a preceding digit
belongs to a URL: `7500` after a long URL ending in `5556` is not rejected just
because the excerpt hides that URL's start.

Expression validation uses fully visible supporting spans and hard lexical
barriers. An unfinished run of supported expression characters reaching a clipped
edge remains conservatively unverifiable; the reader does not attempt a complete
partial-expression parser or infer omitted operands. For example, ordinary words
bounding a quantity disprove a fabricated expression exclusion even when the
excerpt as a whole is clipped. `<ref>7500</ref>` cannot acquire a fabricated
`url_component` or other exclusion merely because the output hashes are recomputed.

Normalization validation rejects casefold, compatibility and whitespace
contradictions. Canonical composition differences are tolerated only in the two
potentially cut edge clusters: clipping a casefold-exposed Greek combining sequence
need not itself yield a fixed point of NFKC+casefold. Complete internal clusters
are checked exactly. When an excerpt contains the entire normalized source, its
hash is recomputed directly.

Excerpts with the same raw-document identity must agree on overlapping normalized
positions. Processed and retrieved excerpts share their passage coordinate system;
raw-document positions are never compared with passage positions. An interval
sweep checks overlaps after sorting distinct excerpts, without an all-pairs scan.
These are internal consistency checks, not authenticity or upstream reconstruction.

Original passage `source_spans`, section metadata and alignment description are
preserved. They are enclosing original syntax-node spans, **not exact cleaned
match spans**. Raw document witnesses refer to the whole original document as an
enclosing span. Each query also exposes the existing complete preprocessing
diagnostics for its raw documents, including retained unsupported structures,
omitted markup and original source blocks. No exact original match alignment is
invented, nor is a match automatically attributed to a particular cleaning event.

## Metrics and candidate explanations

For each view/stage, each gold object has one Boolean `covered` and an independent
`ambiguous_observation` and `excluded_observation`, plus all candidate witnesses.
Coverage requires at least one witness with neither ambiguity nor exclusion.
Per-query, overall and
per-relation summaries report covered/total objects, micro mention coverage
(summed covered objects / summed gold objects), and macro mention coverage (mean
per-query coverage over **nonempty-gold queries only**). Queries with any/complete
coverage, ambiguous-observation/ambiguous-only object counts and ambiguous witness
counts are separate. Excluded-observation, excluded-only object and excluded
witness counts are also reported separately; ambiguous/excluded categories can
overlap. Empty-gold queries remain present with statuses and `null`
positive-coverage rates; they do not contribute invented zeroes/ones or complete
coverage. Empty groups/relations also have `null` rates, including retention.

Both stage transitions report all four independent Boolean states and conditional
retention = matched at both / matched at preceding stage. Patterns may overlap:
retrieved mentions; processed but not retrieved; raw but not processed; absent at
all stages under the unambiguous policy; non-monotonic gains; ambiguous-only;
excluded-only.
These are **candidate explanations**, not proven cleaning, ranking or source
failures. Absence is not a negative fact; no predictions or false positives are
defined here. No inference has occurred. Gold-aware observations must never
become runtime controller features, evidence sources or held-out retrieval rules.

## Output and integrity

A new output directory contains:

- `queries.jsonl`: complete ordered coverage, gold-object states, witnesses,
  query/eligibility provenance and preprocessing diagnostics.
- `summary.json`: full-precision overall/per-relation metrics for both views.
- `report.md`: readable tables, transitions, denominator notes and limitations.
- `manifest.json`: last-published completion marker, policy/configuration,
  Unicode/Python versions, diagnostic implementation hash, training/retrieval/
  upstream fingerprints, counts, optional pilot checks and output byte hashes.

Use a **separate gold-bearing diagnostic archive**, never an evidence/retrieval
directory. Output directories must be new; source/training/cache/store subpaths
are rejected. Files use the existing exclusive hard-link publisher. There is no
multi-file transaction, filesystem lock or crash-durability guarantee: interruption
can leave an incomplete directory, which must be preserved and a new path used.
`load_diagnostics()` requires the marker and validates three distinct levels:

1. **Byte integrity:** strict manifest/policy/schema, SHA256 syntax, nonnegative
   integer byte counts (not Booleans), exact output hashes and sizes. Each output
   is read once and those verified bytes are parsed.
2. **Internal consistency:** complete ordered unique identities, reconstructed
   query provenance, gold-object counts/indices/alias inventories, required views
   and stages, Boolean flags derived from witnesses, deterministic witness order,
   offsets/excerpts, normalized source lengths, overlapping text consistency,
   bounded-context reason checks and internally available document,
   passage, revision, section and rank/score relationships. Retrieved witnesses
   require corresponding processed observations; primary coverage implies
   alias-expanded coverage. Raw-to-processed non-monotonicity remains valid.
   Per-query, overall and per-relation counts, rates and transitions are
   reconstructed exactly; empty-gold rates remain null. Rehashed contradictory
   outputs, including non-finite/out-of-range rates, are rejected.
3. **Full upstream revalidation:** performed by the producer's existing archive
   readers before diagnostics and again before publication, **not** by the
   standalone diagnostic reader. Fingerprint syntax is not proof of external
   file contents. Bounded excerpts cannot establish every long-range exclusion,
   original text hash, absent mention or omitted witness; replay needs sources.

These checks do not establish authenticity against a party able to replace a
whole bundle with internally self-consistent data. No signature, trusted hash
registry or independent semantic-support verification is provided. For full replay,
archive trusted original inputs, stores/caches and the source revision, then rerun
the diagnostic to a fresh path and compare every output byte.

Canonical UTF-8 JSON uses sorted keys, compact separators, literal Unicode and
one LF per record. Original label order, query order, source order and retrieved
ranking are preserved. No runtime wall clock, output paths or random values enter
the artifacts. Repeated runs of the same inputs/code/runtime are byte-identical.
Python/Unicode or source changes may legitimately change manifest fingerprints.

## Proposed Aristotle execution (not executed locally)

These are the supplied archive locations; verify their availability on Aristotle.
The reported pilot numbers/hashes are experiment assertions, not local
observations. The CLI is unchanged. Always use fresh diagnostic output paths.

```sh
cd "$HOME/LLM-KBC-Thesis"
source /scratch/m/mbatsir/llm-kbc/venv-benchmark-modern/bin/activate
export ASSEMBLY_DIR=/scratch/m/mbatsir/llm-kbc/corpus-v2-audit-naA8TP/cold
export ARTICLE_STORE=/scratch/m/mbatsir/llm-kbc/corpus-v2-audit-naA8TP/articles
export REVISION_CACHE=/scratch/m/mbatsir/llm-kbc/corpus-v2-audit-naA8TP/revision_cache
export RETRIEVAL=/scratch/m/mbatsir/llm-kbc/rag-bm25-pilot-GPWYlL/retrieval.jsonl
export DISCOVERY=/scratch/m/mbatsir/llm-kbc/discovery_pilot_v2_5_audit_01/discovery_5.jsonl
export DISCOVERY_CACHE="$HOME/LLM-KBC-Thesis/data/evidence/discovery_pilot_v1/cache"
export RUN_ROOT="$(mktemp -d /scratch/m/mbatsir/llm-kbc/coverage-v3-XXXXXX)"
export DIAGNOSTIC="$RUN_ROOT/first"

python -B -m llm_kbc.rag_evidence_coverage \
  --train data/lm_kbc_2026/train.jsonl \
  --expected-train-sha256 ad37cd30d1ff4b9f1ef2579b25e64093b202c40da11e8c412e13386f1e5d332e \
  --retrieval "$RETRIEVAL" --assembly "$ASSEMBLY_DIR" \
  --discovery "$DISCOVERY" --discovery-cache-dir "$DISCOVERY_CACHE" \
  --store-dir "$ARTICLE_STORE" --revision-cache-dir "$REVISION_CACHE" \
  --output-dir "$DIAGNOSTIC" --verify-pilot
```

`--verify-pilot` additionally checks the reported 477 training records, 18 aligned
queries (three per relation), 297 gold objects, 3,762 aliases, five empty-gold queries, 82 documents,
2,430 unique global passages, 17 retrieved queries, 85 hits, one unresolved query,
and retrieval SHA256
`301217ec43e722cb399a96714ef94092043908643e0a0dd8e38fbfab8ae3adb1`.
These assertions are not assumptions of the general matching algorithm. Failure
publishes no completed diagnostic. Omit the option for other pinned training
subsets/retrieval experiments. For a replay, repeat the same command with a fresh
`--output-dir`, then `cmp` each of the four outputs. Validate the completed bundle:

```sh
python -B - <<'PY'
import os
from llm_kbc.rag_evidence_coverage import load_diagnostics
rows, manifest = load_diagnostics(os.environ['DIAGNOSTIC'])
print(len(rows), manifest['pilot_verification'])
PY
```

Inspect witnesses manually before attributing limitations to source acquisition,
cleaning or ranking. This selected 18-training-query pilot cannot establish
full-benchmark retrieval effectiveness or RAVEC superiority. Large awards/alias
inventories can produce large witness files; all matches are retained in memory.
V3 retains excluded numeric observations and valid overlapping occurrences, which
can increase witness count, output size and peak RSS. No truncation, sampling or
arbitrary witness limit is applied. Normalized hashes/numeric scans are reused
within each source record, but this does not bound witness multiplicity. Measure
numeric-scanning cost on the real sources; broad optimization remains deferred.
The reader indexes processed witnesses for corresponding retrieved checks rather
than repeatedly serializing/scanning the full list. Excerpt consistency uses an
interval sweep, with storage proportional to distinct excerpts. These changes
do not drop or sample witnesses. Measure
runtime, peak RSS and bundle sizes on the real pilot (for example using
`/usr/bin/time -v`, with its log outside the deterministic bundle). For replay use
`$RUN_ROOT/replay`; compare all four files with `cmp`.
Archive gold-bearing diagnostics separately outside temporary scratch. No real
HPC experiment was run during implementation.

## Comparing preprocessing V1 and V2

The V3 diagnostic reader accepts witness configurations from both explicitly
supported preprocessing policies. Only configuration dispatch changes; lexical
and numeric matching, exclusions, ambiguity and aggregation remain unchanged.
Upstream assembly/passage readers still reject mixed or inconsistent policies.
The diagnostic schema and matching policy remain V3. New implementation hashes
legitimately change manifests; historical manifests are not rewritten.

`--verify-pilot` remains the original V1-specific assertion (including retrieval
hash and passage count). Use the generic diagnostic CLI with the pinned training
SHA256 for V2 and separately verify historical inputs and query identities.
See the [controlled preprocessing comparison](wikipedia_preprocessing.md#controlled-offline-aristotle-comparison-proposed-not-executed).
