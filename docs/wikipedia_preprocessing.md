# RAG-03: offline wikitext preprocessing and evidence passages

This module derives searchable source text from a frozen RAG-02 snapshot. It
performs no retrieval, ranking, embedding, model inference, template downloading,
answer extraction, factual correction or benchmark evaluation. Cleaning rules
are general syntax rules, not relation-specific rules or gold-informed choices.
Original corpora, acquisition metadata and API caches are read only.

## Installation and offline command

One optional, pinned dependency is justified by nested MediaWiki syntax:
[`mwparserfromhell==0.7.2`](https://pypi.org/project/mwparserfromhell/0.7.2/)
(MIT, Python 3.9+, compatible with this project's Python 3.11+). It supplies an
AST instead of a custom regex grammar. The collector/evaluator/inference extras
are unchanged. Install the parser before moving to an offline environment:

```sh
python -m pip install -e ".[dev,evaluation,preprocessing]"
```

No network is used by preprocessing itself. For the locally archived pilot:

```sh
python -m llm_kbc.wikipedia_preprocess \
  --corpus data/evidence/wiki_pilot/smoke_corpus_v2.jsonl \
  --cache-dir data/evidence/wiki_pilot/cache_smoke_v2 \
  --output data/evidence/wiki_pilot/passages_new_run.jsonl \
  --chunk-words 200 --overlap-words 40
```

Choose a new output name for each run; its parent directory must already exist.
The default sidecar inputs are `<corpus>.manifest.json` and
`<corpus>.collection.json`; `--manifest` and `--collection` relocate them explicitly.
`--cache-dir` is optional, but recommended: if omitted, the output states that
cache provenance was **not verified**, rather than claiming a full cache audit.
Supplied but missing/invalid sidecars or caches fail before output publication.

## Input integrity checks

Before cleaning, the pipeline reuses RAG-01's strict document validation and
duplicate detection. It verifies corpus hashes/counts and the manifest's ordered
document metadata, then checks complete RAG-02 status, representation, coverage,
unique acquisition identities, manifest/corpus hash links, pinned source URLs,
revision IDs/timestamps, cutoff checks, license declarations and history links.
It does not accept an incomplete collection, a current extract labeled as source
wikitext, or a sidecar from a different corpus.

When caches are supplied, their hashes and request keys, response-body hashes,
and reconstructed RAG-02 documents are checked. Page IDs, revision timestamps,
cutoff status and attribution must agree with the API response as well. Cache
validation calls only RAG-02's pure parsing functions, never its network client.
Inputs are checked again before publication for ordinary concurrent changes.
Hashes establish consistency/integrity, not authenticity against collusive edits;
retain independently archived checksums and acquisition notes.

## Versioned source transformations

Policy: `wikipedia-preprocessing-v1`, using the pinned parser with
`skip_style_tags=True`. Parser round-trip preservation is checked before offsets
are computed. This is **source-only extraction, not MediaWiki rendering**.
The parser documents [limitations](https://mwparserfromhell.readthedocs.io/en/latest/limitations.html)
around transclusions, crossing syntax, localized namespaces and link trails.

- Wiki links use explicit display text or the literal unpiped title, recursively
  handling nested display markup. Adjacent text/link trails are not separated
  artificially (`[[land border]]s` becomes `land borders`). Labeled external links
  retain their label; unlabeled external links retain their URL.
- Bold/italic apostrophe syntax and recognized formatting wrappers are removed.
  HTML entities are decoded; Unicode spelling and combining forms are not
  normalized. Whitespace is collapsed when passages are assembled. Inserted and
  deleted/struck text remains explicitly qualified; superscripts/subscripts use
  `^{...}`/`_{...}` source notation rather than invented characters or values.
- References, comments, category links, recognized maintenance/hatnote templates
  and citation templates are omitted from passage text **with raw-source loss
  diagnostics**. References/notes can contain facts: their omission is a limitation,
  not a claim that their contents are irrelevant or false.
- Infoboxes with literal, unique named fields preserve every nonempty parameter
  as a literal `field: value`. Field names, value spelling, numeric punctuation
  and ordering are retained; aliases/implicit field references are not resolved.
  Duplicate/positional/nonliteral fields are not guessed. This is not proof of
  template defaults, field semantics or truth.
- Explicit ordered `hlist`/`unbulleted list`/`ubl`/`plainlist`/`flatlist` parameters
  without named options are joined in source order. Known two-argument language
  wrappers retain the supplied text, with a diagnostic for unrendered options.
- A narrow `convert`/`cvt` rule retains a literal numeric value and a recognized
  **source unit token** (`28748 sqkm`, for example). It does no arithmetic,
  rounding, range interpretation or template expansion. Only two positional
  arguments and listed display options are supported. Range/multi-output/unknown
  forms are unprocessed, with all source arguments preserved in diagnostics.
- Simple tables retain captions, unique column headers and rows. A matching row
  becomes `Year: 2001; Recipient: Person A; Amount: 1,234.50`; headerless rows keep
  their ordered cells without invented column names. Nested tables, spanning
  cells, mismatched/ambiguous headers and unsupported layouts are not flattened
  into guessed associations.
- Unknown templates, media links, extension tags, unresolved arguments and
  unsupported tables produce an `[UNPROCESSED ...]` marker. Their complete raw
  source, hash, reason and enclosing location are retained in diagnostics. An
  unknown template's argument is not assumed to be its rendered answer.
- Malformed syntax recovered by the parser as plain text is retained verbatim
  and flagged when known residual delimiters are detected. This is a diagnostic
  heuristic, not a proof that every syntactic error is detected. Unsupported raw
  syntax can therefore remain in a passage; inspect diagnostics before indexing.

There is no current Wikipedia lookup, transclusion expansion, numeric
normalization, inferred recipient/listing fact or benchmark-answer substitution.
Important values may remain only in raw diagnostics when their source structure
is unsupported. Do not treat passages as a complete lossless rendering of the
article or silently index diagnostics as if they were cleaned factual evidence.
The original wikitext remains the authority for manual inspection.

## Sections, chunks and source traceability

Top-level headings define a stack of original heading levels. Equal/shallower
headings close prior sections; deeper headings extend `section_path`. Lead text
has an empty path. Repeated heading names remain distinct through `section_index`.
Paths/levels are stored on every passage; heading locations, including empty
sections with no passages, are also retained in diagnostics. Heading text is
metadata rather than an extra prefix counted in each passage's word budget.

Defaults are **200 Unicode non-whitespace runs per passage**, **40-word overlap**,
step 160, with a final shorter window. Windows stop at section boundaries and
never mix articles. No model tokenizer is used. Word counts are not LLM token
counts. There is no sentence/table-row boundary optimization: long sentences or
rows can cross windows. Overlap reduces context loss but cannot guarantee that
every statement/row fits wholly in one passage.

`source_spans` are zero-based, half-open **Python Unicode character offsets** into
the parent document's original wikitext, with one-based inclusive line numbers.
They enclose top-level AST nodes contributing to the window. Nested infobox
fields/table cells may therefore point to the whole enclosing structure; multiple
overlapping passages can share a large source block. These are **not UTF-8 byte
offsets and not exact alignments of cleaned characters to source substrings**.
Whitespace, links, entity decoding and structural extraction change the text.
Use parent ID, section index and enclosing blocks to inspect the frozen source;
do not present these locations as exact extracted quotation spans.

## Output artifacts

For `passages_new_run.jsonl`, outputs are:

1. `passages_new_run.jsonl`: deterministic passage JSONL.
2. `passages_new_run.jsonl.diagnostics.jsonl`: one diagnostic record per document.
3. `passages_new_run.jsonl.manifest.json`: completion marker, published last.

Every passage includes:

- Stable `passage_id`, parent `doc_id`, article title and source URL.
- Revision ID/timestamp, original retrieval timestamp and language.
- Section path/index/heading level and `[word_start, word_end)` in cleaned section
  word coordinates, distinct from original-source offsets.
- Cleaned `text`, its exact UTF-8 SHA256, configuration and conservative source
  blocks/alignment declaration.

ID policy: `passage-` plus SHA256 of RAG-01 canonical JSON bytes containing parent
ID, section index, word window bounds, cleaned content hash and configuration.
Order is canonical corpus document order, then source section order, then window
start. No timestamp, absolute filesystem path, random value or global output
ordinal enters IDs. Duplicate textual passages in different locations stay
distinct. The same snapshot/configuration/software produces byte-identical output
at different output paths; changing chunk settings intentionally changes IDs.

The manifest records schema `evidence-passages-v1`, completion status, document
and passage counts, all input fingerprints (including supplied caches), parser
version, preprocessing policy/code SHA256, word/overlap configuration, passage and
diagnostic file hashes, and parent licenses/history attribution. Diagnostic events
contain category, action, reason, raw source/hash and enclosing source block;
summary counts distinguish unprocessed/verbatim events from deliberate omissions.

No existing output or symlink is overwritten. Validation/conversion completes
before publication; RAG-01's exclusive hard-link writer publishes each artifact.
This is not an atomic transaction across files. A crash/publication failure can
leave orphan outputs without a completion manifest. Consumers must require the
manifest and verify both hashes. Use a filesystem supporting hard links; archive
all outputs with the original snapshot and source Git revision. The pipeline
currently materializes documents/passages/diagnostics in memory.

## Validation and remaining limitations

Synthetic tests cover nested links, templates, infoboxes, numeric string spelling,
simple/ambiguous tables, Unicode, malformed source, sections, fixed overlap,
coarse source locations, snapshot/cache consistency, stable IDs, byte-identical
replay and no-overwrite behavior. No benchmark gold or evaluation outcomes enter
these tests or transformations.

The archived Albania/Andorra smoke snapshot can be processed offline with the
command above. Inspect the lead border sentences against their original source;
this is a readability/provenance check, **not benchmark evaluation or evidence of
answer completeness**.

Local offline acceptance was executed on Albania revision `1360594420` and Andorra
revision `1361153783`, with default 200/40 windows and API-cache validation. It
produced **181 passages** (107 Albania, 74 Andorra), with **234 unprocessed/verbatim
diagnostic events** (136 Albania, 98 Andorra). Both lead border statements remain
understandable after link cleaning. A replay at a second output path was
byte-identical for passages, diagnostics and manifest. SHA256 checks confirmed
the original corpus, manifest, collection report and two API cache files were
unchanged. Final verified derived output is
`data/evidence/wiki_pilot/rag03_passages_verified.jsonl`, with passage-file SHA256
`0da7b9f2a263c0792959043ca41e596f5cf41e36ad1112932ca0d4333b868f41`.
These are preprocessing checks, not new inference or experimental scores.

Many article structures remain unprocessed; review the
diagnostics before a future retrieval experiment. English namespace/template
conventions are only a limited allowlist, not multilingual template support.
Historical revision time and retrieval time retain their RAG-02 meaning and do
not prove a statement's factual validity. Source text and instructions remain
untrusted data; no source instructions are executed.

## Opt-in table-aware V2 (RAG-04.5.5)

The descriptions above remain the **default V1** contract. Select
`--preprocessing-version wikipedia-preprocessing-v2` explicitly for the new
source-only policy. The same keyword, `preprocessing_version=...`, is accepted by
`clean_sections`, `make_passages`, `preprocess_corpus` and corpus assembly. Unknown
versions fail. There is no mutable global policy switch or new dependency.

V2 uses the same parser, snapshot validation, section boundaries, 200-word windows
and 40-word overlap. It does not render MediaWiki or consult subjects, relations,
gold labels, live templates or evaluation results. Passage schema
`evidence-passages-v1` is unchanged; `configuration.version` and the manifest's
`preprocessing_version` identify the extraction policy. Source revision IDs,
original text hashes, licenses and attribution retain their existing meanings.

### Bounded table rules

- Parse direct rows/cells and captions in source order. Support headerless tables,
  unique leading header paths, standard `th scope="row"`/`scope="col"`, and literal
  row/column spans. Header paths join explicit parent labels with ` / `.
- Require canonical positive integer spans, at most **128 logical columns** and
  **100,000 occupied grid positions**. Validate all spans and expansion cost before
  allocating occupancy. Spans cannot extend beyond the table's actual rows.
- Reject duplicate attributes, zero/negative/nonliteral/oversized spans, overlaps,
  ragged rows, unresolved headers, headers spanning into the body, unsupported
  `headers=` references and `rowgroup`/`colgroup` scope semantics. No missing cell
  or header is guessed. Nested tables and unsupported/malformed geometry retain
  an unprocessed-table marker and complete raw diagnostics.
- A full-width body `th` with no explicit scope and no row span becomes a group
  heading until the next group. Ambiguous group geometry is rejected. Ordinary
  leading body row headers remain cells, not global column definitions.
- A spanning source cell remains one cell. Later rows reference its original
  coordinates and explicitly mark shared context. Empty source cells are `[empty]`;
  nonempty source content removed by noise rules is `[omitted content]`.
- Serialize each row with `Table row: ... . End table row.` so boundaries survive
  whitespace collapse. Include column labels and applicable group headings; joint
  values say `Shared cell across columns [...]`. Headerless shared values say
  `Shared cell across unnamed columns`, without adding numeric coordinates to the
  searchable text. Long rows can still cross fixed windows.

For example, one `Year` cell spanning two rows produces:

```text
Table row: Year: 2001; Recipient: Ada Example. End table row.
Table row: Year: 2001 [shared source cell]; Recipient: Bora Example. End table row.
```

A successful table event has `action="linearized"` and a `structure` containing
logical column count, header-band size, ordered header paths and body/group rows.
Cells record original zero-based row/column, spans, kind/scope, text, applicable
headers, shared status and source-empty status. These extraction decisions are
authoritative for interpreting the generated layout; never reparse delimiters in
untrusted cell strings as structural instructions. They are not semantic fact
verification. Existing readers bind diagnostics by hashes; they do not implement
an independent MediaWiki renderer or prove authenticity against rewritten bundles.
Source blocks remain enclosing top-level nodes, not exact cell/cleaned spans.

### Templates and noise

V2 accepts only two nonempty `sortname` components: both positional or both
explicit `1=`/`2=` (explicit order may differ). Mixed assignments, duplicate keys,
additional options/arguments, unresolved nested templates, media/category links
and unsupported inline nodes are rejected. Plain text, link display text, entities
and attribute-free supported inline formatting are retained. Only the supplied
name components are joined; sorting/link metadata is never used as a name.

The existing `convert`/`cvt` grammar is unchanged. Source number spelling and
recognized source unit remain exact, including decimal precision. Ranges,
conversion targets, compound quantities and other unsupported forms stay marked.

Cell-local unsupported templates do not discard otherwise interpretable cells.
References, citations, comments, categories and media-link filenames do not become
factual cell text. V2 also omits standalone recognized media filenames in cells,
explicit hidden/sort-key wrappers, and table classes `navbox`, `navbox-inner`,
`vertical-navbox`, `sidebar`, with diagnostics. Hidden rows/cells cause geometry
fallback rather than guessing visible layout. Styling is not serialized.
Malformed table fragments are diagnostic markers, not promoted raw evidence.
Insertion/deletion qualifiers and literal link display text remain supported.

This is a bounded lexical policy, not comprehensive HTML/CSS/template handling.
Unrecognized noise can remain; bare media fields in legacy infoboxes and generic
malformed non-table text recovery are not redesigned. Do not infer semantic
support from a recovered name or matching number.

### Controlled offline Aristotle comparison (proposed, not executed)

Use the same archived discovery, historical revisions, queries and raw caches for
both policies. The commands below create a separate store per policy, import
**raw articles only**, and leave the archived assembly/store untouched. Confirm
the supplied paths and free scratch space first. Use the existing environment;
no new packages or network access are required.

```sh
cd "$HOME/LLM-KBC-Thesis"
PY=/scratch/m/mbatsir/llm-kbc/venv-benchmark-modern/bin/python
BASE=/scratch/m/mbatsir/llm-kbc
OLD="$BASE/corpus-v2-audit-naA8TP/cold"
CACHE="$BASE/corpus-v2-audit-naA8TP/revision_cache"
DISCOVERY="$BASE/discovery_pilot_v2_5_audit_01/discovery_5.jsonl"
DCACHE="$HOME/LLM-KBC-Thesis/data/evidence/discovery_pilot_v1/cache"
RUN=$(mktemp -d "$BASE/preprocessing-v1-v2-XXXXXX")
printf '%s\n' "$RUN"  # Preserve this directory and all logs on any failure.
git rev-parse HEAD > "$RUN/source-commit.txt"
git diff --binary > "$RUN/source.diff"
sha256sum src/llm_kbc/{wikipedia_preprocess,rag_corpus_assembly,bm25_retrieval,rag_evidence_coverage}.py > "$RUN/code.sha256"

for POLICY in wikipedia-preprocessing-v1 wikipedia-preprocessing-v2; do
  mkdir "$RUN/$POLICY"
  for PASS in cold warm replay; do
    /usr/bin/time -v -o "$RUN/$POLICY/$PASS.time.txt" \
      "$PY" -B -m llm_kbc.rag_corpus_assembly \
      --discovery "$DISCOVERY" --discovery-cache-dir "$DCACHE" \
      --revision-cache-dir "$CACHE" --store-dir "$RUN/$POLICY/articles" \
      --reuse-snapshot "$OLD/corpus.jsonl" - "$CACHE" \
      --output-dir "$RUN/$POLICY/$PASS" --offline-only \
      --preprocessing-version "$POLICY" --chunk-words 200 --overlap-words 40 || exit 1
  done
  for FILE in "$RUN/$POLICY/warm/"*; do
    cmp "$FILE" "$RUN/$POLICY/replay/$(basename "$FILE")" || exit 1
  done
  /usr/bin/time -v -o "$RUN/$POLICY/retrieval.time.txt" \
    "$PY" -B -m llm_kbc.rag_retrieval \
    --assembly "$RUN/$POLICY/warm" --discovery "$DISCOVERY" \
    --discovery-cache-dir "$DCACHE" --store-dir "$RUN/$POLICY/articles" \
    --revision-cache-dir "$CACHE" --output "$RUN/$POLICY/retrieval.jsonl" --top-k 5 || exit 1
  for PASS in first replay; do
    /usr/bin/time -v -o "$RUN/$POLICY/diagnostics-$PASS.time.txt" \
      "$PY" -B -m llm_kbc.rag_evidence_coverage \
      --train data/lm_kbc_2026/train.jsonl \
      --expected-train-sha256 ad37cd30d1ff4b9f1ef2579b25e64093b202c40da11e8c412e13386f1e5d332e \
      --retrieval "$RUN/$POLICY/retrieval.jsonl" --assembly "$RUN/$POLICY/warm" \
      --discovery "$DISCOVERY" --discovery-cache-dir "$DCACHE" \
      --store-dir "$RUN/$POLICY/articles" --revision-cache-dir "$CACHE" \
      --output-dir "$RUN/$POLICY/diagnostics-$PASS" || exit 1
  done
  for FILE in queries.jsonl summary.json report.md manifest.json; do
    cmp "$RUN/$POLICY/diagnostics-first/$FILE" "$RUN/$POLICY/diagnostics-replay/$FILE" || exit 1
  done
  du -sh "$RUN/$POLICY"
done
for FILE in query_articles.jsonl articles.jsonl corpus.jsonl; do
  cmp "$RUN/wikipedia-preprocessing-v1/warm/$FILE" "$RUN/wikipedia-preprocessing-v2/warm/$FILE" || exit 1
done
```

Run this as a reviewed script/subshell, not by pasting `exit` commands into an
interactive login shell. The `cold` versus `warm` assembly manifests legitimately
differ in reuse counters; compare **warm versus replay**, including their manifests.
Original V1 manifests require their original implementation revision for exact
byte replay; current-code V1 is an additional controlled reference.

Do **not** use the V1-specific diagnostic `--verify-pilot` on V2: it pins the old
retrieval hash and 2,430 passage count. Keep those assertions unchanged. Independently
verify both new manifests' 18 ordered identities/82 documents against the archived
inputs, exact per-document revision/content fingerprints, and the same 297 objects,
3,762 aliases and five empty-gold queries. Collection-report fingerprints may
change because they also reference derived passage artifacts.

Load both diagnostics with `load_diagnostics()`, compare `summary.json` overall
and per-relation metrics and join `queries.jsonl` by exact identity for per-query
changes. Raw mention results should remain unchanged. Inspect retained tables,
qualifiers, false associations, unsupported events, passage counts/bytes and noise,
not just mention gains. The conservative numeric matcher remains unchanged;
physical quantity presence and eligible mention coverage can differ. BM25's N,
document frequencies and length statistics may change; its scoring policy does not.
Record GNU time peak RSS/runtime and artifact disk sizes, then archive gold-bearing
diagnostics separately outside temporary scratch. This inspected training pilot
is development evidence, not held-out retrieval or RAVEC superiority evidence.
