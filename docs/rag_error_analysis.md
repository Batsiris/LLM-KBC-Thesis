# Standard RAG prediction-level error analysis

This is a retrospective, CPU-only **validation diagnostic**, not a runtime
controller, a new benchmark result, or evidence that RAVEC works. Gold labels
are used only after predictions have been frozen. No test split is supported.
This milestone does not analyze evidence coverage, retrieval causality,
numerical distances, or individual object assignments.

## Invocation after independent code review

The following commands are **proposed execution commands**. The full real
archive analysis has deliberately not been executed during implementation.
Use the existing environment with the evaluation extra (pandas); no model,
Transformers installation, GPU or network is required for analysis or `--help`.
Local Git must contain the pinned historical experiment source commit.

```powershell
.\.venv\Scripts\python.exe -B -m llm_kbc.rag_error_analysis --help
.\.venv\Scripts\python.exe -B -m llm_kbc.rag_error_analysis `
  --bundle C:\Users\user\Downloads\standard_rag_validation_bundle.tar.gz `
  --checksum C:\Users\user\Downloads\standard_rag_validation_bundle.tar.gz.sha256 `
  --gold data/lm_kbc_2026/val.jsonl `
  --output results/rag_error_analysis_v1
```

Portable example using explicit archive locations:

```bash
python -B -m llm_kbc.rag_error_analysis \
  --bundle "$ARCHIVE/standard_rag_validation_bundle.tar.gz" \
  --checksum "$ARCHIVE/standard_rag_validation_bundle.tar.gz.sha256" \
  --gold data/lm_kbc_2026/val.jsonl \
  --output "$ANALYSIS_PARENT/rag_error_analysis_v1"
```

The output directory must not exist; its parent must exist. Symlinked output
ancestors and outputs inside the gold directory are refused. Do not copy or
rename test labels to bypass the validation contract. Baseline predictions,
reports, CSVs, archives and datasets are never written.

## Reviewed input contract

The CLI fixes these expectations; file paths are configurable:

| Expectation | Value |
|---|---|
| Outer bundle SHA256 | `500ea5581673986344e3b47a3ed2ddaf0f1b0dec3d86a9da924107c1fab5b4e6` |
| Validation gold SHA256 | `ba86b53ac38eb4b23b80391b291e5987ff4bbfe79827596fc09751b1bb0ce2be` |
| Records per model | 475 |
| Experiment source commit | `f7db866d737a5ec8c96e4512fd274c2fb3f11836` |
| Official evaluator commit | `e079024b809568f28cded5537203dfd52f5b04ae` |
| Packing identity | `1e89f1f8f26edb040002865741e47b7cb49a148fc230439628a832642d8858f2` |
| Numerical tolerance | 0.05 |

`analyze()` exposes explicit expected bundle/gold hashes and record-count
overrides for synthetic unit fixtures. They are always recorded in the output
manifest, never inferred from inputs. The CLI does not offer these overrides.
No expected score or parse-failure count is hardcoded as an analytical result.

Exactly four unique model archives are required. Model IDs, immutable revisions
and tokenizer profiles come from `configs/rag_context_v1.json` in the **pinned
experiment commit**, not a mutable working-tree configuration. The eleven
recorded inference source hashes are checked against that commit's local Git
objects; Git is never allowed to fetch missing objects. The local evaluator and
license are checked against their provenance before scoring.

## Archive-level validation boundary

The outer and nested SHA256 sidecars and every entry of each payload
`SHA256SUMS` are verified before interpreting run JSON. The expected format is
four outer folders, each containing one `.tar.gz`, its sidecar, and a payload
`SHA256SUMS`. Each nested archive contains the five inference artifacts, report,
verification JSON, source commit, and paired inference/evaluation logs.

Archives are read **in memory, never extracted**. Traversal, absolute/Windows
drive paths, backslashes, controls, reserved Windows names, case-insensitive
duplicate paths, file/directory collisions, links and special entries are
rejected. Compressed archives are limited to 64 MiB each, individual expanded
members to 16 MiB, total expanded content per archive to 128 MiB, and entries to
256. These bounds cover this small transfer format, not a general corpus export.
JSON rejects duplicate keys, nonstandard constants and nonfinite parsed floats.

Validation reconciles:

- Exact gold/prediction/packed-input identity coverage and original order;
  duplicate subject–relation identities are errors, never last-wins updates.
- Original prediction bytes and their recorded hashes.
- Every raw response, its parsing status and exact parser error; failure logs
  must be the exact ordered failure subset, with empty scoring predictions.
- Metadata counters, selected model/revision/profile, prompt and abstention
  policies, recorded greedy settings, input-token bindings and experiment hash.
- Completion-file hashes, archived verification contents and report provenance.
- Shared logical-context bindings across all four models, allowing native
  token-count/token-ID differences.
- All overall and relation-level official metrics, with exact numerical
  equality and no rounding/tolerance. Disagreement blocks publication and
  identifies the model, metric and differing values.

This is **not** `rag_inference.verify()` or a replay of native generation-policy
or tokenizer verification. The evidence chain and native assets are absent.
Recorded `tokenizer-backed/output` verification is retained as historical HPC
evidence; it is not represented as a new local verification. All original
generation fields remain fingerprinted and recorded, but no Transformers-based
generation-default reconstruction is attempted here.

Historical `working_tree_dirty` flags and exact source hashes are retained.
Their historical cause remains unverified. Checksums bind the supplied bytes;
they do not independently authenticate authorship or establish factual truth.

## Scoring and taxonomy

`evaluate_per_sr_pair()` supplies G (`total_gt`), P (`total_pred`), T (`tp`),
precision, recall and F1. FP is P−T and FN is G−T. The existing candidate-audit
aggregation helper invokes the official macro/micro functions in official
relation/subject order. Numeric prediction arrays are never sorted or repaired.

| Primary category | Definition |
|---|---|
| `complete_nonempty_answer` | G > 0 and T = G = P |
| `partially_correct_answer` | T > 0 and either FN > 0 or FP > 0 |
| `entirely_unmatched_answer` | G > 0, P > 0 and T = 0 |
| `correct_scoring_abstention` | G = 0 and P = 0 |
| `incorrect_scoring_abstention` | G > 0 and P = 0 |
| `nonempty_prediction_against_empty_gold` | G = 0 and P > 0 |

These categories are exhaustive and disjoint. They do not label unmatched
objects as hallucinations or establish unique object-level credit.

Official precision is 1 for empty predictions; recall is 1 for empty gold.
Empty/empty F1 is 1; exactly one empty set gives F1 0. A malformed generation
against empty gold can therefore receive F1 1. Its orthogonal
`parse_failure_abstention` flag prevents interpreting that score as a successful
intentional abstention. Parse failures remain in every applicable denominator.

Official string normalization/deduplication differs from exact raw string
deduplication; both duplicate counts are retained. The official numeric matcher
uses the first gold alias, greedy order and its existing signed-denominator/zero
behavior. These upstream semantics are preserved, not repaired. Macro F1 is the
mean of per-query F1, not the harmonic mean of aggregate precision and recall.

## Output schemas and ordering

Only three artifacts are published:

- **`queries.jsonl`**: roster order (Qwen, Ministral, Granite, Gemma), then original
  gold-file order. Each row has `model_id`, 1-based `input_index`, original
  `SubjectEntity`/`Relation`, the unchanged official `score` record, FP/FN,
  gold cardinality/bin, raw prediction count, exact/normalized duplicate counts,
  primary category, parsing status, numeric-normalization flag, parser error,
  raw-response SHA256 and lexical unclosed-array observation.
- **`summary.json`**: unique query and unique gold-object counts, model-query
  instance counts, pooled descriptive counts/rates, and per-model overall,
  relation, cardinality, category and parsing-status summaries. Each model records
  successful exact archived-report parity. Official metrics are per model;
  pooled cross-model metrics are deliberately not introduced.
- **`manifest.json`**: completion status, schema/policy versions, validation-only
  scope, expected and actual fingerprints, nested/payload inventories,
  historical experiment provenance, preserved dirty flags, complete recorded
  generation configurations, analysis source hashes/Git HEAD, evaluator
  provenance, environment versions, output checksums and limitations.

Cardinality bins are fixed: `0`, `1`, `2-5`, `6-20`, `21-100`, `101+`.
Each diagnostic rate records numerator, denominator and value; an empty
diagnostic denominator gives `null`, and empty strata have `official_metrics:
null`. Official empty-set conventions remain separate. Pooled gold-object
instances count repeated evaluations; `unique_gold_objects` counts the gold
objects once. Four evaluations of 475 queries are 1,900 **model-query instances**,
not 1,900 distinct queries.

`parsing_status` is one of `parsed_nonempty`, `parsed_empty`, or
`parse_failure_abstention`. `token_budget_exhaustion` remains `null`: malformed
or unclosed text does not establish a stopping reason. Numeric normalization
reuses the existing parser and preserves token spelling. Responses are not
repaired; raw content stays in the unchanged input archives, referenced by hash.

Serialization reuses UTF-8 canonical JSON with sorted object keys, compact
separators, no NaN and one LF per record. There are no analysis timestamps,
temporary paths or measured execution times in deterministic payloads. Given
identical inputs, analysis code, local Git HEAD and environment versions,
repeated execution to different destinations is byte-identical.

## Publication and consumption

All validation and score-parity checks finish before reserving the output
directory. Inputs are reread to detect ordinary concurrent changes. Each file
uses the existing atomic hard-link/no-clobber publisher; `manifest.json` is last.
An interruption may leave orphaned diagnostic files, but no valid completion
marker. Such directories must be preserved and a new destination selected.

`load_analysis(output_dir)` requires a matching completion manifest and verifies
both output byte counts/hashes. It is a completion/checksum reader, **not** a
semantic re-audit against the original archives. Rehashed malicious outputs are
outside this reader's guarantee; reproduce analysis from trusted pinned inputs
when stronger verification is required. Hard-link support is required by the
publication filesystem; this is not a multi-file transaction or a distributed
filesystem crash-durability guarantee.

## Tests and deferred work

Synthetic tests cover official scoring and edge cases, the six categories,
parsing/abstention, duplicates, cardinality boundaries, identity coverage,
rehash-resistant input contradictions, archive safety, provenance, report
disagreement, deterministic replay, overwrite refusal and interruption handling.
No test reads the real transfer bundle or validation/test labels, accesses the
network, loads models or initializes CUDA.

Evidence coverage, retrieval/generation attribution, numeric distance or unit
analysis, object assignments, closed-book paired comparisons and RAVEC remain
separate later milestones requiring approval.
