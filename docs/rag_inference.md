# Standard RAG inference v1

This external-evidence baseline is not an official closed-book submission. It
consumes frozen `rag-context-v1` messages: zero demonstrations, one generation per
record/model, no evidence editing, retries, repair or answer filtering by default. All
no-evidence outcomes receive generation. The unchanged strict parser preserves
finite numeric token spelling and whole-fence behavior; malformed responses become
explicit `parse-failure-as-abstention-v1` predictions. Infrastructure failures do
not become abstentions. No real GPU RAG inference was executed during implementation.

## CLI

`python -m llm_kbc.rag_inference --help` needs no GPU libraries. Commands:

- `run`: complete packed input, one model, exclusive new run; `--preflight-only`
  verifies actual native tensor serialization on CPU without weights/CUDA,
  generation, output reservation or completed predictions.
- `verify`: completed-run/output validation and native reconstruction by default.
  `--structural-only` omits tokenizer reconstruction.
- `report`: separate full aligned train/val scoring, always native-verified.

The Python `run()` (including preflight-only) and `report()` APIs reject any
`structural_only` argument explicitly. Only `verify()` accepts it, as a boolean;
unknown loading/verification options fail rather than being forwarded upstream.

All require `--contexts`, `--config`, `--retrieval`, `--assembly`, `--discovery`,
`--discovery-cache-dir`, `--store-dir`, `--revision-cache-dir`, `--cache-dir`,
`--model` and independently supplied `--expected-packing-identity`.
Optional `--model-cache MODEL=HUB_CACHE` is repeatable for distinct roster models;
`--expected-records N` asserts coverage without defining a benchmark size.
`run` also requires `--output-root` and `--run-id`. `verify`/`report` require
`--predictions`; `report` additionally requires `--data-dir` and `--split train|val`.
No independent inference hyperparameter overrides or partial-split scoring exist.

The approved tracked configuration fixes all four pinned profiles, Gemma native
default, Qwen thinking disabled, other thinking default, BF16, explicit Ministral
FP8-to-BF16 and Gemma NF4 double quantization. Generation reuses the benchmark's
seed 0, greedy/no-sampling, one beam/sequence, batch 1, 512 new tokens, 4096 context,
eager attention, native model EOS/padding fallback and strict determinism settings.
Third-party kernels/hardware/software can still affect reproducibility.

## Input identity and cache-only loading

The existing context reader verifies all upstream artifacts and reconstructs
packing/tokenization; reconstruction is verification only. Selected-model full
preflight uses copies of the frozen messages. Its complete metadata preserves
Ministral checkpoint quantization omitted from the packed serialization subset.
Assets and serialization must match packing. All model/tokenizer Hub loading is
cache-only with explicit immutable revisions and no remote code.

`benchmark._verified_batch` serves CPU preflight and actual generation. It calls
native `apply_chat_template` once with the packed settings, `truncation=False`,
`return_tensors="pt"`, `return_dict=True`. Supported results are tensor mappings
(including BatchEncoding) or a raw `[1,L]` tensor. Input IDs are nonnegative
integers, not bools/floats; lists are never coerced. Supported auxiliary fields
are an all-one attention mask, all-zero token types and consecutive zero-based
position IDs, each length L. Missing masks receive explicit ones to prevent
automatic padding inference. Unsupported fields, layouts and masks fail closed.
No rendered-text retokenization, special-token insertion, padding removal or
alternate serialization occurs. Actual four-model generation-format compatibility
still requires Aristotle CPU preflight.

Before every generation the actual batch must match packed message hash, count
and `sha256(json.dumps(token_ids).encode("utf-8"))`, with L <= 3584 and
L + 512 <= 4096. Packed expectations are never replaced by observations. Message
mutation is rejected. Successfully generated records retain verified input
identities in order. Assets are checked through loading; packed/upstream native
reconstruction is repeated before terminal publication. This is not protection
against arbitrary concurrent filesystem mutation.

Loaded configuration type and exposed commit must agree with the profile. Missing
loaded-config commits are recorded as null, not invented. An exposed false
four-bit flag contradicts NF4. Requested loader quantization and reliable runtime
observations are recorded; absent instrumentation is not proof of actual weights.

## Artifacts, completion and verification

Layout: `ROOT/PACKING_ID/MODEL_SLUG-REVISION_HASH/0-shot/RUN_ID/predictions.jsonl`.
ROOT must be absolute and a dedicated RAG namespace; traversal is rejected. Existing
runs and symlinked ancestors are rejected. Keep Windows output paths short.
The unchanged runner writes predictions with exactly SubjectEntity, Relation and
flat-string ObjectEntities, plus `.raw.jsonl`, `.failures.jsonl`, `.metadata.json`.
Only after successful validation is `.manifest.json` published last using the
exclusive same-filesystem hard-link primitive. Its `rag-inference-v1` completion
schema differs from the benchmark's pre-generation prepared manifest.

Metadata records current source commit/dirty state/file hashes, runtime generation,
environment/GPU/warnings/VRAM/timing, selected tokenizer/serialization, ordered
expected/actual input identities and context associations, packed-file hashes,
upstream provenance and archived packing implementation/library identities.
Experimental identity excludes physical cache/output paths and runtime duration.
The terminal manifest hashes predictions, raw responses, failure log and finalized
metadata, avoiding circular hashes. Hashes establish consistency, not authenticity.

Both verification modes require all five run files, expected configuration/packing
identity, original contexts and upstream evidence artifacts. Native verification
also needs all four cached tokenizers. Structural/output verification cannot
establish native token counts or actual current assets. Both replay the existing
parser, reconstruct exact failures/reasons, validate ordered complete predictions,
counters, profile, active generation settings, provenance and recorded actual
input verification. Rehashed contradictions against reconstructed inputs fail.
Generation-policy verification uses the installed Transformers `GenerationConfig`
with the unchanged producer's explicit greedy settings and recorded EOS/padding.
All supplied non-sampling controls must equal that reference, including repetition,
minimum lengths, forced/suppressed tokens, biases, alternative search, stopping,
cache and output controls. Neutral 4.57 legacy fields remain supported when absent
from a newer schema. Omitted defaults and additional native default fields are
accepted; unknown fields fail closed and require the recorded library environment.
Temperature/top-k/top-p/min-p/typical-p/epsilon/eta sampling parameters are inactive
under the enforced greedy policy and may differ if numerically well formed.
The serialization's Transformers version is provenance, not an active control.
This CPU-only schema check needs Transformers even for structural verification;
it loads no model configuration, tokenizer, weights or CUDA. Native 5.5.0/backend
execution still requires Aristotle validation. No producer settings are changed.
A coherent fabricated history is not authenticated: verification does not prove
that the claimed model actually generated the raw responses.

Interruption/OOM preserves available diagnostics; partial predictions are not
published. Later finalization failure may leave complete predictions/metadata
without a terminal manifest; readers reject these orphans. No overwrite, resume,
automatic retry or cleanup occurs. Publication is not a multi-file transaction or
power-loss guarantee. Use fresh run IDs and preserve failures.

Gold enters only separate reporting. It requires the reviewed full train/val
fingerprint and complete ordered scoring identities (475 for official validation),
then calls unchanged LMKBC2026Evaluator. Gold SHA256 is recorded at evaluation
time, never fabricated during inference. Official aliases/deduplication, 5% numeric
tolerance, empty-answer behavior and macro/micro metrics remain unchanged. The
18-query training pilot cannot be scored against the full training split.

## Aristotle repack and CPU preflight (proposed, not executed)

The supplied original pilot used commit 513e820 and Gemma default, retaining 85/85
passages for 18 queries, maximum 2764 tokens. Its archive was not locally inspected:
`/home/m/mbatsir/llm-kbc-archives/rag-context-packing-8dBB6E/context_packing_pilot.tar.gz`.
Original context SHA256:
`f54ab4445a164fd1d1f0a5561eee9134195ece4884a5e9531edd98ffdd9f01dc`;
manifest SHA256 `b20a96fe231f6215a228b5e3e679c3685c9db7ac7536988f5c41e852cdc696b6`;
packing identity `74106b12225b9b6e05e2c9e5415becdd2e506d5a4a38549786eaa20829cc6454`.
Never modify or relabel it. After reviewed code is committed/synchronized, restore
original artifacts read-only and explicitly set their real paths below.

```bash
set -euo pipefail
cd "$HOME/LLM-KBC-Thesis"
BASE=/scratch/m/mbatsir/llm-kbc
source "$BASE/venv-benchmark-modern/bin/activate"
export HF_HOME="$BASE/hf-cache" HF_HUB_CACHE="$BASE/hf-cache/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export TMPDIR="$BASE/tmp" XDG_CACHE_HOME="$BASE/cache"
: "${ASSEMBLY_DIR:?}" "${ARTICLE_STORE:?}" "${REVISION_CACHE:?}"
: "${RETRIEVAL:?}" "${DISCOVERY:?}" "${DISCOVERY_CACHE:?}" "${ORIGINAL_CONTEXTS:?}"
NEW=$(mktemp -d "$BASE/rag-inference-repack-XXXXXX")
UPSTREAM=(--retrieval "$RETRIEVAL" --assembly "$ASSEMBLY_DIR"
  --discovery "$DISCOVERY" --discovery-cache-dir "$DISCOVERY_CACHE"
  --store-dir "$ARTICLE_STORE" --revision-cache-dir "$REVISION_CACHE"
  --config configs/rag_context_v1.json --cache-dir "$HF_HUB_CACHE")
for NAME in contexts replay; do
  python -B -m llm_kbc.rag_context pack "${UPSTREAM[@]}" --expected-count 18 --output "$NEW/$NAME.jsonl"
done
python -B -m llm_kbc.rag_context verify "${UPSTREAM[@]}" --expected-count 18 --output "$NEW/contexts.jsonl"
cmp "$NEW/contexts.jsonl" "$NEW/replay.jsonl"
cmp "$NEW/contexts.jsonl.manifest.json" "$NEW/replay.jsonl.manifest.json"
python - "$ORIGINAL_CONTEXTS" "$NEW/contexts.jsonl" <<'PY'
import json, sys
from pathlib import Path
old, new = [[json.loads(x) for x in Path(p).read_text().splitlines()] for p in sys.argv[1:]]
fields = ('input_index','query_provenance','original_passage_ids','retained_passage_ids',
          'dropped_passage_ids','messages','messages_sha256','task_only','attempts',
          'final_serialization','outcome','reason')
assert len(old) == len(new)
for a,b in zip(old,new):
    assert {k:a[k] for k in fields} == {k:b[k] for k in fields}
print('Frozen evidence/messages/native measurements agree')
PY
PACKING_ID=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["packing_identity_sha256"])' "$NEW/contexts.jsonl.manifest.json")
COMMON=("${UPSTREAM[@]}" --contexts "$NEW/contexts.jsonl" --expected-packing-identity "$PACKING_ID" --expected-records 18)
MODELS=('Qwen/Qwen3.5-9B' 'mistralai/Ministral-3-14B-Instruct-2512'
        'ibm-granite/granite-4.1-8b' 'google/gemma-4-31B-it')
for MODEL in "${MODELS[@]}"; do
  python -B -m llm_kbc.rag_inference run "${COMMON[@]}" --model "$MODEL" \
    --output-root "$BASE/results/standard_rag" --run-id cpu-preflight --preflight-only
done
```

Any unexpected evidence/message/native token difference blocks generation. Updated
benchmark.py affects packing implementation hashes; new manifests/packing identity
may differ. The reader preserves archived hashes, not rewriting them to current
code. Gemma configuration synchronization matches the supplied default-profile
pilot, without making old disabled-profile artifacts interchangeable.

## Future GPU pilot and verification (not executed)

The script mirrors existing ampere/one-GPU/05:55:00 practices; confirm site resource
availability/policy. It loads one model per process. Submit mode creates scratch
log directories and supplies actual sbatch output/error options; #SBATCH cannot
expand shell variables. Existing baseline scripts remain unchanged.

```bash
unset CUDA_VISIBLE_DEVICES
export BENCH_SCRATCH_ROOT="$BASE"
export BENCH_PYTHON="$BASE/venv-benchmark-modern/bin/python"
export BENCH_OUTPUT_ROOT="$BASE/results/standard_rag" BENCH_LOG_DIR="$BASE/logs/rag-slurm"
export RAG_CONTEXTS="$NEW/contexts.jsonl" RAG_PACKING_ID="$PACKING_ID"
export RAG_RETRIEVAL="$RETRIEVAL" RAG_ASSEMBLY="$ASSEMBLY_DIR"
export RAG_DISCOVERY="$DISCOVERY" RAG_DISCOVERY_CACHE="$DISCOVERY_CACHE"
export RAG_ARTICLE_STORE="$ARTICLE_STORE" RAG_REVISION_CACHE="$REVISION_CACHE"
export RAG_EXPECTED_RECORDS=18
bash scripts/slurm/rag_inference.sbatch submit qwen pilot-v1
# Alternative, not additionally with the same run IDs: mapped sequential %1 array
# bash scripts/slurm/rag_inference.sbatch submit array pilot-v1
```

For each output, run `python -m llm_kbc.rag_inference verify "${COMMON[@]}"
--model MODEL --predictions PATH`. A later full validation report uses its own
complete contexts and `report` with the same required context arguments plus
`--data-dir data/lm_kbc_2026 --split val --predictions PATH`. Never use training
pilot contexts for full validation. Archive all run files, contexts/upstream
artifacts/cache, environment, source revision and Slurm logs outside scratch.

Exact verification/report command forms (set the paths to real completed outputs):

```bash
: "${MODEL:?}" "${PREDICTIONS:?}"
python -B -m llm_kbc.rag_inference verify "${COMMON[@]}" \
  --model "$MODEL" --predictions "$PREDICTIONS"
# Optional weaker verification: append --structural-only; still no generation.

# Separate future full-validation report, not the 18-query pilot:
: "${VAL_CONTEXTS:?}" "${VAL_PACKING_ID:?}" "${VAL_RETRIEVAL:?}" "${VAL_ASSEMBLY:?}"
: "${VAL_DISCOVERY:?}" "${VAL_DISCOVERY_CACHE:?}" "${VAL_ARTICLE_STORE:?}" "${VAL_REVISION_CACHE:?}"
python -B -m llm_kbc.rag_inference report \
  --contexts "$VAL_CONTEXTS" --config configs/rag_context_v1.json \
  --expected-packing-identity "$VAL_PACKING_ID" --expected-records 475 \
  --retrieval "$VAL_RETRIEVAL" --assembly "$VAL_ASSEMBLY" --discovery "$VAL_DISCOVERY" \
  --discovery-cache-dir "$VAL_DISCOVERY_CACHE" --store-dir "$VAL_ARTICLE_STORE" \
  --revision-cache-dir "$VAL_REVISION_CACHE" --cache-dir "$HF_HUB_CACHE" \
  --model "$MODEL" --predictions "$PREDICTIONS" --data-dir data/lm_kbc_2026 --split val
```

## Matched empty-evidence ablation (RAG-07.1)

The opt-in `--empty-evidence` condition is supported for **Qwen/Qwen3.5-9B only**.
It first validates the original frozen contexts through the complete native
reader chain. It then changes only the decoded user object's `evidence` value
to `[]`, retaining the field, all other user fields, canonical JSON serialization
and the exact system message. It does not repack, retrieve, rewrite instructions,
read gold labels or select a smaller cohort. This is a matched intervention on
Standard RAG, distinct from the earlier zero-shot prompt.

The selected tokenizer is reloaded through the existing cache-only preflight;
its assets and native settings must match the source packing. Transformed message
hashes, input token counts and token-ID hashes are freshly computed and checked
again in the generation tensor path. Original empty-evidence controls must retain
identical messages **and** native measurements. Structural-only verification is
not supported for this condition. Default Standard RAG behavior is unchanged.

Metadata `rag.evidence_ablation` records policy `matched-empty-evidence-v1`, the
original ordered input bindings, unchanged input indices, and changed/unchanged
counts. The source `packing_identity_sha256` still identifies the **original**
contexts; it is not a claim that the transformed prompts are those contexts.
The experiment identity includes the transformation and new input measurements.
Outputs are isolated beneath `<output-root>/matched-empty-evidence-v1/`, followed
by the existing packing/model/condition/run layout. Completion manifests identify
`matched_empty_evidence_predictions`. Raw logs, abstentions, interruption handling,
no-overwrite checks and separate official scoring remain the existing paths.
Use the flag consistently for `run`, `verify` and `report`.

The matched validation run must use all **475** original ordered queries. The
expected **28** original empty-evidence queries are an unchanged-input control
cohort, not exclusions; verify their count and retain their recorded indices
before GPU execution. Do not equate identical inputs with a guarantee of identical
outputs across different hardware or software. Gold may enter only the separate
offline `report` step.

The locally inspected original Qwen transfer bundle records revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`, full BF16/no quantization, thinking
disabled, seed 0, eager attention, batch size 1, greedy `do_sample=False`, one beam,
512 new tokens and a 4096-token context ceiling. Actual generation EOS and padding
were both **248044** (the tokenizer's EOS was separately **248046**); do not replace
model-generation EOS with tokenizer EOS. The loader remains unchanged. Match the
original isolated environment, including Transformers 5.5.0 and PyTorch
2.8.0+cu128; compare the resulting generation configuration and environment record
with the archived original metadata before accepting the experiment as matched.

Required Aristotle inputs are the original `contexts.jsonl` and completion
manifest, frozen packing `config.json`, retrieval/discovery JSONL and manifests,
discovery selected-article artifact and cache, complete assembly/article store and
revision cache, and the bound tokenizer snapshots for **all four** original
packing profiles. The assembly requires `manifest.json`, `articles.jsonl`,
`query_articles.jsonl`, `query_availability.jsonl`, `corpus.jsonl` with its manifest
and collection report, and `passages.jsonl` with its manifest and diagnostics.
Only Qwen weights are needed for generation. Keep the original
Qwen prediction sidecars/manifest and environment/logs for comparison. The local
transfer bundle does not supply the complete native evidence/tokenizer chain.
The historical inference dirty-flag limitation remains unresolved.

After code review and explicit synchronization, set the existing `RAG_*` paths
to the original full-validation artifacts (never new retrieval or edited contexts).
The following are proposed commands, **not an executed ablation**:

```bash
cd "$HOME/LLM-KBC-Thesis"
: "${BENCH_SCRATCH_ROOT:?}" "${BENCH_PYTHON:?}" "${HF_HUB_CACHE:?}"
: "${RAG_CONTEXTS:?}" "${RAG_CONFIG:?}" "${RAG_RETRIEVAL:?}" "${RAG_ASSEMBLY:?}"
: "${RAG_DISCOVERY:?}" "${RAG_DISCOVERY_CACHE:?}" "${RAG_ARTICLE_STORE:?}" "${RAG_REVISION_CACHE:?}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$BENCH_SCRATCH_ROOT/huggingface}"
export XDG_CACHE_HOME="$BENCH_SCRATCH_ROOT/cache" TMPDIR="$BENCH_SCRATCH_ROOT/tmp"
export RAG_PACKING_ID=1e89f1f8f26edb040002865741e47b7cb49a148fc230439628a832642d8858f2
export RAG_EXPECTED_RECORDS=475 RAG_EMPTY_EVIDENCE=1
export BENCH_OUTPUT_ROOT="$BENCH_SCRATCH_ROOT/results/rag_empty_evidence"
MATCHED=(--contexts "$RAG_CONTEXTS" --config "$RAG_CONFIG"
  --retrieval "$RAG_RETRIEVAL" --assembly "$RAG_ASSEMBLY"
  --discovery "$RAG_DISCOVERY" --discovery-cache-dir "$RAG_DISCOVERY_CACHE"
  --store-dir "$RAG_ARTICLE_STORE" --revision-cache-dir "$RAG_REVISION_CACHE"
  --cache-dir "$HF_HUB_CACHE" --model Qwen/Qwen3.5-9B
  --expected-packing-identity "$RAG_PACKING_ID" --expected-records 475 --empty-evidence)
# CPU preflight only: run in an appropriate CPU allocation with existing scratch caches.
CUDA_VISIBLE_DEVICES="" "$BENCH_PYTHON" -B -m llm_kbc.rag_inference run "${MATCHED[@]}" \
  --output-root "$BENCH_OUTPUT_ROOT" --run-id empty-validation-v1 --preflight-only
# Gate: verified_records=475, unchanged_input_count=28, changed_input_count=447.
# Submit only after reviewing preflight and original-run configuration/environment.
bash scripts/slurm/rag_inference.sbatch submit qwen empty-validation-v1
# After completion, PREDICTIONS is the newly created ablation prediction path.
"$BENCH_PYTHON" -B -m llm_kbc.rag_inference verify "${MATCHED[@]}" --predictions "$PREDICTIONS"
"$BENCH_PYTHON" -B -m llm_kbc.rag_inference report "${MATCHED[@]}" --predictions "$PREDICTIONS" \
  --data-dir data/lm_kbc_2026 --split val
```

The Slurm wrapper accepts `RAG_EMPTY_EVIDENCE=0` (default) or `1`; the latter
rejects non-Qwen tasks and forwards the explicit flag. It preserves scratch log,
cache and output safeguards. Keep every ablation artifact separate, archive it
outside scratch, and use a fresh run ID for retries. No real 475-query native
preflight, verification of the 28 controls, or GPU ablation was performed locally.
