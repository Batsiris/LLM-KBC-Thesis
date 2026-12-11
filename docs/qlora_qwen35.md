# Qwen 3.5 QLoRA v1 (candidate environment, not yet GPU validated)

This opt-in extension uses `--profile qwen35`. The default `qwen25` training and
FP16 adapter-inference paths retain their original settings. No RAG evidence,
validation labels, test labels, validation checkpoint selection, or automatic
resume is used for training. Existing experimental artifacts remain separate.

## Model, data and supervision

Base: `Qwen/Qwen3.5-9B`, immutable revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
The complete `Qwen3_5ForConditionalGeneration` checkpoint is retained, including
frozen vision weights. Inputs are text only. Configuration/context/cache settings
are checked against its nested text configuration. All model/tokenizer loading
is cache-only; no remote code, CPU/disk offload or custom kernels are introduced.

Training requires the complete original 477-record train split with SHA256
`ad37cd30d1ff4b9f1ef2579b25e64093b202c40da11e8c412e13386f1e5d332e`.
`fine_tuning_data.prepare_training_data()` supplies the unchanged zero-shot v2
system/question messages. Each gold group's first alias is a representative
dataset label, preserving order, Unicode and numeric spelling; aliases are not
concatenated. Targets use `json.dumps(labels, ensure_ascii=False)`, including `[]`.

Both native full-conversation and generation-prefix tokenization explicitly set
`enable_thinking=False`. Exact token-prefix agreement is required. Prefix and
padding labels are -100; JSON answer, template end-of-turn and trailing newline
remain supervised. No manual token construction, shifting, packing, silent
truncation, answer dropping or alias changes occur.

The CPU preflight measures **every** training conversation, records input and
supervised token counts, feature/message/template hashes, special IDs, failures
and all overflow indices. A failed report blocks training. Training repeats the
full native preflight before GPU runtime initialization or experiment creation.
The preflight-only command writes a fresh `preflight.json`, including failed
measurements, source hashes and dataset SHA. A failed preflight exits nonzero.

## Fixed initial experiment

| Setting | Full training |
| --- | --- |
| Quantization | NF4, 4-bit, double quantization, BF16 computation |
| LoRA | r=16, alpha=32, dropout=0.05, bias none |
| Targets | All 32 language-decoder layers: full-attention q/k/v/o; linear-attention in_proj_qkv/z/b/a and out_proj; MLP gate/up/down |
| LR / epochs | 2e-4 / 3 |
| Micro batch / accumulation | 1 / 16; nominal effective batch 16 |
| Sequence limit | 4096, conditional on complete native preflight |
| Optimizer | adamw_torch; betas=(0.9,0.999), eps=1e-8, weight decay=0 |
| Scheduler / warmup | Linear; 3% of optimizer updates (ceil) |
| Gradient clipping | 1.0 |
| Checkpointing | Gradient checkpointing, use_reentrant=False; training caches disabled |
| Seed / order | 42; sequential original train order every epoch; workers=0 |
| Selection | Final epoch-3 adapter; no evaluation or best-checkpoint selection |

Targets are enumerated and validated before PEFT injection, then matched against
actual trainable parameters. Only anchored language-layer targets are accepted;
vision/base parameters must remain frozen. No unrestricted `all-linear` rule.
The pinned Transformers 5.5 API uses `warmup_steps=0.03` (ratio semantics), omits
removed `overwrite_output_dir`/`group_by_length`/`save_safetensors` fields, and selects
sequential sampling. Transformers 5.5 saves through PEFT's safetensors default;
final adapter saving also explicitly requests safe serialization. Fresh-directory
guards provide no-overwrite protection.

477 micro batches imply 30 optimizer updates/epoch, including a final 13-example
accumulation group, and 90 planned updates total; warmup is three updates.
Transformers 5.5 retains incomplete groups and scales using actual accumulation
or loss-token counts; this is not constant 16-example weighting. Actual optimizer
steps, finite-gradient checks, Trainer metrics/history and final epoch are logged.
Supervised tokens are not balanced by relation/object/query; long awards and the
relation-grouped training order remain experimental limitations.

Smoke selection uses training only: first example per relation, first empty
answer, first multi-answer example and longest **native-tokenized** conversation
(earliest index breaks ties), deduplicated and restored to original order.
It uses one epoch, accumulation four, no step truncation, all other primary
settings unchanged. It must complete backward passes and optimizer updates,
finite loss/gradients, a changed finite adapter state, save/reload equality and
peak CUDA allocation/reservation reporting. Smoke and full runs always load a
fresh base and initialize fresh adapters; neither resumes the other's output.

Saved artifacts: `metadata.json`, final `adapter/` (config and safetensors), and
epoch checkpoints in the configured fresh checkpoint directory. Status remains
incomplete on error/interruption; SIGKILL can leave `running`. Incomplete adapters
remain separately named. Final adapter publication requires successful reload.
Training metadata includes actual parameter dtype inventories: BF16 compute does
not mean every unquantized parameter is BF16. PEFT's k-bit preparation may upcast
embeddings/head and other unquantized parameters to FP32.

## Separate environment and upstream API basis

Use a **new** Python 3.11 environment outside HOME. Do not modify the older QLoRA
environment or `benchmark-modern`. Proposed pins: torch 2.8.0+cu128,
torchvision 0.23.0+cu128, Transformers 5.5.0, Accelerate 1.10.1,
bitsandbytes 0.48.1, PEFT 0.18.1, Hugging Face Hub 1.5.0.
`.[qlora-qwen35]` specifies package versions; install CUDA wheels from PyTorch's
cu128 index during a separately authorized environment-preparation step, then
install the project extra and run `python -m pip check`. No installation is
performed by the scripts. A CPU preflight needs the same native tokenizer API
but does not initialize CUDA or load model weights.

Proposed future environment preparation (not performed by this implementation):

```bash
python3.11 -m venv "$BENCH_SCRATCH_ROOT/venvs/qlora-qwen35"
export QLORA_PYTHON="$BENCH_SCRATCH_ROOT/venvs/qlora-qwen35/bin/python"
"$QLORA_PYTHON" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
"$QLORA_PYTHON" -m pip install -e '.[qlora-qwen35,evaluation,dev]'
"$QLORA_PYTHON" -m pip check
```

Use a fresh venv destination; do not execute the creation command over an existing
environment. GPU execution explicitly requires the cu128 build and CUDA 12.8.

Verified upstream API references:

- [Pinned model configuration](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json)
  and [native template](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/chat_template.jinja).
- [Transformers 5.5 architecture](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py),
  [TrainingArguments](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/training_args.py)
  and [Trainer accumulation](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/trainer.py).
- [PEFT 0.18.1 v5 compatibility fixes](https://github.com/huggingface/peft/releases/tag/v0.18.1)
  and [k-bit preparation](https://github.com/huggingface/peft/blob/v0.18.1/src/peft/utils/other.py).

These establish API intent, not successful training on Aristotle. Native prefix
alignment, exact optimizer behavior, hybrid-attention backward compatibility,
determinism, adapter reload/generation and A100 memory fit require real validation.
No additional FLA/causal-convolution kernels or implicit dependency upgrades.

## Aristotle commands (proposed; not executed)

From the repository root, set configurable paths. Example layout only:

```bash
export BENCH_SCRATCH_ROOT=/scratch/m/mbatsir/llm-kbc
export QLORA_PYTHON="$BENCH_SCRATCH_ROOT/venvs/qlora-qwen35/bin/python"
export QLORA_DATA_DIR="$PWD/data/lm_kbc_2026"
export HF_HOME="$BENCH_SCRATCH_ROOT/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export QLORA_OUTPUT_ROOT="$BENCH_SCRATCH_ROOT/results/qlora35"
export QLORA_CHECKPOINT_ROOT="$BENCH_SCRATCH_ROOT/checkpoints/qlora35"

# Each command uses a new run ID. Inspect each result before submitting the next.
bash scripts/slurm/qlora_qwen35.sbatch submit preflight native-v1
bash scripts/slurm/qlora_qwen35.sbatch submit smoke smoke-v1
bash scripts/slurm/qlora_qwen35.sbatch submit train full-v1
export QLORA_ADAPTER_DIR="$QLORA_OUTPUT_ROOT/train-full-v1/adapter"
bash scripts/slurm/qlora_qwen35.sbatch submit inference full-v1
```

Submit mode supplies explicit scratch Slurm log paths (SBATCH does not expand
shell variables). GPU modes request one ampere GPU, eight CPUs, 96 GB RAM and
05:55:00. CPU preflight requests no GPU; confirm CPU-only jobs are permitted on
the ampere partition or pass a site-approved partition when submitting manually
with equivalent explicit scratch log arguments. All cache/temp/output paths and
the environment must resolve outside HOME. Legacy conflicting cache overrides
are rejected. Scripts export offline mode; the complete pinned revision,
tokenizer/config assets and all weight shards must already be cached.

Direct CPU preflight, without Slurm:

```bash
HF_HUB_OFFLINE=1 "$QLORA_PYTHON" -m llm_kbc.qlora_train --profile qwen35 \
  --preflight-only --data-dir "$QLORA_DATA_DIR" --cache-dir "$HF_HUB_CACHE" \
  --output-dir "$QLORA_OUTPUT_ROOT/preflight-direct-v1"
```

Do not assume the 40 GB GPU fits: NF4 storage is only one part of training memory;
unquantized vision, FP32 embeddings/head, logits, activations, optimizer states
and adapter reload add substantial memory. The longest-target smoke is a gate.
Runtime within six hours is unmeasured; timeout does not authorize resume or a
silently shortened experiment. Retain failures/checkpoints; archive completed
adapters, metadata and environment package freeze outside purgeable scratch,
verifying checksums. No script deletes or moves existing artifacts.

## Matched evaluation

Primary inference uses a **fresh unquantized BF16 base + unmerged BF16 adapter**,
not the NF4 training instance. It preserves zero-shot v2 messages, no evidence,
native chat, thinking disabled, eager attention, seed 0, greedy decoding, one
beam/sequence, batch one, context 4096 and max_new_tokens 512. EOS and padding are
248044, explicitly checked against the base configuration; tokenizer EOS 248046
is not substituted. Actual base/adapter parameter dtypes and prompt token hashes
are logged. Only adapter parameters are cast to BF16 after loading; native base
parameter and buffer dtypes are preserved without a whole-model recast.
Full inference requires the frozen 475-query validation SHA256;
`--max-examples N` is an explicitly incomplete inference smoke condition.

The existing runner preserves raw responses, strict numeric-token normalization,
parse-failure-as-abstention-v1, complete prediction schema/coverage and failure
logs, no-overwrite checks and final publication. Score separately with the
unchanged official evaluator (5% numerical tolerance); never score against test
labels. Compare with the archived unadapted BF16 zero-shot baseline. A future
NF4 inference condition would require a matched unadapted NF4 control to separate
precision effects; it is not implemented here. The fixed 512-token answer budget
can truncate high-cardinality awards even when full training targets fit 4096.

After completed inference, evaluate separately (stdout only; no overwrite):

```bash
"$QLORA_PYTHON" -m llm_kbc.evaluation --benchmark lm-kbc-2026 --split val \
  --data-dir "$QLORA_DATA_DIR" \
  --predictions "$QLORA_OUTPUT_ROOT/inference-full-v1/predictions.jsonl"
```

Unit tests are CPU mocks and do not establish native/GPU execution success.
