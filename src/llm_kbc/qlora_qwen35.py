"""Opt-in Qwen 3.5 contracts and CPU preflight; no weights or CUDA at import."""

import hashlib
import json
import re
from collections import Counter
from importlib.metadata import PackageNotFoundError, version

from . import fine_tuning_data, fine_tuning_tokens, zero_shot
from .dataset_inspector import DatasetError

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TRAIN_SHA256 = "ad37cd30d1ff4b9f1ef2579b25e64093b202c40da11e8c412e13386f1e5d332e"
TRAIN_RECORDS = 477
EOS_ID = 248044
VERSIONS = {"torch": "2.8.0", "transformers": "5.5.0", "peft": "0.18.1",
            "accelerate": "1.10.1", "bitsandbytes": "0.48.1"}
CHAT_KWARGS = {"enable_thinking": False}
PROJECTIONS = {
    "full_attention": ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
    "linear_attention": ("linear_attn", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")),
}
MLP = ("gate_proj", "up_proj", "down_proj")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def check_versions(*, gpu=True):
    """Candidates are pinned, but import/backward compatibility remains an HPC gate."""
    expected = VERSIONS if gpu else {"transformers": VERSIONS["transformers"]}
    for package, pin in expected.items():
        try:
            actual = version(package)
        except PackageNotFoundError as error:
            raise DatasetError(f"Missing Qwen 3.5 dependency: {package}=={pin}") from error
        if actual.split("+")[0] != pin:
            raise DatasetError(f"Qwen 3.5 profile requires {package}=={pin}; found {actual}")


def text_config(config):
    if getattr(config, "model_type", None) != "qwen3_5" or getattr(config, "_commit_hash", None) != REVISION:
        raise DatasetError("Qwen 3.5 architecture/revision differs from the pinned profile")
    text = config.get_text_config()
    if text.max_position_embeddings < 4096:
        raise DatasetError("Qwen 3.5 text context is smaller than the experiment limit")
    return text


def load_tokenizer(cache_dir):
    check_versions(gpu=False)
    try:
        from transformers import AutoConfig, AutoTokenizer
    except (ImportError, OSError) as error:
        raise DatasetError("Native Qwen 3.5 tokenizer dependencies are unavailable") from error
    kwargs = {"revision": REVISION, "cache_dir": str(cache_dir) if cache_dir else None,
              "local_files_only": True, "trust_remote_code": False}
    text_config(AutoConfig.from_pretrained(MODEL, **kwargs))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **kwargs)
    if "enable_thinking" not in tokenizer.get_chat_template():
        raise DatasetError("Native Qwen 3.5 thinking switch is absent")
    if tokenizer.pad_token_id != EOS_ID:
        raise DatasetError("Native Qwen 3.5 padding ID differs from archived 248044")
    return tokenizer


def preflight(examples, tokenizer, *, max_length=4096):
    """Visit every input even after overflow; never truncate, drop, or return partial features.

    The reusable tokenizer validates native token-prefix alignment and assistant-only
    labels. Overflow measurements are retained in a failed report, not training data.
    """
    features, rows, errors = [], [], []
    for index, example in enumerate(examples):
        try:
            # A measurement ceiling, not a model context or truncation setting.
            feature = fine_tuning_tokens.tokenize_training_data(
                [example], tokenizer, max_length=2**63 - 1, chat_template_kwargs=CHAT_KWARGS,
            )[0]
        except DatasetError as error:
            errors.append({"input_index": index, "error": str(error)})
            continue
        length = len(feature["input_ids"])
        supervised = sum(label != -100 for label in feature["labels"])
        rows.append({"input_index": index, "SubjectEntity": example["SubjectEntity"],
                     "Relation": example["Relation"], "sequence_tokens": length,
                     "supervised_tokens": supervised, "overflow": length > max_length,
                     "features_sha256": fingerprint(feature)})
        features.append(feature)
    report = {
        "policy": "qwen35-native-training-preflight-v1", "model": MODEL, "revision": REVISION,
        "max_length": max_length, "total_records": len(examples), "records": rows, "errors": errors,
        "overflow_indices": [row["input_index"] for row in rows if row["overflow"]],
        "chat_template_sha256": hashlib.sha256(tokenizer.get_chat_template().encode("utf-8")).hexdigest(),
        "chat_template_kwargs": CHAT_KWARGS.copy(), "messages_sha256": fingerprint(examples),
        "tokenizer_class": type(tokenizer).__name__,
        "special_token_ids": {key: getattr(tokenizer, key, None) for key in ("bos_token_id", "eos_token_id", "pad_token_id")},
        "features_sha256": fingerprint(features),
        "status": "failed" if errors or any(row["overflow"] for row in rows) or not rows else "complete",
    }
    return report, features


def smoke_indices(examples, features):
    """First per relation, first empty/multiple answer, and longest native sequence; original order."""
    if not examples or len(examples) != len(features):
        raise DatasetError("Smoke selection requires complete aligned native preflight features")
    selected, relations = set(), set()
    for index, example in enumerate(examples):
        if example["Relation"] not in relations:
            selected.add(index)
            relations.add(example["Relation"])
    if relations != set(zero_shot.QUESTIONS):
        raise DatasetError("Smoke training cohort must cover all six relations")
    for predicate in (lambda answers: not answers, lambda answers: len(answers) > 1):
        eligible = [index for index, row in enumerate(examples) if predicate(json.loads(row["messages"][-1]["content"]))]
        if not eligible:
            raise DatasetError("Smoke requires empty and multi-answer training examples")
        selected.add(eligible[0])
    selected.add(max(range(len(features)), key=lambda index: (len(features[index]["input_ids"]), -index)))
    return sorted(selected)


def module_inventory(model):
    """Require the entire pinned hybrid language projection inventory before injection."""
    text = text_config(model.config)
    types = text.layer_types
    if len(types) != text.num_hidden_layers or set(types) != set(PROJECTIONS):
        raise DatasetError("Unexpected hybrid decoder layer configuration")
    expected = []
    for index, kind in enumerate(types):
        branch, projections = PROJECTIONS[kind]
        prefix = f"model.language_model.layers.{index}."
        expected.extend(prefix + branch + "." + suffix for suffix in projections)
        expected.extend(prefix + "mlp." + suffix for suffix in MLP)
    modules = dict(model.named_modules())
    for name in expected:
        module = modules.get(name)
        if module is None or not hasattr(module, "in_features") or not hasattr(module, "out_features"):
            raise DatasetError(f"Missing or non-linear language LoRA target: {name}")
    # Full anchored names prevent PEFT's suffix matching from reaching vision modules.
    return sorted(expected)


def target_regex(inventory):
    return "^(?:" + "|".join(re.escape(name) for name in inventory) + ")$"


def validate_adapter_targets(config):
    targets = config.get("target_modules")
    if not isinstance(targets, str) or config.get("bias") != "none" or config.get("modules_to_save"):
        raise DatasetError("Qwen 3.5 requires anchored language-only LoRA targets, bias none, no modules_to_save")
    # Exact expected architecture, reconstructed independently of adapter declarations.
    names = []
    for index in range(32):
        branch, projections = PROJECTIONS["full_attention" if (index + 1) % 4 == 0 else "linear_attention"]
        prefix = f"model.language_model.layers.{index}."
        names.extend(prefix + branch + "." + suffix for suffix in projections)
        names.extend(prefix + "mlp." + suffix for suffix in MLP)
    if targets != target_regex(sorted(names)):
        raise DatasetError("Adapter target inventory differs from the pinned Qwen 3.5 decoder")


def validate_trainable(model, inventory):
    matched, trainable = set(), []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if ".lora_" not in name or ".visual." in name:
            raise DatasetError(f"Unexpected trainable base/vision parameter: {name}")
        stem = name.split(".lora_", 1)[0].removeprefix("base_model.model.")
        if stem not in inventory:
            raise DatasetError(f"Unexpected trainable adapter target: {stem}")
        matched.add(stem)
        trainable.append(name)
    if matched != set(inventory):
        raise DatasetError("Injected LoRA inventory does not equal the verified language target inventory")
    return trainable


def dtype_inventory(model):
    counts = {"base": Counter(), "adapter": Counter()}
    for name, parameter in model.named_parameters():
        counts["adapter" if ".lora_" in name else "base"][str(parameter.dtype)] += parameter.numel()
    return {kind: dict(sorted(values.items())) for kind, values in counts.items()}


def training_callback(tf, torch, record):
    """Fail on non-finite loss/gradients and record actual optimizer updates."""
    class Checks(tf.TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not gradients or any(not torch.isfinite(grad).all().item() for grad in gradients):
                raise DatasetError("Missing or non-finite adapter gradients")
            record["verified_gradient_steps"] = record.get("verified_gradient_steps", 0) + 1

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                import math
                if not math.isfinite(logs["loss"]):
                    raise DatasetError("Non-finite training loss")
    return Checks()


def verify_adapter_update_and_reload(model, peft, torch, before, directory):
    after = {key: value.detach().cpu().clone() for key, value in peft.get_peft_model_state_dict(model).items()}
    if set(before) != set(after) or not any(not torch.equal(before[key], value) for key, value in after.items()):
        raise DatasetError("Training produced no verified adapter update")
    if any(not torch.isfinite(value).all().item() for value in after.values()):
        raise DatasetError("Non-finite trained adapter tensors")
    model.load_adapter(str(directory), adapter_name="reload_check", is_trainable=False,
                       autocast_adapter_dtype=False, local_files_only=True)
    try:
        reloaded = peft.get_peft_model_state_dict(model, adapter_name="reload_check")
        if set(reloaded) != set(after) or any(not torch.equal(after[key], value.detach().cpu())
                                            for key, value in reloaded.items()):
            raise DatasetError("Saved adapter did not reload exactly")
    finally:
        model.delete_adapter("reload_check")
        model.set_adapter("default")


def prepared_dataset(data_dir):
    """Production profile pins the entire original train split; pure helpers accept fixtures."""
    from pathlib import Path
    path = Path(data_dir) / "train.jsonl"
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != TRAIN_SHA256:
        raise DatasetError("Qwen 3.5 production training SHA256 mismatch")
    examples = fine_tuning_data.prepare_training_data(data_dir)
    if len(examples) != TRAIN_RECORDS:
        raise DatasetError("Qwen 3.5 production training requires exactly 477 records")
    return examples
