"""CPU contracts/mocks only: no Qwen assets, GPU, actual backward passes or weights."""

import copy
import hashlib
import json
import re
import sys
import tomllib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_kbc import fine_tuning_data, fine_tuning_tokens, qlora_inference, qlora_qwen35 as profile, qlora_train
from llm_kbc import zero_shot
from llm_kbc.dataset_inspector import DatasetError
from test_qlora_train import Tokenizer, runtime  # Reuse the legacy CPU boundary stand-ins.
from test_slurm import bash, shell_run, shell_path


class NativeTokenizer(Tokenizer):
    pad_token_id = 248044
    eos_token_id = 248046

    def __init__(self):
        self.calls = []

    def get_chat_template(self):
        return "native fixture enable_thinking"

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        assert kwargs["enable_thinking"] is False
        assert kwargs["truncation"] is False and kwargs["padding"] is False
        self.calls.append((copy.deepcopy(messages), add_generation_prompt, kwargs.copy()))
        # Independent fake header includes an empty thinking block; target + EOT + LF.
        prefix = [1, 2, 20, 21]
        ids = prefix if add_generation_prompt else prefix + [ord(c) for c in messages[-1]["content"]] + [248044, 10]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


@pytest.fixture
def examples(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    rows = [{"SubjectEntity": "Subject " + str(i), "Relation": relation,
             "ObjectEntities": [] if i == 0 else [["104.400", "unused"], ["Éva"]]}
            for i, relation in enumerate(zero_shot.QUESTIONS)]
    rows += [{"SubjectEntity": "Longest", "Relation": "awardWonBy", "ObjectEntities": [["x" * 80]]}]
    (data / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return fine_tuning_data.prepare_training_data(data)


def test_native_masking_thinking_disabled_and_target_preserved(examples):
    tokenizer = NativeTokenizer()
    before = copy.deepcopy(examples)
    report, features = profile.preflight(examples, tokenizer)
    assert report["status"] == "complete" and len(report["records"]) == len(examples)
    assert examples == before
    for row, feature in zip(examples, features):
        assert feature["labels"] == [-100] * 4 + [ord(c) for c in row["messages"][-1]["content"]] + [248044, 10]
        assert feature["attention_mask"] == [1] * len(feature["labels"])
    assert len(tokenizer.calls) == 2 * len(examples)
    assert all(call[2]["enable_thinking"] is False for call in tokenizer.calls)
    assert report == profile.preflight(examples, NativeTokenizer())[0]
    assert report["records"][1]["features_sha256"] == profile.fingerprint(features[1])
    assert examples[1]["messages"][-1]["content"] == '["104.400", "Éva"]'
    assert examples[0]["messages"][-1]["content"] == "[]"


def test_preflight_measures_all_overflows_without_dropping_or_truncating(examples):
    report, features = profile.preflight(examples, NativeTokenizer(), max_length=10)
    assert report["status"] == "failed"
    assert len(features) == len(examples) == len(report["records"])
    assert report["overflow_indices"] == list(range(1, len(examples)))
    assert report["records"][-1]["sequence_tokens"] > 80


def test_prefix_mismatch_blocks_training_and_does_not_skip_other_measurements(examples):
    class Bad(NativeTokenizer):
        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            result = super().apply_chat_template(messages, add_generation_prompt=add_generation_prompt, **kwargs)
            if add_generation_prompt:
                result["input_ids"][0] = 999
            return result
    report, features = profile.preflight(examples, Bad())
    assert report["status"] == "failed" and len(report["errors"]) == len(examples) and not features


@pytest.mark.parametrize("kwargs", [{"truncation": True}, {"add_generation_prompt": False}, {"enable_thinking": 0}, []])
def test_only_explicit_boolean_template_option_is_accepted(examples, kwargs):
    with pytest.raises(DatasetError):
        fine_tuning_tokens.tokenize_training_data(examples, NativeTokenizer(), max_length=4096,
                                                 chat_template_kwargs=kwargs)


def test_smoke_is_training_only_complete_deterministic_and_original_order(examples):
    _, features = profile.preflight(examples, NativeTokenizer())
    indices = profile.smoke_indices(examples, features)
    assert indices == list(range(7))
    assert indices == profile.smoke_indices(examples, features)
    assert set(examples[i]["Relation"] for i in indices) == set(zero_shot.QUESTIONS)
    assert examples[indices[-1]]["SubjectEntity"] == "Longest"
    # Equal lengths choose the first input, independently of set/hash ordering.
    tied = [{"input_ids": [1]} for _ in features]
    assert profile.smoke_indices(examples, tied) == list(range(6))
    with pytest.raises(DatasetError):
        profile.smoke_indices(examples[:1], features[:1])


def hybrid_model():
    layers = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(32)]
    text = SimpleNamespace(layer_types=layers, num_hidden_layers=32, max_position_embeddings=262144, use_cache=True)
    config = SimpleNamespace(model_type="qwen3_5", _commit_hash=profile.REVISION, get_text_config=lambda: text)
    names = []
    for i, kind in enumerate(layers):
        prefix = f"model.language_model.layers.{i}."
        branch, suffixes = profile.PROJECTIONS[kind]
        names += [prefix + branch + "." + suffix for suffix in suffixes]
        names += [prefix + "mlp." + suffix for suffix in profile.MLP]
    modules = [(name, SimpleNamespace(in_features=4, out_features=4)) for name in names]
    modules.append(("model.visual.blocks.0.attn.qkv", SimpleNamespace(in_features=4, out_features=4)))
    return SimpleNamespace(config=config, named_modules=lambda: modules), sorted(names)


def test_hybrid_language_targets_are_complete_and_do_not_reach_vision():
    model, expected = hybrid_model()
    actual = profile.module_inventory(model)
    assert actual == expected and len(actual) == 248
    regex = profile.target_regex(actual)
    assert all(re.fullmatch(regex, name) for name in expected)
    assert not re.fullmatch(regex, "model.visual.blocks.0.attn.qkv")
    profile.validate_adapter_targets({"target_modules": regex, "bias": "none"})
    parameters = [("base_model.model." + name + ".lora_A.default.weight", SimpleNamespace(requires_grad=True))
                  for name in expected]
    parameters.append(("base_model.model.model.visual.weight", SimpleNamespace(requires_grad=False)))
    model.named_parameters = lambda: parameters
    assert len(profile.validate_trainable(model, actual)) == 248
    parameters[-1][1].requires_grad = True
    with pytest.raises(DatasetError, match="base/vision"):
        profile.validate_trainable(model, actual)


def test_missing_targets_and_unintended_adapters_rejected():
    model, expected = hybrid_model()
    model.named_modules = lambda: []
    with pytest.raises(DatasetError, match="Missing"):
        profile.module_inventory(model)
    for config in ({"target_modules": "all-linear", "bias": "none"},
                   {"target_modules": ["q_proj"], "bias": "none"},
                   {"target_modules": profile.target_regex(expected), "bias": "all"},
                   {"target_modules": profile.target_regex(expected), "bias": "none", "modules_to_save": ["lm_head"]}):
        with pytest.raises(DatasetError):
            profile.validate_adapter_targets(config)
    model.named_parameters = lambda: []
    with pytest.raises(DatasetError, match="inventory"):
        profile.validate_trainable(model, expected)


@pytest.mark.parametrize("field,value", [("model_type", "qwen2"), ("_commit_hash", "a" * 40)])
def test_nested_model_configuration_is_pinned(field, value):
    model, _ = hybrid_model()
    setattr(model.config, field, value)
    with pytest.raises(DatasetError):
        profile.text_config(model.config)


def test_candidate_environment_is_separate_and_versions_fail_closed(monkeypatch):
    groups = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert "peft==0.18.1" in groups["qlora-qwen35"]
    assert "peft==0.17.1" in groups["fine-tuning"]
    assert "transformers==5.5.0" in groups["qlora-qwen35"]
    monkeypatch.setattr(profile, "version", lambda name: profile.VERSIONS[name] + ("+cu128" if name == "torch" else ""))
    profile.check_versions()
    monkeypatch.setattr(profile, "version", lambda name: "4.57.1")
    with pytest.raises(DatasetError, match="requires"):
        profile.check_versions()


def test_modern_runtime_requires_candidate_cuda_build(monkeypatch, runtime):
    fake, _, _ = runtime
    for name in ("torch", "transformers", "peft"):
        monkeypatch.setitem(sys.modules, name, getattr(fake, name))
    for name in ("accelerate", "bitsandbytes"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setattr(qlora_train, "version", lambda name: profile.VERSIONS[name] + ("+cu128" if name == "torch" else ""))
    fake.torch.version.cuda = "12.8"
    assert fake.check_runtime("qwen35").torch is fake.torch
    fake.torch.version.cuda = "12.6"
    with pytest.raises(qlora_train.TrainingError, match="CUDA 12.8"):
        fake.check_runtime("qwen35")


def test_full_preflight_is_cpu_only_and_refuses_overwrites(examples, tmp_path, monkeypatch):
    monkeypatch.setattr(profile, "TRAIN_SHA256", qlora_train._sha256(tmp_path / "data" / "train.jsonl"))
    monkeypatch.setattr(profile, "TRAIN_RECORDS", len(examples))
    monkeypatch.setattr(profile, "load_tokenizer", lambda _: NativeTokenizer())
    monkeypatch.setattr(qlora_train, "_load_runtime", lambda *args: pytest.fail("GPU dependencies initialized"))
    out = tmp_path / "preflight"
    args = ["--profile", "qwen35", "--preflight-only", "--data-dir", str(tmp_path / "data"), "--output-dir", str(out)]
    assert qlora_train.main(args) == 0
    report = json.loads((out / "preflight.json").read_text())
    assert report["total_records"] == 7 and report["status"] == "complete"
    with pytest.raises(SystemExit):
        qlora_train.main(args)
    assert not (out / "adapter").exists()


def test_production_hash_mismatch_before_tokenizer_gpu_and_directories(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text("synthetic", encoding="utf-8")
    monkeypatch.setattr(profile, "load_tokenizer", lambda _: pytest.fail("Tokenizer initialized"))
    out = tmp_path / "out"
    with pytest.raises(DatasetError, match="SHA256"):
        qlora_train.run_training(data, out, profile="qwen35", config=qlora_train.TrainingConfig(max_length=4096))
    assert not out.exists()


def test_modern_training_wiring_and_legacy_defaults(examples, tmp_path, monkeypatch, runtime):
    fake, model, events = runtime
    hybrid, inventory = hybrid_model()
    model.config = hybrid.config
    model.named_modules = hybrid.named_modules
    model.generation_config = SimpleNamespace(use_cache=True)
    class Parameter:
        requires_grad = True
        dtype = "float32"
        def numel(self):
            return 1
    model.named_parameters = lambda: [("base_model.model." + name + ".lora_A.default.weight", Parameter()) for name in inventory]
    fake.transformers.Qwen3_5ForConditionalGeneration = fake.transformers.AutoModelForCausalLM
    fake.transformers.TrainerCallback = object
    original_args = fake.transformers.TrainingArguments
    def modern_arguments(**kwargs):
        assert not set(kwargs) & {"overwrite_output_dir", "group_by_length", "warmup_ratio", "save_safetensors"}
        return original_args(**kwargs)
    fake.transformers.TrainingArguments = modern_arguments
    fake.torch.cuda.reset_peak_memory_stats = lambda: None
    fake.torch.cuda.max_memory_allocated = lambda: 123
    fake.torch.cuda.max_memory_reserved = lambda: 456
    fake.peft.get_peft_model_state_dict = lambda _: {}
    monkeypatch.setattr(qlora_train, "_load_runtime", lambda *args: fake)
    monkeypatch.setattr(profile, "TRAIN_SHA256", qlora_train._sha256(tmp_path / "data" / "train.jsonl"))
    monkeypatch.setattr(profile, "TRAIN_RECORDS", len(examples))
    monkeypatch.setattr(profile, "load_tokenizer", lambda _: NativeTokenizer())
    reloads = []
    monkeypatch.setattr(profile, "verify_adapter_update_and_reload", lambda *args: reloads.append(args))
    old_train = fake.transformers.Trainer.train
    def simulated_train(self, **kwargs):
        result = old_train(self, **kwargs)
        self.state.global_step = 2  # Seven records / accumulation four, one smoke epoch.
        # The real callback's gradient checks are independently exercised below.
        callback = self.options["callbacks"][0]
        fake.torch.isfinite = lambda _: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True))
        model.parameters = lambda: [SimpleNamespace(requires_grad=True, grad=object())]
        callback.on_pre_optimizer_step(None, self.state, None, model=model)
        callback.on_pre_optimizer_step(None, self.state, None, model=model)
        return result
    monkeypatch.setattr(fake.transformers.Trainer, "train", simulated_train)
    config = qlora_train.TrainingConfig(max_length=4096, epochs=1, gradient_accumulation_steps=4)
    record = qlora_train.run_training(tmp_path / "data", tmp_path / "smoke", profile="qwen35", smoke=True, config=config)
    assert record["status"] == "complete" and record["model_revision"] == profile.REVISION
    assert record["optimizer_updates"]["actual"] == record["optimizer_updates"]["planned"] == 2
    assert record["optimizer_updates"]["final_accumulation_micro_batches"] == 3
    args = events["trainer"].options["args"].to_dict()
    assert args["warmup_steps"] == 0.03 and args["train_sampling_strategy"] == "sequential"
    assert not set(args) & {"overwrite_output_dir", "group_by_length", "warmup_ratio", "save_safetensors"}
    assert args["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert events["load_model"][1]["local_files_only"]
    assert events["load_model"][0] == (profile.MODEL,)
    assert not model.config.use_cache and not model.config.get_text_config().use_cache
    assert not model.generation_config.use_cache
    assert record["adapter_updated_and_reloaded"] and len(reloads) == 1
    assert record["peak_gpu_allocated_bytes"] == 123
    assert qlora_train.TrainingConfig().max_length == 2048
    assert events["resume"] is False
    # Full primary plan: 30 optimizer steps/epoch, remainder 13, 90 total; 3 warmup steps.
    import math
    assert math.ceil(477 / 16) * 3 == 90 and 477 % 16 == 13 and math.ceil(90 * 0.03) == 3


def test_gradient_and_loss_checks_fail_closed():
    tf = SimpleNamespace(TrainerCallback=object)
    torch = SimpleNamespace(isfinite=lambda _: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: False)))
    callback = profile.training_callback(tf, torch, {})
    model = SimpleNamespace(parameters=lambda: [SimpleNamespace(requires_grad=True, grad=object())])
    with pytest.raises(DatasetError, match="gradients"):
        callback.on_pre_optimizer_step(None, None, None, model=model)
    with pytest.raises(DatasetError, match="loss"):
        callback.on_log(None, None, None, logs={"loss": float("nan")})


def test_qwen35_adapter_validation_is_distinct_from_legacy(tmp_path):
    _, inventory = hybrid_model()
    config = {"base_model_name_or_path": profile.MODEL, "revision": profile.REVISION,
              "peft_type": "LORA", "task_type": "CAUSAL_LM", "bias": "none",
              "target_modules": profile.target_regex(inventory)}
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    (tmp_path / "adapter_model.safetensors").write_bytes(b"mock adapter")
    actual = qlora_inference._read_adapter(tmp_path, profile="qwen35")
    assert actual["dtype"] == "bfloat16" and actual["merged"] is False
    with pytest.raises(zero_shot.InferenceError):
        qlora_inference._read_adapter(tmp_path)
    config["revision"] = "a" * 40
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    with pytest.raises(zero_shot.InferenceError):
        qlora_inference._read_adapter(tmp_path, profile="qwen35")


def test_qwen35_inference_reuses_strict_runner_and_does_not_read_gold(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    _, inventory = hybrid_model()
    config = {"base_model_name_or_path": profile.MODEL, "revision": profile.REVISION,
              "peft_type": "LORA", "task_type": "CAUSAL_LM", "bias": "none",
              "target_modules": profile.target_regex(inventory)}
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    (adapter / "adapter_model.safetensors").write_bytes(b"mock adapter")
    dataset = tmp_path / "val.jsonl"
    dataset.write_text(json.dumps({"SubjectEntity": "Estonia", "Relation": "hasArea", "ObjectEntities": {"unused": "SECRET_GOLD"}}) + "\n")
    chats = []
    def load(directory, cache, max_new, messages):
        assert max_new == 512
        chats.extend(messages)
        return lambda _: "24522⟩", {"dtype": "bfloat16", "generation": {"eos_token_id": 248044, "pad_token_id": 248044}}
    monkeypatch.setattr(qlora_inference, "_load_qwen35_generator", load)
    out = tmp_path / "inference" / "predictions.jsonl"
    report = qlora_inference.run_inference(dataset, out, adapter_dir=adapter, profile="qwen35", max_examples=1)
    assert report["parse_failures"] == 1 and report["status"] == "complete"
    assert json.loads(out.read_text())["ObjectEntities"] == []
    assert json.loads(Path(str(out) + ".raw.jsonl").read_text())["response"] == "24522⟩"
    assert "SECRET_GOLD" not in json.dumps(chats)
    with pytest.raises(zero_shot.InferenceError, match="overwrite"):
        qlora_inference.run_inference(dataset, out, adapter_dir=adapter, profile="qwen35", max_examples=1)


def test_slurm_storage_and_modes_are_explicit():
    text = Path("scripts/slurm/qlora_qwen35.sbatch").read_text(encoding="utf-8")
    assert "preflight) gpu=()" in text and "gpu=(--gpus=1)" in text
    assert "HF_HUB_OFFLINE=1" in text and "--expected-train-sha256 " + profile.TRAIN_SHA256 in text
    assert "--time=05:55:00" in text and "--cpus-per-task=8" in text and "--mem=96G" in text
    assert "--cache-dir \"$HF_HUB_CACHE\"" in text and "--preflight-only" in text
    assert "--smoke" in text and "--adapter-dir" in text and "outside_home" in text


@pytest.mark.parametrize("mode", ["preflight", "smoke", "train", "inference"])
def test_submission_requests_gpu_only_for_gpu_modes(shell_run, mode):
    run, env, root = shell_run
    result = run("qlora_qwen35.sbatch", ("submit", mode, "v1"))
    assert result.returncode == 0, result.stderr
    args = (root / "args").read_text().splitlines()
    assert ("--gpus=1" in args) == (mode != "preflight")
    assert args[-2:] == [mode, "v1"]
    assert "--output=" + env["BENCH_SCRATCH_ROOT"] + "/logs/qlora/qlora-%j.out" in args


def test_new_script_bash_syntax(bash):
    import subprocess
    path = Path("scripts/slurm/qlora_qwen35.sbatch")
    assert b"\r" not in path.read_bytes()
    result = subprocess.run([bash, "--noprofile", "--norc", "-n", shell_path(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_adapter_updates_and_reload_are_required():
    class Tensor:
        def __init__(self, value):
            self.value = value
        def detach(self):
            return self
        def cpu(self):
            return self
        def clone(self):
            return Tensor(self.value)
    events = []
    model = SimpleNamespace(load_adapter=lambda *a, **k: events.append((a, k)),
                            delete_adapter=lambda name: events.append(name),
                            set_adapter=lambda name: events.append(name))
    state = {"lora": Tensor(2)}
    peft = SimpleNamespace(get_peft_model_state_dict=lambda *a, **k: state)
    torch = SimpleNamespace(equal=lambda a, b: a.value == b.value,
                            isfinite=lambda t: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True)))
    profile.verify_adapter_update_and_reload(model, peft, torch, {"lora": Tensor(1)}, Path("saved-adapter"))
    assert events[0][1] == {"adapter_name": "reload_check", "is_trainable": False,
                            "autocast_adapter_dtype": False, "local_files_only": True}
    assert events[-2:] == ["reload_check", "default"]
    with pytest.raises(DatasetError, match="no verified adapter update"):
        profile.verify_adapter_update_and_reload(model, peft, torch, state, Path("saved-adapter"))
    peft.get_peft_model_state_dict = lambda *a, **k: {"lora": Tensor(3 if k else 2)}
    with pytest.raises(DatasetError, match="reload exactly"):
        profile.verify_adapter_update_and_reload(model, peft, torch, {"lora": Tensor(1)}, Path("saved-adapter"))


@pytest.mark.parametrize("problem", [None, "eos", "quantized", "revision", "pad", "changed_prompt", "missing_adapter"])
def test_actual_modern_inference_loader_and_native_template_wiring(tmp_path, monkeypatch, runtime, problem):
    from llm_kbc import benchmark
    fake, _, events = runtime
    model, _ = hybrid_model()
    model.config.architectures = ["Qwen3_5ForConditionalGeneration"]
    model.generation_config = SimpleNamespace(eos_token_id=248046 if problem == "eos" else 248044)
    model.is_loaded_in_4bit = problem == "quantized"
    model.device = "cuda"
    if problem == "revision":
        model.config._commit_hash = "b" * 40
    class Parameter:
        dtype = "bf16"
        def __init__(self):
            self.data = self
        def to(self, **kwargs):
            events.setdefault("parameter_casts", []).append(kwargs)
            return self
        def numel(self):
            return 10
    model.named_parameters = lambda: [("base.weight", Parameter()), ("projection.lora_A.default.weight", Parameter())]
    model.to = lambda **kwargs: events.update(model_to=kwargs) or model
    model.requires_grad_ = lambda flag: events.update(requires_grad=flag)
    model.eval = lambda: events.update(eval=True)
    class Output:
        def __getitem__(self, index):
            assert index == (0, slice(3, None))
            return [11, 12]
    model.generate = lambda **kwargs: events.update(generation=kwargs["generation_config"].to_dict()) or Output()
    class Tokens(list):
        def tolist(self):
            return list(self)
    class Batch(dict):
        def to(self, device):
            assert device == "cuda"
            return self
    class InferenceTokenizer:
        pad_token_id = 248046 if problem == "pad" else 248044
        eos_token_id = 248046
        model_max_length = 262144
        def get_chat_template(self):
            return "native enable_thinking template"
        def apply_chat_template(self, messages, *, tokenize, **kwargs):
            assert kwargs["enable_thinking"] is False and kwargs["add_generation_prompt"] is True
            events.setdefault("chats", []).append(kwargs)
            if not tokenize:
                return "".join(message["content"] for message in messages)
            assert kwargs["truncation"] is False
            if kwargs.get("return_tensors") == "pt":
                return Batch(input_ids=[Tokens([1, 2, 4 if problem == "changed_prompt" else 3])])
            return [1, 2, 3]
        def decode(self, tokens, **kwargs):
            assert tokens == [11, 12]
            return '[104.400]'
    def load_model(*args, **kwargs):
        events["modern_load"] = (args, kwargs)
        return model
    fake.transformers.AutoConfig = SimpleNamespace(from_pretrained=lambda *args, **kwargs: model.config)
    fake.transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *args, **kwargs: InferenceTokenizer())
    fake.transformers.Qwen3_5ForConditionalGeneration = SimpleNamespace(from_pretrained=load_model)
    class Generation:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
        def to_dict(self):
            return self.kwargs
    fake.transformers.GenerationConfig = Generation
    fake.torch.manual_seed = lambda seed: events.update(inference_seed=seed)
    fake.torch.cuda.reset_peak_memory_stats = lambda: None
    fake.torch.cuda.max_memory_allocated = lambda: 123
    fake.torch.cuda.max_memory_reserved = lambda: 456
    fake.torch.cuda.synchronize = lambda: None
    fake.torch.inference_mode = nullcontext
    def attach(*args, **kwargs):
        import warnings
        if problem == "missing_adapter":
            warnings.warn("Found missing adapter keys: synthetic")
        events["attach"] = kwargs
        return model
    fake.peft.PeftModel = SimpleNamespace(from_pretrained=attach)
    monkeypatch.setitem(sys.modules, "transformers", fake.transformers)
    monkeypatch.setattr(qlora_train, "_load_runtime", lambda *args: fake)
    monkeypatch.setattr(qlora_inference, "version", lambda _: "synthetic")
    messages = [zero_shot.build_messages("Subject", "hasArea")]
    if problem in ("eos", "quantized", "revision", "pad", "missing_adapter"):
        with pytest.raises((zero_shot.InferenceError, DatasetError, benchmark.Error)):
            qlora_inference._load_qwen35_generator(tmp_path, None, 512, messages)
        assert "generation" not in events
        return
    generate, metadata = qlora_inference._load_qwen35_generator(tmp_path, None, 512, messages)
    if problem == "changed_prompt":
        with pytest.raises(zero_shot.InferenceError, match="tokens changed"):
            generate(messages[0])
        assert "generation" not in events
        return
    assert generate(messages[0]) == '[104.400]'
    assert events["modern_load"][0] == (profile.MODEL,)
    assert events["modern_load"][1]["local_files_only"] and "quantization_config" not in events["modern_load"][1]
    assert events["modern_load"][1]["torch_dtype"] == fake.torch.bfloat16
    assert events["generation"] == {"do_sample": False, "num_beams": 1, "num_return_sequences": 1,
        "max_new_tokens": 512, "use_cache": True, "eos_token_id": 248044, "pad_token_id": 248044}
    assert events["inference_seed"] == 0 and not events["requires_grad"] and events["eval"]
    assert "model_to" not in events  # Native base parameters and buffers are never recast.
    assert events["parameter_casts"] == [{"dtype": fake.torch.bfloat16}]
    assert metadata["parameter_dtypes"] == {"base": {"bf16": 10}, "adapter": {"bf16": 10}}
    assert metadata["peak_gpu_allocated_bytes"] == 123
    assert metadata["tokenizer_preflight"]["preflight_records"] == 1
