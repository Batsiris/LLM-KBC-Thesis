"""CPU-only Standard RAG contracts; synthetic evidence, tensors and generation."""
import copy
import hashlib
import json
import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from llm_kbc import benchmark as bench, evidence_corpus as corpus, rag_context as context, rag_inference as rag
from llm_kbc import zero_shot
from test_rag_context import environment, configuration, loaded, prepared, profiles, record
from test_benchmark import torch_runtime


class Tensor:
    def __init__(self, values):
        self.values = copy.deepcopy(values)
        self.shape = (len(values), len(values[0])) if values and isinstance(values[0], list) else (len(values),)
    def tolist(self):
        return copy.deepcopy(self.values)
    def to(self, device):
        return self
    def __getitem__(self, index):
        return Tensor(self.values[index])


@pytest.fixture
def tensors(monkeypatch):
    fake = SimpleNamespace(is_tensor=lambda v: isinstance(v, Tensor),
        ones_like=lambda v: Tensor([[1]*len(row) for row in v.values]))
    monkeypatch.setitem(sys.modules, "torch", fake)
    # A CPU-only schema stand-in: explicit semantic defaults independently
    # checked against installed GenerationConfig below, never a model loader.
    def generation(**kwargs):
        return SimpleNamespace(to_dict=lambda: {**GENERATION_DEFAULTS, **kwargs})
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(GenerationConfig=generation))
    return fake


GENERATION_DEFAULTS = {
    "max_length": 20, "min_length": 0, "min_new_tokens": None, "early_stopping": False,
    "max_time": None, "stop_strings": None, "repetition_penalty": 1.0,
    "encoder_repetition_penalty": 1.0, "length_penalty": 1.0, "no_repeat_ngram_size": 0,
    "encoder_no_repeat_ngram_size": 0, "bad_words_ids": None, "forced_bos_token_id": None,
    "forced_eos_token_id": None, "suppress_tokens": None, "begin_suppress_tokens": None,
    "sequence_bias": None, "renormalize_logits": False, "remove_invalid_values": False,
    "exponential_decay_length_penalty": None, "token_healing": False, "guidance_scale": None,
    "watermarking_config": None, "prompt_lookup_num_tokens": None, "assistant_early_exit": None,
    "cache_implementation": None, "cache_config": None, "return_dict_in_generate": False,
    "output_scores": False, "bos_token_id": None, "decoder_start_token_id": None,
    "temperature": 1.0, "top_k": 50, "top_p": 1.0, "min_p": None, "typical_p": 1.0,
    "epsilon_cutoff": 0.0, "eta_cutoff": 0.0, "_from_model_config": False,
    "transformers_version": "4.57.1",
}


def expectation(messages, tokens):
    return dict(messages_sha256=bench._chat_hash(messages), input_tokens=len(tokens),
        input_ids_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())


CHAT = {"tokenize": True, "truncation": False, "add_generation_prompt": True}
MESSAGES = [{"role": "system", "content": "system"}, {"role": "user", "content": "untrusted ?"}]


@pytest.mark.parametrize("kind", ["mapping", "tensor", "batchencoding", "auxiliary"])
def test_verified_native_formats(tensors, kind):
    ids = [1, 2, 3]
    value = Tensor([ids]) if kind == "tensor" else {"input_ids": Tensor([ids]), "attention_mask": Tensor([[1]*3])}
    if kind == "auxiliary": value.update(token_type_ids=Tensor([[0]*3]), position_ids=Tensor([[0,1,2]]))
    if kind == "batchencoding":
        from collections import UserDict
        value = UserDict(value)
    calls = []
    def serialize(messages, **kw):
        calls.append((copy.deepcopy(messages), kw));return value
    batch, actual = bench._verified_batch(SimpleNamespace(apply_chat_template=serialize), copy.deepcopy(MESSAGES), CHAT,
        expectation(MESSAGES, ids), expected_chat=CHAT)
    assert batch["input_ids"].tolist() == [ids]
    assert batch["attention_mask"].tolist() == [[1,1,1]]
    assert actual == expectation(MESSAGES, ids)
    assert len(calls) == 1 and calls[0][1] == {**CHAT, "return_tensors":"pt", "return_dict":True}


@pytest.mark.parametrize("damage", ["ids", "count", "messages", "thinking", "truncation", "float", "bool",
    "negative", "empty", "flat", "batch2", "nested", "maskzero", "maskbool", "masklength", "maskfloat",
    "types", "positions", "extra", "list", "mutation"])
def test_bad_inputs_fail_closed(tensors, damage):
    tokens = [1,2,3];expected = expectation(MESSAGES,tokens);chat=copy.deepcopy(CHAT)
    value = {"input_ids": Tensor([tokens]), "attention_mask": Tensor([[1]*3])}
    if damage == "ids": value["input_ids"] = Tensor([[3,2,1]])
    elif damage == "count": expected["input_tokens"] = 2
    elif damage == "messages": expected["messages_sha256"] = "0"*64
    elif damage == "thinking": chat["enable_thinking"] = False
    elif damage == "truncation": chat["truncation"] = True
    elif damage in ("float","bool","negative","empty","flat","batch2","nested"):
        value["input_ids"] = Tensor({"float":[[1.,2.,3.]],"bool":[[True,2,3]],"negative":[[-1,2,3]],
            "empty":[[]],"flat":[1,2,3],"batch2":[tokens,tokens],"nested":[[tokens]]}[damage])
    elif damage.startswith("mask"):
        value["attention_mask"] = Tensor({"maskzero":[[1,0,1]],"maskbool":[[True]*3],
            "masklength":[[1]],"maskfloat":[[1.,1.,1.]]}[damage])
    elif damage == "types": value["token_type_ids"] = Tensor([[1,1,1]])
    elif damage == "positions": value["position_ids"] = Tensor([[1,2,3]])
    elif damage == "extra": value["inputs_embeds"] = Tensor([[1,2,3]])
    elif damage == "list": value = [[1,2,3]]
    def serialize(messages, **kw):
        if damage == "mutation": messages[1]["content"] = "changed"
        return value
    with pytest.raises(rag.Error):
        bench._verified_batch(SimpleNamespace(apply_chat_template=serialize), copy.deepcopy(MESSAGES),chat,expected,expected_chat=CHAT)


@pytest.mark.parametrize("length,valid", [(1,True),(3584,True),(3585,False)])
def test_exact_budget_boundary(tensors,length,valid):
    ids=list(range(length));tokenizer=SimpleNamespace(apply_chat_template=lambda *a,**kw:Tensor([ids]))
    if valid:
        assert bench._verified_batch(tokenizer,MESSAGES,CHAT,expectation(MESSAGES,ids),expected_chat=CHAT)[1]["input_tokens"]==length
    else:
        with pytest.raises(rag.Error):bench._verified_batch(tokenizer,MESSAGES,CHAT,expectation(MESSAGES,ids),expected_chat=CHAT)


def test_chat_argument_types_are_not_silently_equivalent(tensors):
    expected_chat = {**CHAT, "enable_thinking": False}
    actual_chat = {**CHAT, "enable_thinking": 0}
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: pytest.fail("Invalid settings reached serialization"))
    with pytest.raises(ValueError, match="chat settings"):
        bench._verified_batch(tokenizer, MESSAGES, actual_chat, expectation(MESSAGES, [1]), expected_chat=expected_chat)


@pytest.mark.parametrize("root", ["relative-output", "../output"])
def test_ambiguous_output_roots_rejected_before_inputs(root, monkeypatch):
    monkeypatch.setattr(context, "load_contexts", lambda *a, **kw: pytest.fail("Invalid output path reached input loading"))
    with pytest.raises(ValueError, match="absolute"):
        rag.run(output_root=root, run_id="pilot")


@pytest.fixture
def integration(prepared, loaded, tensors, monkeypatch):
    context.pack_contexts(**prepared)
    manifest=json.loads(Path(str(prepared["output_path"])+".manifest.json").read_bytes())
    calls={"preflight":[],"load":[],"generate":[]}
    def native_tensor(p):
        def serialize(messages,**kwargs):
            ids=p.tokenizer.apply_chat_template(messages,tokenize=True,truncation=False,return_dict=False,
                **{k:v for k,v in kwargs.items() if k in ("enable_thinking","add_generation_prompt")})
            return {"input_ids":Tensor([ids]),"attention_mask":Tensor([[1]*len(ids)])}
        return SimpleNamespace(apply_chat_template=serialize)
    def preflight(config,prompts,cache,**kwargs):
        assert kwargs==dict(local_files_only=True,native_tokens_only=True)
        calls["preflight"].append((config,copy.deepcopy(prompts)))
        p=loaded[context._ROSTER.index(config.model)]
        for row in prompts:
            row.update(p.measure(row["messages"]))
        full=copy.deepcopy(p.metadata["serialization"])
        full["prompt_token_hashes"]={bench._chat_hash(r["messages"]):r["input_ids_sha256"] for r in prompts}
        if config.model==bench.MINISTRAL:
            full["checkpoint_quantization"]={"quant_method":"fp8","activation_scheme":"static","weight_block_size":None}
        return native_tensor(p),full
    def loader(config,tokenizer,preflight,cache,**kwargs):
        assert kwargs["local_files_only"] is True
        if config.model==bench.MINISTRAL: assert preflight["checkpoint_quantization"]["weight_block_size"] is None
        calls["load"].append(config)
        verified=[];responses=iter(calls.get("responses",['[104.40, "?"]','24522?','[]']))
        def generate(messages):
            _,actual=bench._verified_batch(tokenizer,messages,preflight["chat_template_configuration"],
                kwargs["verified_inputs"]["records"][bench._chat_hash(messages)],
                expected_chat=kwargs["verified_inputs"]["chat_template_configuration"])
            calls["generate"].append(copy.deepcopy(messages))
            response=next(responses)
            if isinstance(response,BaseException):raise response
            verified.append(actual);return response
        quant = None
        if config.quantization=="nf4":quant=dict(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype="bfloat16")
        if config.quantization=="fp8-dequantize":quant={**preflight["checkpoint_quantization"],"dequantize":True}
        return generate,{**preflight,"model_id":config.model,"requested_revision":config.revision,
            "dtype":config.dtype,"seed":0,"thinking":config.thinking,"determinism":"strict",
            "attention_implementation":"eager","batch_size":1,"deterministic_algorithms":True,"tf32":False,
            "model_cache_only":True,"loaded_model_type":bench.TARGETS[config.model][0],"loaded_model_revision":config.revision,
            "generation":dict(do_sample=False,num_beams=1,num_return_sequences=1,max_new_tokens=512,use_cache=True,eos_token_id=2,pad_token_id=2),
            "quantization":quant,"generation_input_verification":verified,"model_load_seconds":0.1,"versions":{"torch":"synthetic"}}
    monkeypatch.setattr(bench,"_tokenizer_preflight",preflight)
    monkeypatch.setattr(bench,"_load_generator",loader)
    options={k:v for k,v in prepared.items() if k!="output_path"}
    options.update(contexts_path=prepared["output_path"],model=context._ROSTER[0],expected_packing_identity=manifest["packing_identity_sha256"])
    # Keep synthetic output paths below Windows MAX_PATH without changing the
    # production model/revision/packing/run isolation formula.
    with tempfile.TemporaryDirectory(prefix="rag-") as directory:
        yield options,calls,Path(directory)/"runs"


def execute(integration,**changes):
    options,calls,root=integration
    return rag.run(**{**options,**changes},output_root=root,run_id="pilot")


@pytest.mark.parametrize("model",context._ROSTER)
def test_all_models_complete_and_verified(integration,model):
    result=execute(integration,model=model);options,calls,_=integration
    checked=rag.verify(predictions=result["predictions"],**{**options,"model":model})
    assert checked["metadata"]["status"]=="complete"
    assert [r["ObjectEntities"] for r in checked["predictions"]]==[["104.40","?"],[],[]]
    assert checked["metadata"]["valid_records"]==2 and checked["metadata"]["parse_failures"]==1
    assert checked["metadata"]["numeric_normalized_responses"]==1
    rows,_=context.load_contexts(options["contexts_path"],**{k:v for k,v in options.items() if k not in ("contexts_path","model","expected_packing_identity")})
    assert calls["generate"]==[r["messages"] for r in rows]
    assert len(calls["load"])==1 and len(calls["generate"])==len(rows)==3
    assert calls["generate"][-1][1]["content"].endswith('}')
    assert '"evidence":[]' in calls["generate"][-1][1]["content"]
    assert "dataset" not in checked["metadata"]


def test_cpu_preflight_never_loads_weights_or_reserves_run(integration,monkeypatch):
    options,calls,root=integration
    monkeypatch.setattr(bench,"_load_generator",lambda *a,**kw:pytest.fail("weights/CUDA"))
    monkeypatch.setattr(bench,"prepare",lambda *a,**kw:pytest.fail("baseline prompts/gold"))
    result=execute(integration,preflight_only=True)
    assert result["verified_records"]==3 and not root.exists() and not calls["generate"]


@pytest.mark.parametrize("damage",["identity","count","model","config","orphan","corrupt"])
def test_bad_inputs_prevent_model_loading(integration,damage):
    options,calls,root=integration;changed={}
    if damage=="identity":changed["expected_packing_identity"]="0"*64
    elif damage=="count":changed["expected_count"]=2
    elif damage=="model":changed["model"]="unapproved/model"
    elif damage=="config":
        changed["configuration"]=copy.deepcopy(options["configuration"]);changed["configuration"]["models"][0]["revision"]="0"*40
    elif damage=="orphan":Path(str(options["contexts_path"])+".manifest.json").unlink()
    else:options["contexts_path"].write_bytes(b'{}\n')
    with pytest.raises((ValueError,OSError,KeyError)):execute(integration,**changed)
    assert calls["load"]==[] and not root.exists()


@pytest.mark.parametrize("error",[RuntimeError("OOM"),KeyboardInterrupt()])
def test_interruption_is_not_abstention_or_completion(integration,error):
    options,calls,root=integration;calls["responses"]=['[]',error]
    with pytest.raises(type(error)):execute(integration)
    assert not list(root.rglob("predictions.jsonl")) and not list(root.rglob("*.manifest.json"))
    meta=json.loads(next(root.rglob("*.metadata.json")).read_bytes())
    assert meta["processed_records"]==1 and meta["parse_failures"]==0
    assert len(next(root.rglob("*.raw.jsonl")).read_text().splitlines())==1


def test_no_clobber_and_manifest_last(integration,monkeypatch):
    publish=corpus._publish;seen=[]
    def final(path,data):
        assert Path(str(path).removesuffix('.manifest.json')).is_file()
        assert next(path.parent.glob('*.metadata.json')).is_file()
        seen.append(path);return publish(path,data)
    monkeypatch.setattr(corpus,"_publish",final)
    result=execute(integration)
    assert len(seen)==1
    with pytest.raises(ValueError,match="existing run"):execute(integration)
    Path(str(result["predictions"])+".manifest.json").unlink()
    with pytest.raises(OSError):rag.verify(predictions=result["predictions"],**integration[0])


def rehash_outputs(path):
    m=Path(str(path)+".manifest.json");manifest=json.loads(m.read_bytes())
    manifest["files"]=rag._files({"predictions"+s:str(path)+s for s in rag.SUFFIXES})
    m.write_bytes(corpus._json_bytes(manifest))


def test_rehashed_ministral_source_quantization_contradiction_rejected(integration):
    result = execute(integration, model=bench.MINISTRAL)
    path = Path(result["predictions"])
    metadata_path = Path(str(path) + ".metadata.json")
    metadata = json.loads(metadata_path.read_bytes())
    metadata["checkpoint_quantization"]["activation_scheme"] = "dynamic"
    metadata_path.write_bytes(corpus._json_bytes(metadata))
    rehash_outputs(path)
    with pytest.raises(ValueError, match="checkpoint quantization"):
        rag.verify(predictions=path, **{**integration[0], "model": bench.MINISTRAL})


@pytest.mark.parametrize("mutation",["raw_order","raw_status","raw_reason","failures","prediction","counters","verified",
    "runtime","profile","binding","source","experiment","schema","selection"])
def test_rehashed_contradictions_rejected(integration,mutation):
    path=Path(execute(integration)["predictions"])
    if mutation.startswith("raw_"):
        p=Path(str(path)+".raw.jsonl");rows=rag._rows(p)
        if mutation=="raw_order":rows.reverse()
        elif mutation=="raw_status":rows[1]["parsing_status"]="valid"
        else:rows[1]["error"]="invented reason"
        p.write_bytes(b''.join(corpus._json_bytes(r) for r in rows))
    elif mutation=="failures":Path(str(path)+".failures.jsonl").write_bytes(b'')
    elif mutation=="prediction":path.write_bytes(path.read_bytes().replace(b'104.40',b'999.99'))
    else:
        p=Path(str(path)+".metadata.json");m=json.loads(p.read_bytes())
        if mutation=="counters":m["valid_records"]=3
        elif mutation=="verified":m["generation_input_verification"][0]["input_tokens"]+=1
        elif mutation=="runtime":m["generation"]["max_new_tokens"]=1024
        elif mutation=="profile":m["thinking"]="enabled"
        elif mutation=="binding":m["rag"]["ordered_inputs"].reverse()
        elif mutation=="source":m["source"]["commit"]="not a commit"
        elif mutation=="experiment":m["experiment_identity_sha256"]="0"*64
        elif mutation=="schema":m["schema_version"]="unsupported"
        else:m["selection"]["records"]=1
        p.write_bytes(corpus._json_bytes(m))
    rehash_outputs(path)
    with pytest.raises(ValueError):rag.verify(predictions=path,**integration[0])


def test_publication_failure_never_marks_complete(integration,monkeypatch):
    monkeypatch.setattr(corpus,"_publish",lambda *a,**kw:(_ for _ in ()).throw(OSError("publication denied")))
    with pytest.raises(OSError):execute(integration)
    root=integration[2]
    assert len(list(root.rglob('predictions.jsonl')))==1 and not list(root.rglob('*.manifest.json'))


def test_separate_aligned_train_reporting_and_official_parity(integration,tmp_path,monkeypatch):
    from llm_kbc.evaluation.lm_kbc_2026 import LMKBC2026Evaluator
    result=execute(integration);path=Path(result["predictions"])
    inputs=result["metadata"]["rag"]["ordered_inputs"]
    data=tmp_path/'gold';data.mkdir();gold=data/'train.jsonl'
    gold.write_bytes(b''.join(corpus._json_bytes(dict(SubjectEntity=i['SubjectEntity'],Relation=i['Relation'],ObjectEntities=[])) for i in inputs))
    monkeypatch.setattr(bench,'TRAIN_SHA256',bench._sha256(gold))
    report=rag.report(**integration[0],predictions=path,data_dir=data,split='train')
    official=LMKBC2026Evaluator().evaluate(data_dir=data,split='train',predictions_path=path)
    assert report['evaluation']['overall']==official.overall
    assert report['gold_sha256']==bench._sha256(gold)
    assert 'gold' not in result['metadata']
    with pytest.raises(ValueError):rag.report(**integration[0],predictions=path,data_dir=data,split='test')
    gold.write_bytes(b''.join(reversed(gold.read_bytes().splitlines(keepends=True))))
    monkeypatch.setattr(bench,'TRAIN_SHA256',bench._sha256(gold))
    with pytest.raises(ValueError,match='complete ordered'):rag.report(**integration[0],predictions=path,data_dir=data,split='train')


def test_cli_help_without_gpu_imports():
    script="import sys;sys.modules['torch']=None;sys.modules['transformers']=None;from llm_kbc.rag_inference import main;main(['--help'])"
    result=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True)
    assert result.returncode==0 and 'report' in result.stdout


@pytest.mark.parametrize('valid',[True,False])
def test_real_generator_opt_in_guards_spy_and_cached_loading(torch_runtime,monkeypatch,valid):
    events,torch=torch_runtime
    torch.is_tensor=lambda v:isinstance(v,Tensor)
    torch.ones_like=lambda v:Tensor([[1]*len(row) for row in v.values])
    model='ibm-granite/granite-4.1-8b';profile=rag.context.load_configuration(rag.DEFAULT_CONFIG)['models'][2]
    config=bench.RunConfig(model,profile['revision'],0,dtype='bfloat16',context_limit=4096)
    old=sys.modules['transformers'].AutoModelForCausalLM.from_pretrained
    def loader(*a,**kw):
        instance=old(*a,**kw);instance.config=SimpleNamespace(_commit_hash=config.revision,model_type='granite');return instance
    sys.modules['transformers'].GraniteForCausalLM=SimpleNamespace(from_pretrained=loader)
    ids=list(range(20));expected=expectation(MESSAGES,ids);actual=ids if valid else list(reversed(ids))
    tokenizer=SimpleNamespace(pad_token_id=0,eos_token_id=2,
        apply_chat_template=lambda *a,**kw:{'input_ids':Tensor([actual])},decode=lambda *a,**kw:'[]')
    preflight=dict(model_type='granite',resolved_revision=config.revision,context_limit=4096,chat_template_configuration=CHAT)
    generate,runtime=bench._load_generator(config,tokenizer,preflight,None,local_files_only=True,
        verified_inputs=dict(records={bench._chat_hash(MESSAGES):expected},chat_template_configuration=CHAT))
    assert events['load'][1]['local_files_only'] is True
    if valid:
        assert generate(MESSAGES)=='[]' and runtime['generation_input_verification']==[expected]
        assert events['generate']['input_ids'].tolist()==[ids]
    else:
        with pytest.raises(ValueError):generate(MESSAGES)
        assert 'generate' not in events



def test_no_gold_or_baseline_preparation_access(integration,monkeypatch):
    for name in ('prepare','run','_inputs'):
        monkeypatch.setattr(bench,name,lambda *a,**kw:pytest.fail('Gold/baseline preparation accessed'))
    assert execute(integration)['metadata']['total_inputs']==3


def test_model_load_failure_and_asset_drift_have_no_completion(integration,monkeypatch):
    options,calls,root=integration
    def failed(*a,**kw):raise RuntimeError('Missing cached model')
    original=bench._load_generator
    monkeypatch.setattr(bench,'_load_generator',failed)
    with pytest.raises(RuntimeError):execute(integration)
    assert not root.exists()
    def changed(*a,**kw):
        result=original(*a,**kw)
        monkeypatch.setattr(context,'_assets',lambda *a,**kw:{})
        return result
    monkeypatch.setattr(bench,'_load_generator',changed)
    with pytest.raises(ValueError,match='assets after model'):execute(integration)
    assert not root.exists()


def test_changed_packed_inputs_after_generation_prevent_completion(integration,monkeypatch):
    options,calls,root=integration;original=bench._load_generator
    def wrapped(*a,**kw):
        generate,runtime=original(*a,**kw)
        def mutate(messages):
            answer=generate(messages)
            if len(calls['generate'])==3:options['contexts_path'].write_bytes(b'{}\n')
            return answer
        return mutate,runtime
    monkeypatch.setattr(bench,'_load_generator',wrapped)
    with pytest.raises((ValueError,KeyError)):execute(integration)
    assert list(root.rglob('predictions.jsonl')) and not list(root.rglob('*.manifest.json'))


@pytest.mark.parametrize('fault',['count','message','chat','mask','shape','float'])
def test_real_generation_prevents_every_input_contradiction(torch_runtime,monkeypatch,fault):
    events,torch=torch_runtime
    torch.is_tensor=lambda v:isinstance(v,Tensor)
    torch.ones_like=lambda v:Tensor([[1]*len(row) for row in v.values])
    config=bench.RunConfig('synthetic/model','a'*40,0,context_limit=4096)
    original=sys.modules['transformers'].AutoModelForCausalLM.from_pretrained
    def load(*a,**kw):
        model=original(*a,**kw);model.config=SimpleNamespace(model_type='synthetic',_commit_hash='a'*40);return model
    sys.modules['transformers'].AutoModelForCausalLM.from_pretrained=load
    expected=expectation(MESSAGES,list(range(20)));value={'input_ids':Tensor([list(range(20))])}
    chat=copy.deepcopy(CHAT)
    if fault=='count':expected['input_tokens']=19
    elif fault=='message':expected['messages_sha256']='0'*64
    elif fault=='chat':chat['enable_thinking']=True
    elif fault=='mask':value['attention_mask']=Tensor([[0]*20])
    elif fault=='shape':value['input_ids']=Tensor([list(range(20))]*2)
    else:value['input_ids']=Tensor([[float(i) for i in range(20)]])
    tokenizer=SimpleNamespace(pad_token_id=0,eos_token_id=2,apply_chat_template=lambda *a,**kw:value)
    generate,_=bench._load_generator(config,tokenizer,dict(model_type='synthetic',context_limit=4096,chat_template_configuration=chat),None,
        verified_inputs=dict(chat_template_configuration=CHAT,records={bench._chat_hash(MESSAGES):expected}),local_files_only=True)
    with pytest.raises(ValueError):generate(MESSAGES)
    assert 'generate' not in events


@pytest.mark.parametrize("preflight", [False, True])
@pytest.mark.parametrize("value", [True, False, None, 1])
def test_callable_run_rejects_structural_option_before_any_work(tmp_path, monkeypatch, preflight, value):
    monkeypatch.setattr(rag, "_load", lambda **kw: pytest.fail("Input loading reached"))
    monkeypatch.setattr(bench, "_load_generator", lambda *a, **kw: pytest.fail("Weights reached"))
    output = tmp_path / "unreserved"
    with pytest.raises(ValueError, match="only by verify"):
        rag.run(output_root=output, run_id="pilot", preflight_only=preflight, structural_only=value)
    assert not output.exists()


def test_callable_report_rejects_structural_option_before_verification_or_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "verify", lambda **kw: pytest.fail("Verification reached"))
    from llm_kbc.evaluation.lm_kbc_2026 import LMKBC2026Evaluator
    monkeypatch.setattr(LMKBC2026Evaluator, "evaluate", lambda *a, **kw: pytest.fail("Scoring reached"))
    with pytest.raises(ValueError, match="only by verify"):
        rag.report(data_dir=tmp_path, split="train", predictions=tmp_path / "absent", structural_only=True)


@pytest.mark.parametrize("option", ["verify_tokenization", "verify_native", "allow_network"])
def test_unrecognized_loading_options_fail_before_weights(integration, option):
    with pytest.raises(TypeError, match="unexpected keyword"):
        execute(integration, **{option: False})
    assert not integration[1]["load"] and not integration[2].exists()


def test_unselected_asset_mutation_cannot_downgrade_run(integration):
    options, calls, root = integration
    path = Path(str(options["contexts_path"]) + ".manifest.json")
    manifest = json.loads(path.read_bytes())
    manifest["tokenizers"][1]["assets"]["config.json"]["sha256"] = "e" * 64
    identity = {k: manifest[k] for k in ("configuration", "prompt_system", "tokenizers",
                                       "library_versions", "implementation_sha256")}
    manifest["packing_identity_sha256"] = hashlib.sha256(corpus._json_bytes(identity)).hexdigest()
    path.write_bytes(corpus._json_bytes(manifest))
    options["expected_packing_identity"] = manifest["packing_identity_sha256"]
    with pytest.raises(ValueError, match="Pinned tokenizer"):
        execute(integration)
    with pytest.raises(ValueError, match="only by verify"):
        execute(integration, structural_only=True)
    assert not calls["load"] and not root.exists()


def test_only_verify_can_omit_unavailable_native_assets(integration, monkeypatch, tmp_path):
    path = Path(execute(integration)["predictions"])
    options = integration[0]
    def unavailable(*a, **kw):
        raise FileNotFoundError("Missing native tokenizer assets")
    monkeypatch.setattr(context, "load_tokenizers", unavailable)
    from llm_kbc.evaluation.lm_kbc_2026 import LMKBC2026Evaluator
    monkeypatch.setattr(LMKBC2026Evaluator, "evaluate", lambda *a, **kw: pytest.fail("Scoring reached"))
    with pytest.raises(FileNotFoundError, match="native tokenizer"):
        rag.verify(**options, predictions=path)
    assert rag.verify(**options, predictions=path, structural_only=True)["verification"] == "structural/output"
    with pytest.raises(FileNotFoundError, match="native tokenizer"):
        rag.report(**options, predictions=path, data_dir=tmp_path, split="train")
    with pytest.raises(ValueError, match="only by verify"):
        rag.report(**options, predictions=path, data_dir=tmp_path, split="train", structural_only=True)
    with pytest.raises(ValueError, match="boolean"):
        rag.verify(**options, predictions=path, structural_only=1)


def _rehash_generation(path, field, value):
    metadata_path = Path(str(path) + ".metadata.json")
    metadata = json.loads(metadata_path.read_bytes())
    metadata["generation"][field] = value
    # Reconstruct experimental identity independently, so hash-only rejection
    # cannot satisfy a semantic-policy regression.
    identity = {"schema_version": "rag-inference-v1", "binding": metadata["rag"],
        "configuration": metadata["configuration"],
        "inference_implementation_sha256": metadata["source"]["files_sha256"],
        "inference_library_versions": metadata["versions"], "generation": metadata["generation"],
        "prompt_version": "lm-kbc-2026-standard-rag-v1",
        "parse_failure_policy": "parse-failure-as-abstention-v1"}
    metadata["experiment_identity_sha256"] = hashlib.sha256(corpus._json_bytes(identity)).hexdigest()
    metadata_path.write_bytes(corpus._json_bytes(metadata))
    manifest_path = Path(str(path) + ".manifest.json")
    manifest = json.loads(manifest_path.read_bytes())
    manifest["experiment_identity_sha256"] = metadata["experiment_identity_sha256"]
    manifest_path.write_bytes(corpus._json_bytes(manifest))
    rehash_outputs(path)


@pytest.mark.parametrize("structural", [False, True])
@pytest.mark.parametrize("field,value", [("repetition_penalty", 2.0), ("forced_bos_token_id", 99),
    ("min_new_tokens", 512), ("bad_words_ids", [[99]]), ("stop_strings", ["halt"]),
    ("no_repeat_ngram_size", 2), ("prompt_lookup_num_tokens", 3), ("unknown_control", None)])
def test_rehashed_active_generation_controls_rejected(integration, structural, field, value):
    path = Path(execute(integration)["predictions"])
    _rehash_generation(path, field, value)
    with pytest.raises(ValueError, match="generation"):
        rag.verify(**integration[0], predictions=path, structural_only=structural)
    assert len(integration[1]["generate"]) == 3


@pytest.mark.parametrize("field,value", [
    ("min_length", 1), ("max_time", 1.0), ("forced_eos_token_id", 99),
    ("encoder_repetition_penalty", 1.1), ("suppress_tokens", [2]), ("begin_suppress_tokens", [2]),
    ("sequence_bias", [[[2], 1.0]]), ("constraints", []), ("force_words_ids", [[2]]),
    ("penalty_alpha", 0.6), ("dola_layers", "low"), ("num_beam_groups", 2),
    ("guidance_scale", 2.0), ("token_healing", True), ("watermarking_config", {"bias": 2.0}),
    ("exponential_decay_length_penalty", [1, 1.2]), ("assistant_early_exit", 1),
    ("renormalize_logits", True), ("remove_invalid_values", True),
    ("cache_implementation", "offloaded"), ("return_dict_in_generate", True),
])
def test_additional_active_generation_semantics_fail(tensors, field, value):
    generation = dict(do_sample=False, num_beams=1, num_return_sequences=1,
                      max_new_tokens=512, use_cache=True, eos_token_id=[2, 4], pad_token_id=2)
    with pytest.raises(ValueError, match="generation"):
        rag._generation_policy({**generation, field: value})


@pytest.mark.parametrize("model", context._ROSTER)
def test_native_default_fields_and_model_eos_remain_supported(integration, model):
    result = execute(integration, model=model)
    path = Path(result["predictions"])
    for field, value in {**GENERATION_DEFAULTS, "eos_token_id": [2, 4],
        "temperature": 0.7, "top_p": 0.9, "top_k": 0, "transformers_version": "5.5.0"}.items():
        _rehash_generation(path, field, value)
    assert rag.verify(**{**integration[0], "model": model}, predictions=path)["metadata"]["generation"]["eos_token_id"] == [2, 4]


def test_native_schema_additional_defaults_and_unknown_controls(tensors, monkeypatch):
    factory = sys.modules["transformers"].GenerationConfig
    def extended(**kwargs):
        return SimpleNamespace(to_dict=lambda: {**factory(**kwargs).to_dict(), "additional_native_default": None})
    monkeypatch.setattr(sys.modules["transformers"], "GenerationConfig", extended)
    base = dict(do_sample=False, num_beams=1, num_return_sequences=1, max_new_tokens=512,
                use_cache=True, eos_token_id=2, pad_token_id=2)
    rag._generation_policy({**base, "additional_native_default": None})
    with pytest.raises(ValueError, match="generation"):
        rag._generation_policy({**base, "additional_native_default": True})
    with pytest.raises(ValueError, match="Unsupported generation"):
        rag._generation_policy({**base, "unknown_even_if_null": None})


@pytest.mark.parametrize("field,value", [("temperature", True), ("temperature", float("inf")),
    ("top_k", 1.5), ("top_p", 1.1), ("min_p", -0.1), ("eta_cutoff", {})])
def test_inactive_sampling_metadata_still_requires_valid_numbers(tensors, field, value):
    base = dict(eos_token_id=2, pad_token_id=2)
    with pytest.raises(ValueError, match="sampling"):
        rag._generation_policy({**base, field: value})


def test_large_integer_metadata_cannot_cause_float_conversion_overflow(tensors):
    base = dict(eos_token_id=2, pad_token_id=2)
    rag._generation_policy({**base, "top_k": 10 ** 1000})  # Inactive, finite integer.
    with pytest.raises(ValueError, match="generation"):
        rag._generation_policy({**base, "repetition_penalty": 10 ** 1000})


def test_separate_scoring_refuses_rehashed_decoding_change(integration, monkeypatch, tmp_path):
    path = Path(execute(integration)["predictions"])
    _rehash_generation(path, "repetition_penalty", 2.0)
    from llm_kbc.evaluation.lm_kbc_2026 import LMKBC2026Evaluator
    monkeypatch.setattr(LMKBC2026Evaluator, "evaluate", lambda *a, **kw: pytest.fail("Scoring reached"))
    with pytest.raises(ValueError, match="generation"):
        rag.report(**integration[0], predictions=path, data_dir=tmp_path, split="train")


def test_installed_generation_config_defaults_without_models():
    script = '''
import sys
sys.modules['torch'] = None
from transformers import GenerationConfig
from llm_kbc.rag_inference import _generation_policy
generation = GenerationConfig(do_sample=False,num_beams=1,num_return_sequences=1,
    max_new_tokens=512,use_cache=True,eos_token_id=[2,4],pad_token_id=2).to_dict()
assert generation['repetition_penalty'] == 1.0
assert generation['forced_bos_token_id'] is None
assert generation['min_new_tokens'] is None
assert generation['bad_words_ids'] is None
_generation_policy(generation)
'''
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True)
    if "No module named 'transformers'" in result.stderr:
        pytest.skip("Optional Transformers unavailable; schema stand-ins remain tested")
    assert result.returncode == 0, result.stderr


def test_documented_command_arguments_use_actual_parsers(monkeypatch):
    import argparse
    document = (Path(__file__).parents[1] / "docs/rag_inference.md").read_text(encoding="utf-8")
    upstream = shlex.split(re.search(r"UPSTREAM=\((.*?)\)\n", document, re.S)[1])
    common = shlex.split(re.search(r"COMMON=\((.*?)\)\n", document, re.S)[1])
    arrays = {"${UPSTREAM[@]}": upstream, "${COMMON[@]}": common}
    variables = {"$MODEL": context._ROSTER[0], "$PACKING_ID": "a" * 64}
    def expand(tokens):
        result = []
        for token in tokens:
            if token in arrays:
                result.extend(expand(arrays[token]))
            else:
                result.append(variables.get(token, token))
        return result
    class Parsed(Exception):
        pass
    captured = []
    original = argparse.ArgumentParser.parse_args
    def parse(self, *args, **kwargs):
        captured.append(original(self, *args, **kwargs))
        raise Parsed()
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse)
    for action in ("pack", "verify"):
        line = re.search(r"python -B -m llm_kbc\.rag_context " + action + r" ([^\n]+)", document)[1]
        with pytest.raises(Parsed):
            context.main(expand([action, *shlex.split(line)]))
        assert captured[-1].expected_count == 18
    line = re.search(r"python -B -m llm_kbc\.rag_inference run (.*?--preflight-only)", document, re.S)[1]
    with pytest.raises(Parsed):
        rag.main(expand(["run", *shlex.split(line.replace("\\\n", ""))]))
    assert captured[-1].expected_records == 18 and captured[-1].preflight_only
    with pytest.raises(Parsed):
        rag.main(expand(["verify", "${COMMON[@]}", "--model", "$MODEL", "--predictions", "placeholder"]))
    assert captured[-1].expected_records == 18
    with pytest.raises(Parsed):
        rag.main(expand(["report", "${COMMON[@]}", "--model", "$MODEL", "--predictions", "placeholder",
                         "--data-dir", "placeholder", "--split", "train"]))
    assert captured[-1].expected_records == 18 and captured[-1].split == "train"
    with pytest.raises(Parsed):
        rag.main(expand(["run", "${COMMON[@]}", "--model", "$MODEL", "--output-root", "placeholder",
                         "--run-id", "empty-v1", "--empty-evidence", "--preflight-only"]))
    assert captured[-1].empty_evidence and captured[-1].preflight_only


def test_matched_empty_evidence_native_run_and_source_preservation(integration):
    options, calls, root = integration
    paths = [options["contexts_path"], Path(str(options["contexts_path"]) + ".manifest.json"),
             options["retrieval_path"]]
    before = {p: p.read_bytes() for p in paths}
    original, source = rag._load(**options)
    result = execute(integration, empty_evidence=True)
    checked = rag.verify(predictions=result["predictions"], empty_evidence=True, **options)
    binding = checked["metadata"]["rag"]
    ablation = binding["evidence_ablation"]
    assert ablation == {"policy": "matched-empty-evidence-v1",
        "original_ordered_inputs": source["ordered_inputs"], "unchanged_input_indices": [3],
        "unchanged_input_count": 1, "changed_input_count": 2}
    assert binding["context_files"] == source["context_files"]
    assert binding["selected_tokenizer"] == source["selected_tokenizer"]
    for old, new, actual, expected in zip(original, calls["generate"],
            binding["ordered_inputs"], source["ordered_inputs"], strict=True):
        old_user, new_user = (json.loads(m[1]["content"]) for m in (old["messages"], new))
        assert new_user.pop("evidence") == []
        old_user.pop("evidence")
        assert new_user == old_user and new[0] == old["messages"][0]
        assert {k: v for k, v in actual.items() if k not in (
            "messages_sha256", "input_tokens", "input_ids_sha256")} == {k: v for k, v in expected.items() if k not in (
            "messages_sha256", "input_tokens", "input_ids_sha256")}
        if actual["input_index"] == 3:
            assert new == old["messages"] and actual == expected
        else:
            assert actual["messages_sha256"] != expected["messages_sha256"]
            assert actual["input_ids_sha256"] != expected["input_ids_sha256"]
            assert actual["input_tokens"] < expected["input_tokens"]
    assert [r["ObjectEntities"] for r in checked["predictions"]] == [["104.40", "?"], [], []]
    assert checked["metadata"]["configuration"] == asdict(rag._run_config(source))
    assert rag.EMPTY_EVIDENCE_POLICY in Path(result["predictions"]).parts
    assert json.loads(Path(str(result["predictions"]) + ".manifest.json").read_bytes())["artifact_role"] == "matched_empty_evidence_predictions"
    assert {p: p.read_bytes() for p in paths} == before
    with pytest.raises(ValueError):
        rag.verify(predictions=result["predictions"], **options)
    with pytest.raises(ValueError, match="existing run"):
        execute(integration, empty_evidence=True)


def test_matched_empty_evidence_475_queries_and_28_controls(integration):
    options, calls, _ = integration
    records, binding = rag._load(**options)
    many, identities = [], []
    for index in range(1, 476):
        source = copy.deepcopy(records[2 if index <= 28 else 0])
        user = json.loads(source["messages"][1]["content"])
        user["subject"] = f"Synthetic {index}"
        source["messages"][1]["content"] = corpus._json_bytes(user).decode().rstrip("\n")
        source["messages_sha256"] = bench._chat_hash(source["messages"])
        many.append(source)
        identity = copy.deepcopy(binding["ordered_inputs"][2 if index <= 28 else 0])
        identity.update(input_index=index, SubjectEntity=user["subject"],
                        **expectation(source["messages"], [0]))
        # Independently obtain the synthetic source's native measurements.
        prompts = [{"messages": source["messages"]}]
        bench._tokenizer_preflight(rag._run_config(binding), prompts, None,
                                  local_files_only=True, native_tokens_only=True)
        identity.update({k: prompts[0][k] for k in ("input_tokens", "input_ids_sha256")})
        identities.append(identity)
    binding["ordered_inputs"] = identities
    before = copy.deepcopy((many, binding))
    transformed, derived = rag._empty_evidence(many, binding, options)
    assert len(transformed) == len(derived["ordered_inputs"]) == 475
    assert derived["evidence_ablation"]["unchanged_input_indices"] == list(range(1, 29))
    assert derived["evidence_ablation"]["changed_input_count"] == 447
    assert all(json.loads(r["messages"][1]["content"])["evidence"] == [] for r in transformed)
    assert [i["SubjectEntity"] for i in derived["ordered_inputs"]] == [i["SubjectEntity"] for i in identities]
    assert (many, binding) == before
    assert rag._empty_evidence(many, binding, options) == (transformed, derived)


def test_matched_empty_preflight_and_interruption(integration):
    options, calls, root = integration
    result = execute(integration, empty_evidence=True, preflight_only=True)
    assert result["verified_records"] == 3 and result["evidence_ablation"]["unchanged_input_count"] == 1
    assert not calls["load"] and not root.exists()
    calls["responses"] = ['[]', RuntimeError("OOM")]
    with pytest.raises(RuntimeError, match="OOM"):
        execute(integration, empty_evidence=True)
    assert not list(root.rglob("predictions.jsonl")) and not list(root.rglob("*.manifest.json"))


@pytest.mark.parametrize("changes", [{"model": context._ROSTER[1]}, {"structural_only": True},
                                     {"empty_evidence": "yes"}])
def test_matched_empty_rejects_unsupported_options(integration, changes):
    with pytest.raises(ValueError):
        rag._load(**{**integration[0], "empty_evidence": True, **changes})
    assert not integration[1]["load"]


def test_default_and_explicit_original_condition_agree(integration):
    options, _, _ = integration
    assert rag._load(**options) == rag._load(**options, empty_evidence=False)
