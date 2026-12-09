"""Mocked submission/compute-node wiring; never submits jobs or runs Python."""
import os
import subprocess
from pathlib import Path
import pytest
from test_slurm import bash, shell_run, shell_path


@pytest.fixture
def rag_shell(shell_run):
    run,env,root=shell_run
    stub = root/'commands'/'srun'
    text = stub.read_text(encoding='utf-8').replace('set -eu\n',
        'set -eu\nprintf "%s\\n" "$HF_HUB_OFFLINE" "$TRANSFORMERS_OFFLINE" >"$TEST_ARGS.offline"\n', 1)
    stub.write_text(text, encoding='utf-8', newline='\n')
    overrides={'SLURM_ARRAY_TASK_ID':'0','RAG_PACKING_ID':'a'*64,'RAG_EXPECTED_RECORDS':'18',
               'RAG_EMPTY_EVIDENCE':'0'}
    for key in ('CONTEXTS','RETRIEVAL','DISCOVERY'):
        p=root/(key.lower()+'.jsonl');p.write_bytes(b'{}\n');overrides['RAG_'+key]=shell_path(p)
    for key in ('ASSEMBLY','DISCOVERY_CACHE','ARTICLE_STORE','REVISION_CACHE'):
        p=root/key.lower();p.mkdir();overrides['RAG_'+key]=shell_path(p)
    def execute(args=('qwen','pilot'),extra=None):
        return run('rag_inference.sbatch',args,{**overrides,**(extra or {})})
    return execute,env,root


def test_syntax(bash):
    path=Path(__file__).parents[1]/'scripts/slurm/rag_inference.sbatch'
    assert b'\r' not in path.read_bytes()
    result=subprocess.run([bash,'--noprofile','--norc','-n',shell_path(path)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


@pytest.mark.parametrize('index,model',enumerate(['Qwen/Qwen3.5-9B','mistralai/Ministral-3-14B-Instruct-2512',
    'ibm-granite/granite-4.1-8b','google/gemma-4-31B-it']))
def test_array_mapping_and_frozen_arguments(rag_shell,index,model):
    run,env,root=rag_shell;result=run(('array','pilot'),{'SLURM_ARRAY_TASK_ID':str(index)})
    assert result.returncode==0,result.stderr
    args=(root/'args').read_text().splitlines()
    assert 'llm_kbc.rag_inference' in args and 'llm_kbc.benchmark' not in args
    assert args[args.index('--model')+1]==model
    assert args[args.index('--expected-records')+1]=='18'
    assert args[args.index('--expected-packing-identity')+1]=='a'*64
    assert args[args.index('--output-root')+1]==env['BENCH_SCRATCH_ROOT']+'/results/standard_rag'
    assert not any(flag in args for flag in ('--shots','--dataset','--thinking','--max-new-tokens'))
    assert (root/'args.offline').read_text().splitlines()==['1','1']


@pytest.mark.parametrize('model',['qwen','ministral','granite','gemma'])
def test_single_model_and_submission_log_paths(rag_shell,model):
    run,env,root=rag_shell
    result=run(('submit',model,'pilot'))
    assert result.returncode==0,result.stderr
    args=(root/'args').read_text().splitlines()
    assert '--array=0' in args
    assert '--output='+env['BENCH_SCRATCH_ROOT']+'/logs/slurm/rag-%A_%a.out' in args


def test_sequential_submission(rag_shell):
    run,env,root=rag_shell;result=run(('submit','array','pilot'))
    assert result.returncode==0,result.stderr
    assert '--array=0-3%1' in (root/'args').read_text().splitlines()


@pytest.mark.parametrize('changes,diagnostic',[
    ({'SLURM_ARRAY_TASK_ID':'4'},'Invalid model array index'),
    ({'RAG_PACKING_ID':'main'},'Invalid packing identity'),
    ({'RAG_EXPECTED_RECORDS':'0'},'Invalid expected record count'),
    ({'RAG_CONTEXTS':'/absent'},'Missing artifact'),
    ({'HF_HOME':'HOME'},'resolves inside HOME')])
def test_invalid_inputs_stop_before_srun(rag_shell,changes,diagnostic):
    run,env,root=rag_shell
    if changes.get('HF_HOME')=='HOME':changes={'HF_HOME':env['HOME']}
    result=run(('array','pilot'),changes)
    assert result.returncode!=0 and not (root/'args').exists() and diagnostic in result.stderr


def test_failure_status_propagation(rag_shell):
    run,env,root=rag_shell;result=run(extra={'TEST_SRUN_EXIT':'17'})
    assert result.returncode==17 and 'exit=17' in result.stderr


def test_offline_exports_are_mandatory():
    text=(Path(__file__).parents[1]/'scripts/slurm/rag_inference.sbatch').read_text()
    assert 'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1' in text


@pytest.mark.parametrize('value', ['0', '1'])
def test_matched_empty_evidence_wiring(rag_shell, value):
    run, _, root = rag_shell
    result = run(extra={'RAG_EMPTY_EVIDENCE': value, 'RAG_EXPECTED_RECORDS': '475'})
    assert result.returncode == 0, result.stderr
    args = (root / 'args').read_text().splitlines()
    assert args.count('--empty-evidence') == int(value)
    assert args[args.index('--expected-records') + 1] == '475'


@pytest.mark.parametrize('model,value', [('granite', '1'), ('qwen', 'yes')])
def test_matched_empty_evidence_invalid_selection(rag_shell, model, value):
    run, _, root = rag_shell
    result = run((model, 'empty-v1'), {'RAG_EMPTY_EVIDENCE': value})
    assert result.returncode != 0 and not (root / 'args').exists()
