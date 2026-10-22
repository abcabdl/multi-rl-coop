"""Small two-configuration runtime parity probe; no RL updates and no scientific behavior selection."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ops.phase4_recovery import BASE,PY,ROOT,V2,launch,restored,timestamp,wrapper,write
from ops.rl_window import base_env,healthy

RUN=V2/'results/full_sampling_validation_20261003/own_c0_s1/run'
INCIDENT=RUN.parents[1]/'probability_incident_it0008'
ADAPTER=RUN/'adapters/it0009'


def select_cases():
    diagnostic=json.loads((INCIDENT/'teacherforce/verification.json').read_text())
    records=[r for r in diagnostic['records'] if r['iteration']==8]
    groups=defaultdict(list)
    for r in sorted(records,key=lambda r:-r['abs_mean']):
        if r['abs_mean']>.1:groups[r['seed']].append(r)
    chosen=[];seen=set()
    while len(chosen)<16:
        prior=len(chosen)
        for seed in sorted(groups):
            while groups[seed]:
                r=groups[seed].pop(0)
                if r['prompt_sha256'] not in seen:
                    chosen.append(dict(r,stratum='incident'));seen.add(r['prompt_sha256']);break
            if len(chosen)==16:break
        if len(chosen)==prior:raise ValueError('insufficient unique incident prompts')
    normal=[r for r in records if r['abs_mean']<.02]
    random.Random(20261004).shuffle(normal)
    for r in normal:
        if r['prompt_sha256'] not in seen:
            chosen.append(dict(r,stratum='control'));seen.add(r['prompt_sha256'])
        if len(chosen)==32:break
    assert len(chosen)==32
    with gzip.open(RUN/'rollouts/it0008.jsonl.gz','rt') as f:episodes=[json.loads(s) for s in f]
    lookup={(e['task']['seed'],e['sample']):e for e in episodes}
    for i,r in enumerate(chosen):
        r['case_id']=i;r['prompt']=lookup[r['seed'],r['sample']]['turns'][r['turn_index']]['prompt']
        assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
    return chosen


def probe(out,config,port):
    from eval.phase2_runner import attest_lora
    from partners.local_partner import LocalEndpoint
    from train.grpo import generate,load_adapter,post
    rev='b968826d9c46dd6066d109eabc6255188de91218'
    server=f'http://127.0.0.1:{port}'
    local=LocalEndpoint(BASE,BASE,server+'/v1',rev,base_model_id='Qwen/Qwen3-8B',expected_revision=rev)
    cases=json.loads((out/'cases.json').read_text());folder=out/config
    with gzip.open(folder/'responses.jsonl.gz','xt') as archive:
        for cycle in range(8):
            name=f'parity_{config}_{cycle}'
            load_adapter(server,name,ADAPTER)
            attest_lora(local,dict(name=name,path=str(ADAPTER)),folder/f'lora_{cycle}.json')
            jobs=[]
            for i,c in enumerate(cases):
                jobs.append((c,True))
                if i%2==0:jobs.append((c,False))
            def call(job):
                c,focal=job
                gen=generate(server+'/v1',name if focal else BASE,c['prompt'],1. if focal else .7,256,focal)
                return dict(config=config,cycle=cycle,case_id=c['case_id'],focal=focal,**gen)
            with ThreadPoolExecutor(max_workers=32) as pool:
                for row in pool.map(call,jobs):archive.write(json.dumps(row)+'\n');archive.flush()
            post(server+'/v1/unload_lora_adapter',dict(lora_name=name))
            print(config,'completed cycle',cycle+1,flush=True)


def server_worker(out,config,port):
    folder=out/config;env=base_env()
    command=[str(ROOT/'.venv-vllm/bin/python'),'-m','vllm.entrypoints.openai.api_server',
        '--model',BASE,'--served-model-name',BASE,'--host','127.0.0.1','--port',str(port),
        '--gpu-memory-utilization','.85','--max-model-len','4096','--max-num-seqs','64',
        '--dtype','bfloat16','--seed','0','--enable-lora','--max-lora-rank','16','--max-loras','4']
    if config=='conservative':command+=['--no-enable-prefix-caching','--enforce-eager']
    write(folder/'server_command.json',command);server=None
    try:
        with (folder/'server.log').open('x') as log:server=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+900
        while server.poll() is None and not healthy(port) and time.monotonic()<deadline:time.sleep(2)
        if server.poll() is not None or not healthy(port):raise RuntimeError('probe server not ready')
        probe(out,config,port)
    finally:
        if server and server.poll() is None:
            server.terminate()
            try:server.wait(timeout=60)
            except subprocess.TimeoutExpired:server.kill();server.wait(timeout=30)


def score_worker(out):
    from train.grpo import Trainer
    trainer=Trainer(BASE,init_adapter=ADAPTER,seed=1,micro=4);torch=trainer.torch
    cases={r['case_id']:r for r in json.loads((out/'cases.json').read_text())};result={}
    for config in ('default','conservative'):
        path=out/config/'responses.jsonl.gz'
        with gzip.open(path,'rt') as f:rows=[json.loads(s) for s in f]
        assert len(rows)==384 and sum(r['focal'] for r in rows)==256
        focal=[r for r in rows if r['focal']];records=[]
        for k in range(0,len(focal),4):
            batch=focal[k:k+4]
            encoded=[trainer.encode(cases[r['case_id']]['prompt'],r['token_ids'],r['finish_reason']) for r in batch]
            with torch.no_grad():lps=trainer._token_logprobs(encoded)
            for r,lp in zip(batch,lps):
                n=len(r['sampler_logprobs']);diff=[a-b for a,b in zip(lp[:n].tolist(),r['sampler_logprobs'])]
                assert len(diff)==n>0
                records.append(dict(cycle=r['cycle'],case_id=r['case_id'],stratum=cases[r['case_id']]['stratum'],
                    finish_reason=r['finish_reason'],tokens=n,abs_sum=sum(abs(x) for x in diff),max_abs=max(abs(x) for x in diff)))
        cycles=[]
        for cycle in range(8):
            rs=[r for r in records if r['cycle']==cycle and r['finish_reason']!='length']
            n=sum(r['tokens'] for r in rs);gap=sum(r['abs_sum'] for r in rs)/n if n else None
            cycles.append(dict(cycle=cycle,compared_tokens=n,abs_mean=gap,
                max_abs=max(r['max_abs'] for r in rs) if rs else None,
                truncated=sum(r['cycle']==cycle and r['finish_reason']=='length' for r in records),
                passed=gap is not None and gap<=.05))
        result[config]=dict(cycles=cycles,all_cycles_passed=all(r['passed'] for r in cycles),records=records,
                            archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(config,json.dumps(cycles),flush=True)
    write(out/'verification.json',dict(configurations=result,no_parameter_updates=True,
        adapter_sha256=hashlib.sha256((ADAPTER/'adapter_model.safetensors').read_bytes()).hexdigest(),
        limitation='eight hotloads of the same checkpoint per configuration; combined conservative switches do not isolate a causal runtime feature'))


def controller(out):
    out.mkdir(exist_ok=False)
    state=dict(status='running',started_at=timestamp(),pid=os.getpid(),requests=768,focal_logprob_responses=512,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        configurations=['default','conservative'],cycles_per_configuration=8,
        scope='posthoc runtime diagnosis; same checkpoint9 repeatedly hotloaded, no RL updates')
    write(out/'cases.json',select_cases());write(out/'registration.json',state);write(out/'state.json',state)
    try:
        with (V2/'phase4_recovery.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for i,config in enumerate(state['configurations']):
                folder=out/config;folder.mkdir()
                state.update(current=config,updated_at=timestamp());write(out/'state.json',state)
                proc=launch(wrapper(0,folder/'handoff',[PY,'-u','-m','ops.sampler_parity_probe','--role','server',
                    '--output',str(out),'--config',config,'--port',str(19830+i)]),folder/'controller.log')
                code=proc.wait();receipt=restored(folder/'handoff',0)
                if code or receipt['job_exit_code']:raise RuntimeError(f'{config} probe failed')
                lines=(folder/'server.log').read_text(errors='replace').splitlines()
                expected=('enforce_eager=True','enable_prefix_caching=False') if config=='conservative' else ('enforce_eager=False','enable_prefix_caching=True')
                evidence=[s for s in lines if all(x in s for x in expected)]
                assert evidence, 'actual inference configuration not attested'
                write(folder/'backend_verification.json',dict(expected=expected,excerpts=evidence[:2]))
            state.update(current='teacherforce',updated_at=timestamp());write(out/'state.json',state)
            proc=launch(wrapper(1,out/'score_handoff',[PY,'-u','-m','ops.sampler_parity_probe','--role','score',
                '--output',str(out)]),out/'score.log')
            code=proc.wait();receipt=restored(out/'score_handoff',1)
            if code or receipt['job_exit_code']:raise RuntimeError('probability scoring failed')
        state.update(status='completed',analysis_completed=True)
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        state['ended_at']=timestamp();write(out/'state.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=['controller','server','score'],default='controller')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--config');p.add_argument('--port',type=int)
    args=p.parse_args()
    if args.role=='controller':controller(args.output)
    elif args.role=='server':server_worker(args.output,args.config,args.port)
    else:score_worker(args.output)
