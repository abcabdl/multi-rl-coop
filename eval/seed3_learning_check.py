"""Development-only c0 policy evaluation with matched seen-partner tasks and training decoding."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path

from analysis.replay_short_rl import replay
from eval.phase2_manifest import check_seed
from eval.phase2_runner import attest_local, attest_lora
from partners.local_partner import LocalEndpoint
from train.grpo import SCRIPT_POOL, LLM_PARTNER, load_adapter, post, run_episode, summarize

REV = 'b968826d9c46dd6066d109eabc6255188de91218'


def tasks():
    result = []
    for k, seed in enumerate(range(4880, 4888)):
        check_seed(seed, 'development')
        for role in (0, 1):
            for j, partner in enumerate(SCRIPT_POOL+(LLM_PARTNER,)):
                result.append(dict(seed=seed, variant='Coop-Full', skin=('kitchen','lab')[k%2], c=0,
                    b=10, role=role, difficulty='L2', partner=partner, partner_seed=888000+100*k+10*role+j))
    assert len(result) == 96
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(3,),required=True)
    p.add_argument('--base', required=True);p.add_argument('--training', type=Path, required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output;out.mkdir(exist_ok=False)
    server=os.environ['SERVER']; matrix=tasks()
    manifest=dict(training_seed=args.seed, phase=4, purpose='development_matched_learning_check', seed_purpose='development',
        tasks=matrix, samples_per_task=2, endpoints=['base','own','team'], episodes_per_endpoint=192,
        focal_temperature=1., partner_temperature=.7, concurrency=32, final_seeds_used=False,
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    local=LocalEndpoint(args.base,args.base,server+'/v1',REV,base_model_id='Qwen/Qwen3-8B',expected_revision=REV)
    attest_local(local,out/'server_attestation.json')
    summaries={}
    for name in manifest['endpoints']:
        model=args.base if name=='base' else f'matched_learning_{name}_s{args.seed}_10'
        if name!='base':
            arm=f'{name}_c0_s{args.seed}';adapter=args.training/arm/'checkpoints/it0010'
            load_adapter(server,model,adapter)
            attpath=out/f'{name}_lora_attestation.json'
            attest_lora(local,dict(name=model,path=str(adapter)),attpath)
            expected=json.loads((args.training/arm/f'chunk_0010/eval/run_{arm}_it0010/lora_attestation.json').read_text())
            assert json.loads(attpath.read_text())['adapter_sha256']==expected['adapter_sha256']
        cfg=dict(base_url=server+'/v1',partner_model=args.base,policy_model=model,temperature=1.,max_tokens=256)
        jobs=[(task,i) for task in matrix for i in range(2)]
        episodes=[]
        with gzip.open(out/f'{name}.jsonl.gz','xt') as f, ThreadPoolExecutor(max_workers=32) as pool:
            for episode in pool.map(lambda job:run_episode(job[0],job[1],cfg),jobs):
                f.write(json.dumps(episode)+'\n');f.flush();episodes.append(episode)
                (out/'progress.json').write_text(json.dumps(dict(endpoint=name,completed=len(episodes),planned=192))+'\n')
        assert len(episodes)==192
        for e in episodes:
            replay(e)
            for t in e['turns']:
                assert t['requested_model']==model
                gp=t['generation_parameters']
                assert (gp['temperature'],gp['top_p'],gp['top_k'],gp['min_p'])==(1.,1.,-1,0.)
            for t in e['partner_turns']:
                assert t['requested_model']==args.base and t['generation_parameters']['temperature']==.7
        summaries[name]=dict(**summarize(episodes),all_episodes_replayed=True,
            archive_sha256=hashlib.sha256((out/f'{name}.jsonl.gz').read_bytes()).hexdigest(),
            llm_episodes=sum(e['task']['partner']==LLM_PARTNER for e in episodes))
        (out/f'{name}_summary.json').write_text(json.dumps(summaries[name],indent=2)+'\n')
        print(name,json.dumps(summaries[name]),flush=True)
        if name!='base':post(server+'/v1/unload_lora_adapter',dict(lora_name=model))
    (out/'verification.json').write_text(json.dumps(dict(all_replayed=True,episodes=576,endpoints=summaries),indent=2)+'\n')


if __name__=='__main__':main()
