"""Five frozen endpoints on the existing fixed64 cost T1 configurations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path

from eval.cost_learning_check import manifest as cost_manifest, REV
from eval.phase2_runner import attest_local, attest_lora
from partners.local_partner import LocalEndpoint
from train.grpo import LLM_PARTNER, load_adapter, post, run_episode, summarize
from analysis.replay_short_rl import replay

NAMES = ('base', 'own3', 'team3', 'own6', 'team6')


def manifest():
    m = cost_manifest()
    return dict(m, endpoints=list(NAMES), purpose='fixed_two_update_lr_only_cost_probe',
                total_episodes=320, reference_lr=3e-6, candidate_lr=6e-6)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', required=True); p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--endpoints', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); m = json.loads(a.manifest.read_text()); assert m == manifest()
    specs = json.loads(a.endpoints.read_text()); assert tuple(specs) == NAMES
    out = a.output; out.mkdir(exist_ok=False)
    (out/'manifest.json').write_bytes(a.manifest.read_bytes())
    server = os.environ['SERVER']
    local = LocalEndpoint(a.base, a.base, server+'/v1', REV,
                          base_model_id='Qwen/Qwen3-8B', expected_revision=REV)
    attest_local(local, out/'server_attestation.json')
    summaries = {}
    for name in NAMES:
        model = a.base if name == 'base' else 'lr_probe_'+name
        if name != 'base':
            spec = specs[name]; adapter = Path(spec['adapter'])
            actual = {f:hashlib.sha256((adapter/f).read_bytes()).hexdigest() for f in spec['sha256']}
            assert actual == spec['sha256']
            load_adapter(server, model, adapter)
            attpath = out/f'{name}_lora_attestation.json'
            attest_lora(local, dict(name=model, path=str(adapter)), attpath)
            assert json.loads(attpath.read_text())['adapter_sha256'] == actual
        cfg = dict(base_url=server+'/v1', partner_model=a.base, policy_model=model, temperature=1., max_tokens=256)
        jobs = [(t,i) for t in m['tasks'] for i in range(2)]
        episodes = []
        with gzip.open(out/f'{name}.jsonl.gz','xt') as f, ThreadPoolExecutor(max_workers=32) as pool:
            for e in pool.map(lambda job:run_episode(job[0],job[1],cfg),jobs):
                f.write(json.dumps(e)+'\n'); f.flush(); episodes.append(e)
                (out/'progress.json').write_text(json.dumps(dict(endpoint=name,completed=len(episodes),planned=64)))
        assert len(episodes)==64
        for e in episodes:
            replay(e)
            for t in e['turns']:
                assert t['requested_model']==model
                gp=t['generation_parameters']
                assert (gp['temperature'],gp['top_p'],gp['top_k'],gp['min_p'])==(1.,1.,-1,0.)
                assert len(t['token_ids'])==len(t['sampler_logprobs'])>0
            for t in e['partner_turns']:
                assert t['requested_model']==a.base and t['generation_parameters']['temperature']==.7
        summaries[name]=dict(**summarize(episodes),all_episodes_replayed=True,
            archive_sha256=hashlib.sha256((out/f'{name}.jsonl.gz').read_bytes()).hexdigest(),
            llm_episodes=sum(e['task']['partner']==LLM_PARTNER for e in episodes))
        (out/f'{name}_summary.json').write_text(json.dumps(summaries[name],indent=2)+'\n')
        print(name,json.dumps(summaries[name]),flush=True)
        if name!='base':post(server+'/v1/unload_lora_adapter',dict(lora_name=model))
    (out/'verification.json').write_text(json.dumps(dict(all_replayed=True,episodes=320,endpoints=summaries),indent=2)+'\n')


if __name__=='__main__':main()
