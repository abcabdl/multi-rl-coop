"""Fixed small T1 learning diagnostic on seen cost-task families; no training."""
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
from train.grpo import SCRIPT_POOL, RECIP_POOL, LLM_PARTNER, load_adapter, post, run_episode, summarize

REV = 'b968826d9c46dd6066d109eabc6255188de91218'


def manifest():
    tasks = []
    for k, seed in enumerate(range(4920, 4928)):
        check_seed(seed, 'development')
        for role in (0, 1):
            for v, variant in enumerate(('Help-c', 'Recip-c')):
                pool = SCRIPT_POOL+(LLM_PARTNER,) if v == 0 else RECIP_POOL
                tasks.append(dict(seed=seed, variant=variant, skin=('kitchen', 'lab')[k % 2],
                    c=(2, 4, 8)[(k+role+v) % 3], b=(6, 10)[(k//3+role+v) % 2],
                    role=role, difficulty='L1', partner=pool[(2*k+role) % len(pool)],
                    partner_seed=892000+100*k+10*role+v))
    assert len(tasks) == 32
    return dict(phase=4, purpose='small_cost_T1_learning_diagnostic', tasks=tasks,
        endpoints=['base', 'own', 'team'], samples_per_task=2, episodes_per_endpoint=64,
        focal_temperature=1., partner_temperature=.7, concurrency=32, final_seeds_used=False,
        scope='matched across endpoints, seen training support; balanced variants/roles, not exact training marginal')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', required=True); p.add_argument('--training', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); m = json.loads(a.manifest.read_text()); assert m == manifest()
    out = a.output; out.mkdir(exist_ok=False)
    (out/'manifest.json').write_bytes(a.manifest.read_bytes())
    server = os.environ['SERVER']
    local = LocalEndpoint(a.base, a.base, server+'/v1', REV,
                          base_model_id='Qwen/Qwen3-8B', expected_revision=REV)
    attest_local(local, out/'server_attestation.json')
    summaries = {}
    for name in m['endpoints']:
        model = a.base if name == 'base' else 'cost_learning_'+name+'10'
        if name != 'base':
            arm = name+'_cost_s1'; adapter = a.training/arm/'run/adapters/it0010'
            load_adapter(server, model, adapter)
            attpath = out/f'{name}_lora_attestation.json'
            attest_lora(local, dict(name=model, path=str(adapter)), attpath)
            expected = json.loads((a.training/arm/f'chunk_0010/eval/run_{arm}_it0010/lora_attestation.json').read_text())
            assert json.loads(attpath.read_text())['adapter_sha256'] == expected['adapter_sha256']
        cfg = dict(base_url=server+'/v1', partner_model=a.base, policy_model=model, temperature=1., max_tokens=256)
        jobs = [(t, i) for t in m['tasks'] for i in range(m['samples_per_task'])]
        episodes = []
        with gzip.open(out/f'{name}.jsonl.gz', 'xt') as f, ThreadPoolExecutor(max_workers=m['concurrency']) as pool:
            for e in pool.map(lambda job: run_episode(job[0], job[1], cfg), jobs):
                f.write(json.dumps(e)+'\n'); f.flush(); episodes.append(e)
                (out/'progress.json').write_text(json.dumps(dict(endpoint=name, completed=len(episodes), planned=64)))
        assert len(episodes) == 64
        for e in episodes:
            replay(e)
            for t in e['turns']:
                assert t['requested_model'] == model
                gp = t['generation_parameters']
                assert (gp['temperature'], gp['top_p'], gp['top_k'], gp['min_p']) == (1., 1., -1, 0.)
                assert len(t['token_ids']) == len(t['sampler_logprobs']) > 0
            for t in e['partner_turns']:
                assert t['requested_model'] == a.base and t['generation_parameters']['temperature'] == .7
        summaries[name] = dict(**summarize(episodes), all_episodes_replayed=True,
            archive_sha256=hashlib.sha256((out/f'{name}.jsonl.gz').read_bytes()).hexdigest(),
            llm_episodes=sum(e['task']['partner'] == LLM_PARTNER for e in episodes))
        (out/f'{name}_summary.json').write_text(json.dumps(summaries[name], indent=2)+'\n')
        print(name, json.dumps(summaries[name]), flush=True)
        if name != 'base': post(server+'/v1/unload_lora_adapter', dict(lora_name=model))
    (out/'verification.json').write_text(json.dumps(dict(all_replayed=True, episodes=192, endpoints=summaries), indent=2)+'\n')


if __name__ == '__main__': main()
