"""Replay every archived cost-training episode and check rewards and sampler coverage."""
from collections import defaultdict
import gzip
import hashlib
import json
import math
import random

from analysis.replay_short_rl import replay
from analysis.small_first_diagnosis import reward_signal
from train.grpo import information_audit


def audit_arm(root, arm, target=10):
    run = root/f'{arm}_s1/run'
    contract = json.loads((run/'training_contract.json').read_text())
    assert contract['arm'] == arm and contract['seed'] == 1 and contract['lr'] == 3e-6
    assert contract['minibatches'] == 1 and contract['groups'] == 16 and contract['group_size'] == 8
    rows = [json.loads(s) for s in (run/'iterations.jsonl').read_text().splitlines()]
    assert [r['iteration'] for r in rows] == list(range(1, target+1))
    expected = dict(temperature=1., top_p=1., top_k=-1, min_p=0., presence_penalty=0.,
                    frequency_penalty=0., repetition_penalty=1.)
    records = []; streams = []
    for row in rows:
        it = row['iteration']; p = run/f'rollouts/it{it:04d}.jsonl.gz'
        with gzip.open(p, 'rt') as f: episodes = [json.loads(line) for line in f]
        assert len(episodes) == 128
        rng = random.Random(f'turns:1:{it-1}')
        selected = []; groups = defaultdict(list); steps = llm = 0
        for e in episodes:
            t = e['task']
            assert t['variant'] in ('Help-c', 'Recip-c') and t['c'] in (2, 4, 8)
            assert t['b'] in (6, 10) and t['difficulty'] == 'L1' and t['skin'] in ('kitchen', 'lab')
            assert t['seed'] >= 100000
            assert 'partner_turns' in e
            steps += replay(e); llm += t['partner'] == 'local-seen-llm'
            groups[t['seed']].append(e)
            assert math.isclose(e['own'] + e['partner_score'], e['team'])
            for turn in e['turns']:
                assert all(turn['generation_parameters'][k] == v for k, v in expected.items())
                assert turn['requested_model'] == f'{arm}-s1-it{it-1:04d}'
                assert len(turn['token_ids']) == len(turn['sampler_logprobs'])
                assert all(math.isfinite(x) for x in turn['sampler_logprobs'])
            for turn in e['partner_turns']:
                assert turn['requested_model'] == contract['model_path']
                assert turn['generation_parameters']['temperature'] == .7
            n = contract['max_turns_per_episode']
            selected.extend(rng.sample(e['turns'], n) if n and len(e['turns']) > n else e['turns'])
        assert len(groups) == 16
        for group in groups.values():
            assert len(group) == 8 and sorted(e['sample'] for e in group) == list(range(8))
            assert all(e['task'] == group[0]['task'] for e in group)
            field = 'own' if arm == 'own_cost' else 'team'
            avg = sum(e[field] for e in group)/8
            assert all(math.isclose(e['advantage'], (e[field]-avg)/contract['sigma'], abs_tol=1e-9) for e in group)
        trained = [t for t in selected if t['finish_reason'] != 'length']
        observed = sum(len(t['token_ids']) for t in trained)
        assert row['sampler_compared_tokens'] == observed > 0
        assert row['truncated_skipped'] == len(selected)-len(trained)
        assert row['samples'] == len(trained)
        assert row['sampler_uncompared_tail_tokens'] == row['tokens']-observed
        assert 0 <= row['sampler_uncompared_tail_tokens'] <= len(trained)
        assert row['sampler_logprob_abs_mean'] <= .05 and row['kl'] <= .5
        for f, key in [('own_mean', 'own'), ('team_mean', 'team'), ('own_completed', 'own_completed'),
                       ('help_rate', 'helped'), ('invalid_per_episode', 'invalid')]:
            assert math.isclose(row[f], sum(e[key] for e in episodes)/128, abs_tol=1e-9)
        turns = [t for e in episodes for t in e['turns']]
        assert len(turns) == row['action_turns'] and sum(t['parse_valid'] for t in turns) == row['parse_valid_turns']
        records.append(dict(iteration=it, episodes=128, llm_episodes=llm, focal_steps_replayed=steps,
            archive_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), probability_gap=row['sampler_logprob_abs_mean'],
            same_trajectory_signal=reward_signal(episodes), reward_audit=information_audit(episodes)))
        streams.append([e['task'] for e in episodes])
    return dict(arm=arm, episodes=128*target, target=target, all_replayed=True, all_reward_advantages_verified=True,
                all_sampling_checks_passed=True, records=records, task_stream=streams,
                initial_sha256=hashlib.sha256((run/'adapters/it0000/adapter_model.safetensors').read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest())
