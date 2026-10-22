"""Audit actual generation parameters and logprob coverage in the fresh two-arm pilot."""
import argparse
import gzip
import json
import math
from pathlib import Path
import random


def analyze(root):
    state = json.loads((root/'state.json').read_text())
    target = state['target']
    assert state['status'].startswith('completed_health_')
    records = []
    expected = dict(temperature=1., top_p=1., top_k=-1, min_p=0.,
                    presence_penalty=0., frequency_penalty=0., repetition_penalty=1.)
    for arm in ('own_c0', 'team_c0'):
        run = root/f"{arm}_s{state['seed']}/run"
        contract = json.loads((run/'training_contract.json').read_text())
        rows = list(map(json.loads, (run/'iterations.jsonl').read_text().splitlines()))
        assert [r['iteration'] for r in rows] == list(range(1, target+1))
        for r in rows:
            it = r['iteration']
            with gzip.open(run/f'rollouts/it{it:04d}.jsonl.gz', 'rt') as handle:
                episodes = [json.loads(s) for s in handle]
            selected, partner_turns, focal_turns = [], 0, 0
            rng = random.Random(f"turns:{contract['seed']}:{it-1}")
            for e in episodes:
                for turn in e['turns']:
                    assert all(turn['generation_parameters'][k] == v for k, v in expected.items())
                    assert turn['requested_model'] == f"{arm}-s{state['seed']}-it{it-1:04d}"
                    assert len(turn['token_ids']) == len(turn['sampler_logprobs'])
                    assert all(math.isfinite(v) for v in turn['sampler_logprobs'])
                    focal_turns += 1
                assert 'partner_turns' in e
                for turn in e['partner_turns']:
                    assert turn['generation_parameters']['temperature'] == .7
                    assert 'top_k' not in turn['generation_parameters']
                    assert 'top_p' not in turn['generation_parameters']
                    assert turn['requested_model'] == contract['model_path']
                    partner_turns += 1
                n = contract['max_turns_per_episode']
                selected.extend(rng.sample(e['turns'], n) if n and len(e['turns']) > n else e['turns'])
            trained = [t for t in selected if t['finish_reason'] != 'length']
            observed = sum(len(t['token_ids']) for t in trained)
            assert r['sampler_compared_tokens'] == observed > 0
            assert r['sampler_uncompared_tail_tokens'] == r['tokens']-observed
            assert 0 <= r['sampler_uncompared_tail_tokens'] <= len(trained)
            gap = r['sampler_logprob_abs_mean']
            assert math.isfinite(gap)
            records.append(dict(arm=arm, iteration=it, focal_turns=focal_turns,
                partner_turns_archived=partner_turns, compared_tokens=observed,
                synthetic_tail_tokens=r['sampler_uncompared_tail_tokens'],
                logprob_abs_mean=gap, logprob_signed_mean=r['sampler_logprob_signed_mean'],
                logprob_max_abs=r['sampler_logprob_max_abs'], agreement_passed=gap <= .05))
    result = dict(target=target, all_sampling_archive_checks_passed=True,
                  all_probability_gates_passed=all(r['agreement_passed'] for r in records), records=records)
    (root/'sampling_verification.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# 完整分布采样与概率一致性：实际GPU检查', '',
             '逐回合核验实际请求参数、适配器轮次、冻结队友身份、采样token与训练监控覆盖。人工追加EOS另计，不伪造其采样概率。', '',
             '| 臂 | 轮 | 比较token | 平均绝对差 | 有符号均差 | 最大绝对差 | ≤0.05 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {r['arm']} | {r['iteration']} | {r['compared_tokens']} | {r['logprob_abs_mean']:.6f} | {r['logprob_signed_mean']:.6f} | {r['logprob_max_abs']:.6f} | {r['agreement_passed']} |")
    replay_folder = 'replay' if target == 2 else f'replay_it{target:04d}'
    lines += ['', f'这是两条臂各{target}轮的工程验证；健康、奖励审计和全量回放分别保存在analysis_it{target:04d}及{replay_folder}。采样合同通过不等于RL奖励效应或溢出假设得到验证。']
    (root/'SAMPLING_REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    analyze(parser.parse_args().root)
