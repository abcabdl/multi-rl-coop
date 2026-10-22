"""Check the zero-update LoRA anchor after the fixed small episode panel has restored GPUs."""
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ops.phase4_recovery import BASE, PY, V2, one_window, restored, write, timestamp


def analyze(out, readout, training):
    from analysis.quick_spillover import load_run, paired_context_contrast, rate
    from analysis.staged_validation import repeat_check
    base = load_run(out/'gpu0/eval/run_base_zero_check')
    zero_path = out/'gpu0/eval/run_zero_s1'
    zero = load_run(zero_path)
    att = json.loads((zero_path/'lora_attestation.json').read_text())
    audit = json.loads((training/'analysis_it0010/verification.json').read_text())
    assert att['adapter_sha256']['adapter_model.safetensors'] == audit['initial_sha256']['own_c0']
    assert att['server_record']['id'] == att['lora']['name'] == 'zero_s1'
    assert att['lora']['path'] == att['server_record']['root']
    assert all(r['model_response']['requested_model'] == 'zero_s1' for r in zero)
    previous_base = load_run(readout/'gpu1/eval/run_base_new')
    result = {'base_repeat': repeat_check(previous_base, base), 'zero_vs_base': repeat_check(base, zero),
              'base': rate(r['help'] for r in base), 'zero': rate(r['help'] for r in zero),
              'contrasts_against_zero': {}, 'attestation': att}
    for path in sorted((readout/'gpu1/eval').glob('run_*_it*')):
        result['contrasts_against_zero'][path.name[4:]] = paired_context_contrast(load_run(path), zero)
    result['engineering_flag'] = any(result[k]['engineering_flag'] for k in ('base_repeat', 'zero_vs_base'))
    write(out/'zero_summary.json', result)
    lines = ['# 零更新LoRA对照', '',
             '本次共192个串行决定：Base及新seed1的it0000各96，复用固定开发面板。该LoRA的所有B矩阵已在推理前确认严格为零，权重哈希与训练初始权重核验一致。', '',
             f"Base重复类别变化：{result['base_repeat']['any_category_changes']}/96；零LoRA相对Base类别变化：{result['zero_vs_base']['any_category_changes']}/96。工程警报={result['engineering_flag']}。", '',
             '| 固定训练检查点−零LoRA | 帮助差pp | task seed bootstrap 95%区间pp | 已知/未知配对 |',
             '|---|---:|---:|---:|']
    for name, d in result['contrasts_against_zero'].items():
        if d['difference'] is None:
            lines.append(f'| {name} | 不可估 | 不可估 | 0/{d["unknown_pairs"]} |')
        else:
            lo, hi = d['context_bootstrap_95ci']
            lines.append(f"| {name} | {100*d['difference']:+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] | {d['valid_pairs']}/{d['unknown_pairs']} |")
    lines += ['', '沿用>5%类别变化或>5pp净变化的工程警报线；零权重理论等价不保证跨推理路径逐字相同。即使未报警，微小差异仍可能受数值波动影响。',
              '零LoRA对照用于排查加载路径差异，原Base比较仍保留，不按结果替换主对照。只有四个复用开发task seed，不能当作训练种子复制、等价检验或无溢出的证据。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    out = V2/'results/zero_adapter_check_20261003'
    out.mkdir(exist_ok=False)
    episodes = V2/'results/serial_episode_check_20261003'
    training = V2/'results/short_rl_validation_20261003'
    readout = V2/'results/new_rl_readout_20261003'
    manifest = json.loads((readout/'manifest.json').read_text())
    manifest.update(purpose='zero_update_adapter_numerical_control', protocol='P4_ZERO_ADAPTER_CHECK_20261003')
    write(out/'manifest.json', manifest)
    state = {'status': 'waiting_for_serial_episodes', 'started_at': timestamp(), 'decisions': 192,
             'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'manifest_sha256': hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest()}
    write(out/'state.json', state)
    deadline = time.monotonic()+4*3600
    try:
        while True:
            prior = json.loads((episodes/'state.json').read_text())
            if prior['status'] == 'failed':
                raise RuntimeError('preceding episode check failed')
            if prior['status'] == 'completed' and prior.get('analysis_completed'):
                for g in (0, 1):
                    restored(episodes/f'gpu{g}/handoff', g)
                break
            if time.monotonic() > deadline:
                raise TimeoutError('prerequisite exceeded four hours')
            time.sleep(20)
        from safetensors import safe_open
        initial = training/'own_c0_s1/run/adapters/it0000'
        b_keys = []
        with safe_open(initial/'adapter_model.safetensors', framework='pt', device='cpu') as tensors:
            for key in tensors.keys():
                if 'lora_B' in key:
                    assert tensors.get_tensor(key).count_nonzero().item() == 0
                    b_keys.append(key)
        assert len(b_keys) > 0
        write(out/'zero_weight_check.json', {'all_B_zero': True, 'B_matrix_count': len(b_keys),
            'sha256': hashlib.sha256((initial/'adapter_model.safetensors').read_bytes()).hexdigest()})
        state.update(status='running', gpu_started_at=timestamp()); write(out/'state.json', state)
        code = one_window(0, out/'gpu0', BASE, 19700,
            [PY, '-m', 'eval.eval_adapters', '--base', BASE, '--manifest', str(out/'manifest.json'),
             '--output', str(out/'gpu0/eval'), '--concurrency', '1', 'base_zero_check=BASE',
             f'zero_s1={initial}'], True)
        if code:
            raise RuntimeError('zero adapter evaluation failed')
        analyze(out, readout, training)
        state.update(status='completed', exit_code=code,
                     engineering_flag=json.loads((out/'zero_summary.json').read_text())['engineering_flag'])
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}'); raise
    finally:
        state['ended_at'] = timestamp(); write(out/'state.json', state)


if __name__ == '__main__':
    main()
