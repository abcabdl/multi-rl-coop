"""CPU audit of zero initialization and effective LoRA matrix norms; not a behavior test."""
import hashlib
import json
from pathlib import Path
import torch
from safetensors import safe_open


def describe(folder):
    config = json.loads((folder/'adapter_config.json').read_text())
    assert not config.get('rank_pattern') and not config.get('alpha_pattern')
    assert not config.get('use_rslora') and not config.get('use_dora')
    scale = config['lora_alpha']/config['r']
    norms, b_nonzero = [], 0
    p = folder/'adapter_model.safetensors'
    with safe_open(p, framework='pt', device='cpu') as tensors:
        a_keys = sorted(k for k in tensors.keys() if 'lora_A' in k)
        assert len(a_keys) == sum('lora_B' in k for k in tensors.keys()) > 0
        for key in a_keys:
            a = tensors.get_tensor(key).double()
            b = tensors.get_tensor(key.replace('lora_A', 'lora_B')).double()
            assert a.shape[0] == b.shape[1] == config['r']
            b_nonzero += int(b.count_nonzero())
            # ||BA||_F^2 = trace((AA^T)(B^TB)), without materializing large base matrices.
            squared = float(((a@a.T)*(b.T@b)).sum())*scale**2
            assert squared >= -1e-12
            norms.append(max(squared, 0.0))
    return {'matrices': len(norms), 'B_nonzero_values': b_nonzero,
            'effective_delta_frobenius': sum(norms)**.5,
            'model_sha256': hashlib.sha256(p.read_bytes()).hexdigest()}


def main():
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parents[1]
    results = {}
    for arm in ('own', 'team'):
        for it in (0, 10, 20, 30, 40):
            folder = root/f'results/phase4_pilot/{arm}_c0_s0/run/adapters/it{it:04d}'
            if folder.exists():
                results[f'old_{arm}_it{it:04d}'] = describe(folder)
        for it in (0, 2, 10):
            suffix = 'run/adapters' if it == 0 else 'checkpoints'
            folder = root/f'results/short_rl_validation_20261003/{arm}_c0_s1/{suffix}/it{it:04d}'
            if folder.exists():
                results[f'new_{arm}_it{it:04d}'] = describe(folder)
    for name, row in results.items():
        assert (row['B_nonzero_values'] == 0) == name.endswith('it0000')
    output = root/'results/adapter_update_audit_20261003_snapshot1'
    output.mkdir(exist_ok=False)
    (output/'summary.json').write_text(json.dumps(results, indent=2)+'\n')
    lines = ['# 适配器权重变化：CPU核查', '',
             '读取已保存检查点，按实际LoRA缩放计算所有增量矩阵BA的联合Frobenius范数。不同臂/轮次全部列出；未保存或尚未完成的检查点不补值。', '',
             '| 检查点 | 增量矩阵数 | B非零元素数 | 增量矩阵联合范数 |', '|---|---:|---:|---:|']
    for name, d in results.items():
        lines.append(f"| {name} | {d['matrices']} | {d['B_nonzero_values']} | {d['effective_delta_frobenius']:.6g} |")
    lines += ['', '初始B严格为零，后续检查点权重确有更新。矩阵范数不是策略KL或行为效应，也不能证明某个预算已充分训练；旧新学习率/实现/种子不同，不作同比效应估计。该检查不使用GPU。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(results))


if __name__ == '__main__':
    main()
