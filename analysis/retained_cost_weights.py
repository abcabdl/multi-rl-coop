"""CPU-only comparison of retained cost adapters and optimizer state; no model load."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from safetensors.torch import load_file


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def norm(ts):
    return sum(t.double().square().sum().item() for t in ts)**.5


def analyze(v2):
    result = {'device': 'cpu', 'arms': {}, 'input_sha256': {},
              'scope': 'adapter magnitude is descriptive, not evidence of insufficient learning'}
    for arm in ('own_cost', 'team_cost'):
        old = v2/'results/guarded_small_cost_20261004'/f'{arm}_s1/run/adapters'
        long = v2/'results/guarded_cost_budget10_20261004'/f'{arm}_s1/run/adapters'
        paths = {0: old/'it0000', 2: old/'it0002', 10: long/'it0010'}
        weights = {it: load_file(str(p/'adapter_model.safetensors'), device='cpu') for it,p in paths.items()}
        initial = weights[0]
        assert all(w.keys() == initial.keys() for w in weights.values())
        records = {}
        for it, w in weights.items():
            p = paths[it]
            opt = torch.load(p/'optimizer.pt', map_location='cpu', weights_only=False)
            steps = sorted({float(s['step']) for s in opt['state'].values()})
            assert steps == ([float(it)] if it else [])
            d = {'tensor_count': len(w), 'optimizer_steps': steps,
                 'optimizer_lrs': [g['lr'] for g in opt['param_groups']],
                 'parameter_norm': norm(w.values()),
                 'delta_norm_from_initial': norm(w[k]-initial[k] for k in w),
                 'nonzero_changed_tensors': sum(not torch.equal(w[k], initial[k]) for k in w)}
            for label, marker in [('A', 'lora_A'), ('B', 'lora_B')]:
                ks = [k for k in w if marker in k]
                d[label] = {'norm': norm(w[k] for k in ks),
                            'delta_norm': norm(w[k]-initial[k] for k in ks),
                            'max_abs_delta': max((w[k]-initial[k]).abs().max().item() for k in ks)}
            # alpha/r=2, as recorded in each adapter configuration.
            cfg = json.loads((p/'adapter_config.json').read_text())
            scale = cfg['lora_alpha']/cfg['r']
            effective_squared = 0.
            for k in w:
                if 'lora_A' in k:
                    bk = k.replace('lora_A', 'lora_B')
                    assert torch.count_nonzero(initial[bk]) == 0
                    a, b = w[k].double(), w[bk].double()
                    effective_squared += scale**2 * ((b.T@b)*(a@a.T)).sum().item()
            d['effective_delta_weight_frobenius'] = max(0., effective_squared)**.5
            records[it] = d
            for name in ('adapter_model.safetensors', 'adapter_config.json', 'optimizer.pt'):
                result['input_sha256'][str((p/name).relative_to(v2))] = sha(p/name)
        result['arms'][arm] = records
    own = load_file(str(v2/'results/guarded_small_cost_20261004/own_cost_s1/run/adapters/it0000/adapter_model.safetensors'))
    team = load_file(str(v2/'results/guarded_small_cost_20261004/team_cost_s1/run/adapters/it0000/adapter_model.safetensors'))
    result['initial_adapters_equal'] = all(torch.equal(own[k], team[k]) for k in own)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v2', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); r = analyze(a.v2)
    a.output.write_text(json.dumps(r, indent=2)+'\n')
    print(json.dumps(r['arms'], indent=2))
