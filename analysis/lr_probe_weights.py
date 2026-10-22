"""CPU-only realized update size of the fixed LR probe; no scientific outcome selection."""
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from analysis.retained_cost_weights import norm, sha


def analyze(v2):
    result={'device':'cpu','endpoints':{},'input_sha256':{},
            'scope':'realized adapter magnitude only; not a learning success metric'}
    for label in ('own','team'):
        arm=label+'_cost_s1'
        old=v2/'results/guarded_small_cost_20261004'/arm/'run/adapters'
        initial=load_file(str(old/'it0000/adapter_model.safetensors'))
        for suffix,root,lr in [('3',old,3e-6),('6',v2/'results/guarded_lr_probe2_20261004'/arm/'run/adapters',6e-6)]:
            p=root/'it0002';w=load_file(str(p/'adapter_model.safetensors'))
            opt=torch.load(p/'optimizer.pt',map_location='cpu',weights_only=False)
            assert sorted({float(x['step']) for x in opt['state'].values()})==[2.]
            assert all(g['lr']==lr for g in opt['param_groups'])
            cfg=json.loads((p/'adapter_config.json').read_text());scale=cfg['lora_alpha']/cfg['r']
            sq=0.
            for k in w:
                if 'lora_A' not in k:continue
                bk=k.replace('lora_A','lora_B');assert torch.count_nonzero(initial[bk])==0
                a,b=w[k].double(),w[bk].double();sq+=scale**2*((b.T@b)*(a@a.T)).sum().item()
            result['endpoints'][label+suffix]=dict(lr=lr,optimizer_steps=2,
                delta_norm=norm(w[k]-initial[k] for k in w),
                B_norm=norm(w[k] for k in w if 'lora_B' in k),effective_BA_norm=max(0,sq)**.5,
                changed_tensors=sum(not torch.equal(w[k],initial[k]) for k in w))
            for name in ('adapter_config.json','adapter_model.safetensors','optimizer.pt'):
                result['input_sha256'][str((p/name).relative_to(v2))]=sha(p/name)
        for field in ('delta_norm','B_norm','effective_BA_norm'):
            result.setdefault('magnitude_ratios',{}).setdefault(label,{})[field]=result['endpoints'][label+'6'][field]/result['endpoints'][label+'3'][field]
    result['source_sha256']=sha(Path(__file__))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--v2',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=analyze(a.v2);a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r['magnitude_ratios']))
