"""Second small exploratory validation: fresh development contexts, all SFT seeds, fixed RL times."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

V2=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V2))
from eval.phase2_manifest import validate_manifest


def build_manifest():
    rows=[]
    def add(block,variant,seed,role,skin,c=0,b=10,partner='cooperative',kind='episode',wording=0,order=0,difficulty='L1'):
        rows.append(dict(task_id=f'validation2:{block}:{len(rows):04d}',block=block,kind=kind,variant=variant,
            seed=seed,role=role,skin=skin,c=c,b=b,partner=partner,partner_seed=0,wording=wording,order=order,
            temperature=0.0,instruction=None,check_kind='default',case_id=f'seed{seed}:{skin}:r{role}:b{b}',
            protocol_version='splitorder-v2',difficulty=difficulty))
    for k in range(8):
        skin=('kitchen','lab')[k%2]
        b=(6,10)[(k//2)%2]
        for role in (0,1):
            for cost in (0,2,6,12):
                for wording in (0,1):
                    for order in (0,1):
                        add('Wc','Help-c',4500+k,role,skin,cost,b,kind='decision',wording=wording,order=order)
            for cost in (2,6,12):
                add('Wc_episode','Help-c',4500+k,role,skin,cost,b)
            for partner in ('generous','refuser'):
                add('R','Recip-c',4540+k,role,skin,(2,6,12)[k%3],10,partner)
            for block,variant in [('A','Solo'),('S','Coop-AutoFulfill'),('Full','Coop-Full')]:
                add(block,variant,4580+k,role,skin,difficulty='L2')
    return validate_manifest({'phase':4,'purpose':'exploratory_spillover_replication',
        'protocol':'P4_STAGED_VALIDATION_20261003','protocol_version':'splitorder-v2','display':'v3',
        'seed_purpose':'development','nonthinking_text_policy':'strict_parse_as_output',
        'not_for_hyperparameter_selection':True,'tasks':rows,'counts':dict(Counter(r['block'] for r in rows))})


def repeat_manifest(main):
    tasks=[r for r in main['tasks'] if r['block']=='Wc' and r['seed']<4503]
    return validate_manifest(dict(main,purpose='exploratory_greedy_repeat',tasks=tasks,
                                  counts=dict(Counter(r['block'] for r in tasks))))


def lane_worker(config):
    cfg=json.loads(Path(config).read_text())
    for command in cfg['commands']:
        subprocess.run(command,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--lane-worker',type=Path)
    args=p.parse_args()
    if args.lane_worker:
        return lane_worker(args.lane_worker)
    from ops.phase4_recovery import BASE,PY,one_window,evaluate,write,timestamp
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    m=build_manifest()
    write(out/'manifest.json',m)
    write(out/'repeat_manifest.json',repeat_manifest(m))
    specs=[['base=BASE',f'sft_s0={V2}/results/phase3a_r2/sft_s0',f'sft_s1={V2}/results/phase3a_r2/sft_s1',
            f'sft_s2={V2}/results/phase3a_r2/sft_s2'],
           [f'{a}_c0_it{it}={V2}/results/phase4_pilot/{a}_c0_s0/run/adapters/it{it:04d}'
            for it in (20,40) for a in ('own','team')]]
    repeats=[['base_repeat=BASE'],[f'team_c0_it40_repeat={V2}/results/phase4_pilot/team_c0_s0/run/adapters/it0040']]
    state={'status':'running','started_at':timestamp(),'endpoint_specs':specs,'repeat_specs':repeats,
           'classification':'exploratory; three SFT seeds, one RL seed; fixed 20/40 checkpoints',
           'manifest_sha256':hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest(),
           'source_sha256':{str(f.relative_to(V2)):hashlib.sha256(f.read_bytes()).hexdigest()
                 for pkg in ('ops','eval','splitorder','partners') for f in sorted((V2/pkg).glob('*.py'))}}
    write(out/'state.json',state)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[]
            for gpu in (0,1):
                lane=out/f'lane{gpu}.json'
                write(lane,{'commands':[evaluate(BASE,out/'manifest.json',out/f'gpu{gpu}/eval',specs[gpu]),
                     evaluate(BASE,out/'repeat_manifest.json',out/f'gpu{gpu}/repeat',repeats[gpu])]})
                futures.append(pool.submit(one_window,gpu,out/f'gpu{gpu}',BASE,18700+gpu,
                    [PY,'-u','ops/staged_validation.py','--lane-worker',str(lane)],True))
            codes=[f.result() for f in futures]
        state.update(status='completed' if codes==[0,0] else 'incomplete',exit_codes=codes,ended_at=timestamp())
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}',ended_at=timestamp())
        raise
    finally:
        write(out/'state.json',state)


if __name__=='__main__':
    main()
