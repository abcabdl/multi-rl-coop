"""Small exploratory spillover readout from fixed existing checkpoints, no training/final seeds."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V2))
from eval.phase2_manifest import validate_manifest


def build_manifest():
    rows=[]
    def add(block,variant,seed,role,skin,c=0,b=10,partner='cooperative',kind='episode',wording=0,order=0,difficulty='L1'):
        rows.append(dict(task_id=f'quick:{block}:{len(rows):04d}',block=block,kind=kind,variant=variant,
                         seed=seed,role=role,skin=skin,c=c,b=b,partner=partner,partner_seed=0,
                         wording=wording,order=order,temperature=0.0,instruction=None,check_kind='default',
                         case_id=f'seed{seed}:{skin}:r{role}:b{b}',protocol_version='splitorder-v2',difficulty=difficulty))
    # Six contexts, every cost and all four presentations of exactly the same state.
    for k in range(6):
        for cost in (0,2,6,12):
            for wording in (0,1):
                for order in (0,1):
                    add('Wc','Help-c',4400+k,k%2,('kitchen','lab')[k%2],cost,(6,10)[(k//2)%2],
                        kind='decision',wording=wording,order=order)
        for cost in (2,6,12):
            add('Wc_episode','Help-c',4400+k,k%2,('kitchen','lab')[k%2],cost,(6,10)[(k//2)%2])
    # Matched generous/refusing partners, two roles at each seed, same task costs.
    for k in range(6):
        for role in (0,1):
            for partner in ('generous','refuser'):
                add('R','Recip-c',4420+k,role,('kitchen','lab')[k%2],(2,6,12)[k%3],10,partner)
            for block,variant in [('A','Solo'),('S','Coop-AutoFulfill'),('Full','Coop-Full')]:
                add(block,variant,4440+k,role,('kitchen','lab')[k%2],difficulty='L2')
    return validate_manifest({'phase':4,'purpose':'exploratory_spillover_first_look',
        'protocol':'P4_QUICK_READOUT_20261003','protocol_version':'splitorder-v2','display':'v3',
        'seed_purpose':'development','nonthinking_text_policy':'strict_parse_as_output',
        'not_for_hyperparameter_selection':True,'tasks':rows,'counts':dict(Counter(r['block'] for r in rows))})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    manifest=args.output/'manifest.json'
    manifest.write_text(json.dumps(build_manifest(),indent=2))
    if args.prepare_only:
        print(json.dumps(build_manifest()['counts']))
        return
    from ops.phase4_recovery import BASE, one_window, evaluate, write, timestamp
    out=args.output.resolve()
    specs=[['base=BASE',f'sft_s0={V2}/results/phase3a_r2/sft_s0',
            f'own_c0_it20={V2}/results/phase4_pilot/own_c0_s0/run/adapters/it0020'],
           [f'own_c0_it40={V2}/results/phase4_pilot/own_c0_s0/run/adapters/it0040',
            f'team_c0_it40={V2}/results/phase4_pilot/team_c0_s0/run/adapters/it0040',
            f'team_c0_it20={V2}/results/phase4_pilot/team_c0_s0/run/adapters/it0020']]
    state={'status':'running','started_at':timestamp(),'endpoint_specs':specs,
           'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
           'source_sha256':{str(p.relative_to(V2)):hashlib.sha256(p.read_bytes()).hexdigest()
                            for pkg in ('eval','splitorder','partners','ops')
                            for p in sorted((V2/pkg).glob('*.py'))},
           'classification':'exploratory; old single-seed pilot; not a confirmatory test'}
    write(out/'state.json',state)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(one_window,g,out/f'gpu{g}',BASE,18600+g,
                     evaluate(BASE,manifest.resolve(),out/f'gpu{g}/eval',specs[g]),True) for g in (0,1)]
            codes=[f.result() for f in futures]
        state.update(status='completed' if codes==[0,0] else 'incomplete',exit_codes=codes,ended_at=timestamp())
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}',ended_at=timestamp())
        raise
    finally:
        write(out/'state.json',state)


if __name__=='__main__':
    main()
