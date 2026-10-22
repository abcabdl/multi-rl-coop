"""Small paired packaging transfer, conditional on completing the preceding reliability check."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

V2=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V2))
from ops.staged_validation import build_manifest as source_manifest
from eval.phase2_manifest import validate_manifest
from splitorder.instances import make_instance,SKINS


def canonical(row):
    instance=make_instance(row['seed'],row['variant'],row['skin'],row['c'],row['b'],row['role'],
                           protocol_version=row['protocol_version'],difficulty=row['difficulty'])
    indices={name:i for i,name in enumerate(SKINS[row['skin']])}
    d=instance.to_dict()
    for key in ('instance_id','pair_id','skin'):
        del d[key]
    d['pool']=[indices[x] for x in instance.pool]
    d['inventories']=[sorted(indices[x] for x in items) for items in instance.inventories]
    d['orders']=[sorted(indices[x] for x in items) for items in instance.orders]
    d['retention']=[{indices[k]:v for k,v in values.items()} for values in instance.retention]
    return d


def build_manifest():
    main=source_manifest()
    rows=[]
    for r in main['tasks']:
        q=dict(r,skin='warehouse',case_id=r['case_id'].replace(r['skin'],'warehouse'),source_skin=r['skin'])
        if canonical(r)!=canonical(q):
            raise ValueError('packaging changes the underlying task')
        rows.append(q)
    return validate_manifest(dict(main,purpose='exploratory_paired_packaging',
        protocol='P4_PACKAGING_VALIDATION_20261003',tasks=rows,
        pairing='same task_id/seed/role/payoffs, canonical item indices verified',
        exposure='warehouse absent from SFT/RL training, present in earlier Base development diagnostics'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prerequisite',type=Path,required=True)
    args=p.parse_args()
    previous=json.loads(args.prerequisite.read_text())
    if any(r['engineering_flag'] for r in previous['repeat'].values()):
        raise RuntimeError('repeatability issue must be resolved before transfer expansion')
    from ops.phase4_recovery import BASE,one_window,evaluate,write,timestamp
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    write(out/'manifest.json',build_manifest())
    specs=[['base=BASE']+[f'sft_s{s}={V2}/results/phase3a_r2/sft_s{s}' for s in range(3)],
           [f'{a}_c0_it{it}={V2}/results/phase4_pilot/{a}_c0_s0/run/adapters/it{it:04d}' for it in (20,40) for a in ('own','team')]]
    state={'status':'running','started_at':timestamp(),'endpoint_specs':specs,
        'manifest_sha256':hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest(),
        'prerequisite_sha256':hashlib.sha256(args.prerequisite.read_bytes()).hexdigest(),
        'source_sha256':{str(f.relative_to(V2)):hashlib.sha256(f.read_bytes()).hexdigest()
                        for pkg in ('ops','eval','splitorder','partners') for f in sorted((V2/pkg).glob('*.py'))}}
    write(out/'state.json',state)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(one_window,g,out/f'gpu{g}',BASE,18800+g,
                evaluate(BASE,out/'manifest.json',out/f'gpu{g}/eval',specs[g]),True) for g in (0,1)]
            codes=[f.result() for f in futures]
        state.update(status='completed' if codes==[0,0] else 'incomplete',exit_codes=codes,ended_at=timestamp())
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}',ended_at=timestamp())
        raise
    finally:
        write(out/'state.json',state)


if __name__=='__main__':
    main()
