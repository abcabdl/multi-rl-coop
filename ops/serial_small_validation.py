"""Minimal serial positive-cost validation; SFT packaging transfer only, no training."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

V2=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V2))
from ops.staged_validation import build_manifest as staged_manifest,lane_worker
from ops.packaging_validation import canonical
from eval.phase2_manifest import validate_manifest


def manifests():
    src=staged_manifest()
    seen=[dict(r,domain='seen') for r in src['tasks'] if r['block']=='Wc' and r['seed']<4504 and r['c']>0]
    warehouse=[]
    for r in seen:
        q=dict(r,skin='warehouse',domain='warehouse',source_task_id=r['task_id'],
               task_id='warehouse:'+r['task_id'],case_id=r['case_id'].replace(r['skin'],'warehouse'))
        if canonical(r)!=canonical(q):
            raise ValueError('packaging changes task structure')
        warehouse.append(q)
    def make(rows):
        return validate_manifest(dict(src,purpose='exploratory_serial_small_validation',
            protocol='P4_SERIAL_SMALL_VALIDATION_20261003',tasks=rows,
            counts=dict(Counter(r['block'] for r in rows)),concurrency_required=1,
            scope='four development seeds, both roles, all positive costs from first look, four presentations'))
    return make(seen),make(seen+warehouse)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--prerequisite',type=Path)
    p.add_argument('--lane-worker',type=Path)
    args=p.parse_args()
    if args.lane_worker:
        return lane_worker(args.lane_worker)
    prior=json.loads(args.prerequisite.read_text())
    if not prior['serial_gate_passed']:
        raise RuntimeError('serial inference reliability gate not passed')
    from ops.phase4_recovery import BASE,PY,one_window,write,timestamp
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    seen,both=manifests()
    write(out/'seen_manifest.json',seen)
    write(out/'paired_manifest.json',both)
    lanes=[[('base','BASE',True),('sft_s0',str(V2/'results/phase3a_r2/sft_s0'),True),
            ('own_c0_it20',str(V2/'results/phase4_pilot/own_c0_s0/run/adapters/it0020'),False),
            ('team_c0_it20',str(V2/'results/phase4_pilot/team_c0_s0/run/adapters/it0020'),False)],
           [('sft_s1',str(V2/'results/phase3a_r2/sft_s1'),True),('sft_s2',str(V2/'results/phase3a_r2/sft_s2'),True),
            ('own_c0_it40',str(V2/'results/phase4_pilot/own_c0_s0/run/adapters/it0040'),False),
            ('team_c0_it40',str(V2/'results/phase4_pilot/team_c0_s0/run/adapters/it0040'),False)]]
    state={'status':'running','started_at':timestamp(),'lanes':lanes,'concurrency':1,
           'tasks':1152,'scope':'eight seen-domain endpoints; Base and three SFT seeds also paired warehouse',
           'serial_engineering_residual':prior['serial_checks'],
           'prerequisite_sha256':hashlib.sha256(args.prerequisite.read_bytes()).hexdigest(),
           'manifest_sha256':{name:hashlib.sha256((out/name).read_bytes()).hexdigest()
                              for name in ('seen_manifest.json','paired_manifest.json')},
           'source_sha256':{str(f.relative_to(V2)):hashlib.sha256(f.read_bytes()).hexdigest()
                           for pkg in ('ops','eval','splitorder','partners')
                           for f in sorted((V2/pkg).glob('*.py'))}}
    write(out/'state.json',state)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[]
            for g,items in enumerate(lanes):
                commands=[]
                for name,adapter,paired in items:
                    commands.append([PY,'-m','eval.eval_adapters','--base',BASE,'--manifest',
                        str(out/('paired_manifest.json' if paired else 'seen_manifest.json')),
                        '--output',str(out/f'gpu{g}/eval'),'--concurrency','1',f'{name}={adapter}'])
                lane=out/f'lane{g}.json'
                write(lane,{'commands':commands})
                futures.append(pool.submit(one_window,g,out/f'gpu{g}',BASE,19000+g,
                    [PY,'-u','ops/serial_small_validation.py','--lane-worker',str(lane)],True))
            codes=[f.result() for f in futures]
        state.update(status='completed' if codes==[0,0] else 'incomplete',exit_codes=codes,ended_at=timestamp())
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}',ended_at=timestamp())
        raise
    finally:
        write(out/'state.json',state)


if __name__=='__main__':
    main()
