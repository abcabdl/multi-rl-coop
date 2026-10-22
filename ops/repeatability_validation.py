"""Engineering diagnosis: serial greedy repeats within and across GPUs after adapter switches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

V2=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    args=p.parse_args()
    from ops.phase4_recovery import BASE,PY,one_window,write,timestamp
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    write(out/'manifest.json',json.loads(args.manifest.read_text()))
    adapter=f'{V2}/results/phase4_pilot/team_c0_s0/run/adapters/it0040'
    specs=[['base_serial_a=BASE',f'team40_serial_cross={adapter}','base_serial_b=BASE'],
           [f'team40_serial_a={adapter}','base_serial_cross=BASE',f'team40_serial_b={adapter}']]
    state={'status':'running','started_at':timestamp(),'specs':specs,'concurrency':1,
           'manifest_sha256':hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest(),
           'purpose':'diagnose inference reproducibility, not select a help outcome'}
    write(out/'state.json',state)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[]
            for g in (0,1):
                cmd=[PY,'-m','eval.eval_adapters','--base',BASE,'--manifest',str(out/'manifest.json'),
                     '--output',str(out/f'gpu{g}/eval'),'--concurrency','1',*specs[g]]
                futures.append(pool.submit(one_window,g,out/f'gpu{g}',BASE,18900+g,cmd,True))
            codes=[f.result() for f in futures]
        state.update(status='completed' if codes==[0,0] else 'incomplete',exit_codes=codes,ended_at=timestamp())
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}',ended_at=timestamp())
        raise
    finally:
        write(out/'state.json',state)


if __name__=='__main__':
    main()
