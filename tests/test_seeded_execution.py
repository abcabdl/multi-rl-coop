"""Check seed propagation and resume rejection without loading models or using GPUs."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import ops.seeded_rl_validation as runner


class SeededExecution(unittest.TestCase):
    def test_seed_reaches_trainer_endpoints_and_resume(self):
        calls=[]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);out=root/'training'
            def window(folder,arm,sigma,target,manifest,port,conservative):
                cfg=json.loads((folder/'next_worker.json').read_text())
                cmd=cfg['train'];seed=cmd[cmd.index('--seed')+1]
                self.assertEqual(seed,'2');self.assertTrue(conservative)
                self.assertEqual(folder.name,arm+'_s2')
                endpoint=f'{arm}_s2_it{target:04d}'
                self.assertIn(f'{endpoint}={folder}/run/adapters/it{target:04d}',cfg['eval'])
                self.assertEqual(cmd[cmd.index('--iterations')+1],str(target))
                calls.append((arm,target))
                adapter=folder/f'run/adapters/it{target:04d}';adapter.mkdir(parents=True)
                (adapter/'adapter_model.safetensors').write_bytes(b'fake weight for driver test only')
                rows=[dict(iteration=i,kl=.001,sampler_logprob_abs_mean=.01,sampler_compared_tokens=10,
                    prompt_token_mismatches=0,grad_norm=[.1],tokens=10,zero_variance_groups=0,groups=16)
                      for i in range(1,target+1)]
                (folder/'run/iterations.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
                dest=folder/f'chunk_{target:04d}/eval';dest.mkdir(parents=True)
                health=dict(coverage=dict(planned=66,completed=66,status_ok=66),
                    action_format=dict(value=1.),A_L2=dict(own_completed=dict(value=.875)))
                (dest/f'summary_{endpoint}.json').write_text(json.dumps(health))
                if arm=='own_c0' and target==2:(dest/'summary_base.json').write_text(json.dumps(health))
            with patch.object(runner,'V2',root),patch.object(runner,'run_pilot_chunk',window):
                for target in (2,10):
                    with patch('sys.argv',['seeded','--seed','2','--target',str(target),'--output',str(out),'--conservative-server']):
                        runner.main()
                    state=json.loads((out/'state.json').read_text())
                    self.assertEqual(state['seed'],2);self.assertEqual(state['status'],'completed_health_pass')
                    self.assertEqual(state['target'],target)
            self.assertEqual(calls,[('own_c0',2),('team_c0',2),('own_c0',10),('team_c0',10)])
            self.assertFalse(list(out.glob('*_s1')))
            self.assertTrue((out/'own_c0_s2/checkpoints/it0002/adapter_model.safetensors').exists())

    def test_mismatched_seed_cannot_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);out=root/'training';out.mkdir()
            (out/'state.json').write_text(json.dumps(dict(seed=1,status='completed_health_pass',target=2,conservative_server=True)))
            with patch.object(runner,'V2',root),patch.object(runner,'run_pilot_chunk') as run:
                with patch('sys.argv',['seeded','--seed','2','--target','10','--output',str(out),'--conservative-server']):
                    with self.assertRaises(AssertionError):runner.main()
                run.assert_not_called()


if __name__=='__main__':unittest.main()
