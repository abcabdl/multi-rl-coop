"""Posthoc teacher forcing against saved iteration9; no optimizer steps or new sampled responses."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random

from train.grpo import Trainer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();out=args.output;out.mkdir(exist_ok=False)
    run=args.root/'own_c0_s1/run';contract=json.loads((run/'training_contract.json').read_text())
    adapter=run/'adapters/it0009';weight=adapter/'adapter_model.safetensors'
    digest=hashlib.sha256(weight.read_bytes()).hexdigest()
    trainer=Trainer(contract['model_path'],init_adapter=adapter,seed=1,micro=4)
    torch=trainer.torch
    records=[];summary={}
    for it in (7,8,9,10):
        path=run/f'rollouts/it{it:04d}.jsonl.gz'
        if not path.exists():continue
        with gzip.open(path,'rt') as f:episodes=[json.loads(s) for s in f]
        assert len(episodes)==128
        rng=random.Random(f'turns:1:{it-1}');selected=[]
        for e in episodes:
            turns=list(enumerate(e['turns']))
            for idx,t in (rng.sample(turns,3) if len(turns)>3 else turns):
                if t['finish_reason']=='length':continue
                prompt,ids=trainer.encode(t['prompt'],t['token_ids'],t['finish_reason'])
                selected.append((e,idx,t,prompt,ids))
        total=absolute=signed=0;maxgap=0;exact_text=0
        with gzip.open(out/f'it{it:04d}_token_differences.jsonl.gz','xt') as archive:
            for k in range(0,len(selected),4):
                batch=selected[k:k+4]
                with torch.no_grad():
                    lps=trainer._token_logprobs([(s[3],s[4]) for s in batch])
                for (e,idx,t,prompt,ids),lp in zip(batch,lps):
                    n=len(t['sampler_logprobs']);actual=lp[:n].tolist()
                    diffs=[a-b for a,b in zip(actual,t['sampler_logprobs'])]
                    assert len(diffs)==n and n>0
                    absolutes=[abs(x) for x in diffs];j=max(range(n),key=lambda j:absolutes[j])
                    total+=n;absolute+=sum(absolutes);signed+=sum(diffs);maxgap=max(maxgap,max(absolutes))
                    decoded=trainer.tok.decode(t['token_ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    text_match=decoded==t['completion'];exact_text+=text_match
                    record=dict(iteration=it,seed=e['task']['seed'],role=e['task']['role'],partner=e['task']['partner'],
                        sample=e['sample'],turn_index=idx,tokens=n,abs_mean=sum(absolutes)/n,max_abs=max(absolutes),
                        signed_mean=sum(diffs)/n,parse_valid=t['parse_valid'],text_matches_ids=text_match,
                        prompt_sha256=hashlib.sha256(t['prompt'].encode()).hexdigest(),
                        maximum_token=dict(index=j,id=t['token_ids'][j],text=trainer.tok.decode([t['token_ids'][j]]),
                            sampler_logprob=t['sampler_logprobs'][j],teacher9_logprob=actual[j],
                            neighborhood=trainer.tok.decode(t['token_ids'][max(0,j-4):j+5])))
                    records.append(record)
                    archive.write(json.dumps(dict(**record,token_ids=t['token_ids'],
                        sampler_logprobs=t['sampler_logprobs'],teacher9_logprobs=actual))+'\n')
        summary[it]=dict(turns=len(selected),tokens=total,abs_mean=absolute/total,signed_mean=signed/total,
            max_abs=maxgap,text_matches_ids=exact_text,comparison='exact archived policy9' if it==10 else 'posthoc policy9; differs from archived sampling policy',
            rollout_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(it,json.dumps(summary[it]),flush=True)
    assert hashlib.sha256(weight.read_bytes()).hexdigest()==digest
    result=dict(policy_checkpoint=9,policy_sha256=digest,no_parameter_updates=True,iterations=summary,
                records=records,scope='only iteration10 archive uses exactly checkpoint9; other comparisons are posthoc controls, not reproduction of original preupdate probabilities')
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
