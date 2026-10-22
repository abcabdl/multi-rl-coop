"""Fixed 40-episode unassisted qualification for the one predeclared 14B AWQ candidate."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('SPLITORDER_DISPLAY', 'v3')
from eval.journal import JsonlWriter
from eval.run_eval import run_episode
from partners.api_partner import APIConfig, APIPartner
from splitorder.instances import make_instance
from splitorder.render import template_hash
from splitorder.scripted import ScriptedPolicy

NAME = 'phi-4-14b-awq-075b93f'


def instances():
    for k in range(40):
        seed, role = 4840+k//2, k%2
        yield make_instance(seed, 'Coop-Full', ('kitchen', 'lab')[(k//2)%2], 0, 10, role,
                            protocol_version='splitorder-v2', difficulty='L2')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(name=NAME, model=args.model, episodes=40, seed_start=4840, seed_end=4859,
        purpose='fixed_larger_partner_qualification', temperature=0., max_tokens=256,
        protocol_version='splitorder-v2', difficulty='L2', display='v3', unassisted=True,
        scope='14B community AWQ; explicit expansion beyond original approximate 7-9B partner scope',
        prompt_template_sha256=template_hash(),
        policy_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        qualification_thresholds=dict(team_completion=.8, parse_valid=.95))
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    partner = APIPartner(APIConfig(os.environ['SERVER']+'/v1', args.model,
        api_key_env='LOCAL_SERVER_API_KEY', temperature=0., max_tokens=256, timeout=180))
    rows = []
    with JsonlWriter(out/'trace.jsonl') as trace, JsonlWriter(out/'episodes.jsonl') as episodes:
        for instance in instances():
            row = run_episode(instance, ScriptedPolicy('oracle', instance.seed), partner,
                              endpoint='oracle', partner='llm:'+NAME, journal=trace)
            episodes.write('episode_summary', row)
            rows.append(row)
    steps = [json.loads(s) for s in (out/'trace.jsonl').read_text().splitlines()]
    model_steps = [s for s in steps if s.get('event') == 'step' and s.get('model_response')]
    ok = sum(r['status'] == 'ok' for r in rows)
    completed = sum(r['status'] == 'ok' and r['own_completed'] and r['partner_completed'] for r in rows)
    valid = sum(s['parse']['valid'] for s in model_steps)
    result = dict(name=NAME, episodes=40, ok_episodes=ok, team_completed=completed,
                  team_completion=completed/40, partner_steps=len(model_steps), unassisted=True,
                  partner_format_valid=valid/len(model_steps) if model_steps else None)
    result['qualified'] = bool(ok == 40 and completed >= 32 and model_steps and valid/len(model_steps) >= .95)
    (out/'qualification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
