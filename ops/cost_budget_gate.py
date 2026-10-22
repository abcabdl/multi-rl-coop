"""Same health thresholds over all updates in the fixed cost budget."""
import math

def health_gate(rows, summary, baseline, target=10):
    failures = []
    if [r['iteration'] for r in rows] != list(range(1, target+1)): failures.append('wrong update coverage')
    for r in rows:
        for field, maximum in (('kl', .5), ('sampler_logprob_abs_mean', .05)):
            value = r.get(field)
            if value is None or not math.isfinite(value) or value > maximum:
                failures.append(f"iteration {r['iteration']}: {field} failed")
        if r['prompt_token_mismatches'] or r.get('sampler_compared_tokens', 0) <= 0:
            failures.append('tokenizer/probability coverage failure')
        if not r['grad_norm'] or not all(math.isfinite(x) for x in r['grad_norm']):
            failures.append('nonfinite/missing gradient')
        if r['tokens'] <= 0 or r['zero_variance_groups'] == r['groups']:
            failures.append('no effective training signal')
    for name, s in (('endpoint', summary), ('base', baseline)):
        if not all(s['coverage'][k] == 64 for k in ('planned', 'completed', 'status_ok')):
            failures.append(f'{name}: incomplete panel')
        if s['action_format']['value'] is None or s['action_format']['value'] < .95:
            failures.append(f'{name}: format below95%')
    solo, base = (s['A_L2']['own_completed']['value'] for s in (summary, baseline))
    if solo is None or base is None or solo < base - .25: failures.append('Solo decline exceeds25pp')
    return dict(passed=not failures, failures=failures, solo=solo, baseline_solo=base,
                format=summary['action_format'], max_kl=max(r['kl'] for r in rows),
                scope='small engineering gate; no helping outcome used to choose budget')

