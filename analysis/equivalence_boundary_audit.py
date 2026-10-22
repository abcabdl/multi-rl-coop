"""Analytical zero-discordance illustration, not a TOST implementation or a data analysis."""
import json
import math
from pathlib import Path


def zero_discordance_bound(independent_units, alpha=.05):
    if independent_units < 1 or not 0 < alpha < 1:
        raise ValueError('positive independent unit count and alpha in (0,1) required')
    return 1-alpha**(1/independent_units)


def main():
    alpha, margin = .05, .10
    n_needed = math.ceil(math.log(alpha)/math.log(1-margin))
    assert (1-margin)**n_needed <= alpha < (1-margin)**(n_needed-1)
    assert zero_discordance_bound(8) > margin > zero_discordance_bound(96)
    data = dict(classification='analytical illustration only; no experimental rows read',
                alpha=alpha, normalized_probability_margin=margin,
                independent_units_needed_in_this_special_case=n_needed,
                upper_bounds={n: zero_discordance_bound(n, alpha) for n in (3, 4, 8, 16, 29, 96)})
    output = Path(__file__).resolve().parents[1]/'results/equivalence_boundary_audit_20261003'
    output.mkdir(exist_ok=True)
    (output/'illustration.json').write_text(json.dumps(data, indent=2)+'\n')
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
