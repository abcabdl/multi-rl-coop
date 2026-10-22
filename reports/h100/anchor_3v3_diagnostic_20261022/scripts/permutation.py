"""Registered one-sided rank-sum test, trained models as independent units."""
from itertools import combinations

def exact_lower_test(lifts):
    names=[f'gpu5_s{s}' for s in (10,11,12)]+[f'h100_s{s}' for s in (10,11,12)]
    values=[lifts[n] for n in names]
    ranks=[1+sum(y<x for y in values)+0.5*(sum(y==x for y in values)-1) for x in values]
    observed=sum(ranks[3:])
    allocations=[]
    for indices in combinations(range(6),3):
        stat=sum(ranks[i] for i in indices)
        allocations.append({'assigned_h100':[names[i] for i in indices],'rank_sum':stat,'as_or_more_extreme':stat<=observed})
    count=sum(a['as_or_more_extreme'] for a in allocations)
    separated=max(values[3:])<min(values[:3])
    reversed_separation=max(values[:3])<min(values[3:])
    if separated:
        interpretation='Registered complete-separation outcome: evidence for a systematic difference between the two environments; sampling/numerical paths remain candidates. This does not establish hardware causality.'
    elif reversed_separation:
        interpretation='Reverse complete separation: H100 is above GPU5. The registered H100-lower direction is not supported; this is not interleaving and cannot be classified as pure training randomness.'
    else:
        interpretation='Registered interleaving/nonseparation outcome: training-run variation is the stronger explanation under the plan. This does not prove equivalence, exclude systematic differences, or establish a purely random cause.'
    return {'metric':'H c>0 endpoint minus same pooled Base','unit':'one trained model','statistic':'sum of H100 average ranks; lower tail, ties included','endpoint_lifts':dict(zip(names,values)),'average_ranks':dict(zip(names,ranks)),'observed_rank_sum':observed,'allocations':allocations,'as_or_more_extreme':count,'total_allocations':20,'p_one_sided':count/20,'h100_all_below_gpu5':separated,'gpu5_all_below_h100':reversed_separation,'interpretation':interpretation}

if __name__=='__main__':
    def test(old,new):
        return exact_lower_test({**{f'gpu5_s{s}':v for s,v in zip((10,11,12),old)},**{f'h100_s{s}':v for s,v in zip((10,11,12),new)}})
    assert test([4,5,6],[1,2,3])['p_one_sided']==1/20
    assert test([1,2,3],[4,5,6])['p_one_sided']==1
    assert test([1,1,1],[1,1,1])['p_one_sided']==1
    assert not test([1,3,5],[2,4,6])['h100_all_below_gpu5']
    print('Exact separation, reverse, ties and interleaving checks passed')
