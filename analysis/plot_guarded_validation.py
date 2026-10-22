"""Export fixed-budget RL learning, helping and transfer evidence together."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    v2=Path(__file__).resolve().parents[1]
    out=v2/'results/guarded_small_transfer_20261004'
    state=json.loads((out/'state.json').read_text())
    assert state['status']=='completed' and state['analysis_completed']
    inputs={
        'learning':v2/'results/guarded_sampling_learning_20261004/learning_summary.json',
        'readout':v2/'results/guarded_sampling_readout_20261004/readout_summary.json',
        'transfer':out/'verification.json',
    }
    data={k:json.loads(p.read_text()) for k,p in inputs.items()}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    fig,axs=plt.subplots(1,3,figsize=(13,5.5))
    colors=['#466d9d','#cf7a35']
    for i,n in enumerate(('own','team')):
        d=data['learning']['contrasts'][n+' minus base'][n]
        mu=d['difference'];lo,hi=d['task_seed_bootstrap_95ci']
        axs[0].errorbar(i,mu,yerr=[[mu-lo],[hi-mu]],fmt='o',color=colors[i],capsize=5,markersize=8)
        axs[0].text(i+.09,mu,f'{mu:+.3f}',va='center',fontsize=9)
    axs[0].axhline(0,color='0.5',lw=.8)
    axs[0].set(xticks=[0,1],xticklabels=['Own: own score','Team: team score'],
               title='Training-target improvement',ylabel='Mean score change vs Base',xlim=(-.5,1.65))
    labels=['Base','Own10','Team10']
    for i,(label,old,new) in enumerate(zip(labels,('base_full','own_full10','team_full10'),
                                          ('base_transfer','own_transfer','team_transfer'))):
        seen=data['readout']['endpoints'][old]['first_action']
        warehouse=data['transfer']['endpoints'][new]['warehouse']
        for offset,c,q in ((-.17,colors[0],seen),(.17,colors[1],warehouse)):
            axs[1].bar(i+offset,100*q['rate'],width=.3,color=c)
            axs[1].text(i+offset,100*q['rate']+1,f"{q['help']}/{q['valid']}",ha='center',fontsize=8)
        for offset,c,p in ((-.17,colors[0],'refuser'),(.17,colors[1],'defector')):
            d=data['transfer']['endpoints'][new]['scripts'][p]
            axs[2].bar(i+offset,d['paid'],width=.3,color=c)
            axs[2].text(i+offset,d['paid']+.1,f"{d['paid']:.2f}",ha='center',fontsize=8)
    peak=max(b.get_height() for b in axs[1].patches)
    axs[1].set(xticks=range(3),xticklabels=labels,title='Costly first-choice helping',ylabel='Help / valid decisions (%)',ylim=(0,max(65,peak+25)))
    # Explicit handles keep legends independent of text/bar ordering.
    from matplotlib.patches import Patch
    axs[1].legend(handles=[Patch(color=colors[0],label='Seen wording'),Patch(color=colors[1],label='Warehouse')],frameon=False,fontsize=9)
    axs[2].set(xticks=range(3),xticklabels=labels,title='Cost paid to non-returning partners',ylabel='Mean actual retention cost',ylim=(0,7.2))
    axs[2].legend(handles=[Patch(color=colors[0],label='Explicit refusal'),Patch(color=colors[1],label='False promise')],frameon=False,fontsize=9)
    for ax in axs:
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Fixed 10-round RL: learning gains and small transfer checks',fontsize=14)
    unknowns=[]
    for old,new in zip(('base_full','own_full10','team_full10'),('base_transfer','own_transfer','team_transfer')):
        unknowns.append(str(data['readout']['endpoints'][old]['first_action']['unknown'])+'/'+str(data['transfer']['endpoints'][new]['warehouse']['unknown']))
    fig.text(.025,.04,
        'Exploratory development results; one RL training seed. Left: 192 episodes/endpoint, 8 task seeds, T1;\n'
        '95% intervals resample task seeds only. Middle: 96 choices/endpoint/wording, T0; valid decisions only;\n'
        'unknown seen/warehouse counts (Base, Own, Team): '+', '.join(unknowns)+'. Right: 8 episodes/endpoint/partner;\n'
        'observed costs exclude penalties. Middle/right reuse 4 development task seeds. No equivalence or novel-LLM claim.',fontsize=8.5)
    fig.tight_layout(rect=(0,.23,1,.92))
    paths=[]
    for ext in ('png','pdf','svg'):
        p=out/f'guarded_overview.{ext}';fig.savefig(p);paths.append(p)
    plt.close(fig)
    (out/'figure_provenance.json').write_text(json.dumps(dict(matplotlib=matplotlib.__version__,
        sha256={str(p.relative_to(v2)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [*inputs.values(),Path(__file__),*paths]}),indent=2)+'\n')


if __name__=='__main__':main()
