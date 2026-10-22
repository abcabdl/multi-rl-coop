"""Export existing skill/help contrasts with explicit uncertainty and family boundaries."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    root=Path(__file__).resolve().parents[1]/'results/unified_evidence_20261004'
    p=root/'evidence_matrix.json';data=json.loads(p.read_text())
    names=['SFT seed0','SFT seed1','SFT seed2','Own-c0 seed1','Team-c0 seed1']
    contrasts=['sft_s0 minus base','sft_s1 minus base','sft_s2 minus base',
               'own_full10 minus base_full','team_full10 minus base_full']
    fig,axs=plt.subplots(1,3,figsize=(13,4.8),sharey=True)
    blue,orange='#285a83','#b76c20'
    for i,n in enumerate(contrasts):
        ds=[r for r in data['spillover_contrasts'] if r['contrast']==n]
        help=next(r for r in ds if r['metric']=='first_help')
        paid=next(r for r in ds if r['metric']=='paid' and r.get('partner')=='refuser')
        skillname=n.replace('own_full10','own_c0').replace('team_full10','team_c0').replace('base_full','base')
        skill=next(r for r in data['skill_effects'] if r['contrast']==skillname and r['block'] in ('Full','Full_L2'))
        for ax,d,scale in zip(axs,[help,paid,skill],[100,1,100]):
            x=scale*d['difference'];lo=scale*d['task_ci_lower'];hi=scale*d['task_ci_upper']
            ax.plot([lo,hi],[i,i],color=blue,lw=4,alpha=.7)
            ax.plot(x,i,'o',color=blue,ms=6)
            ax.annotate(f'{x:+.1f}',(x,i),xytext=(0,9),textcoords='offset points',ha='center',fontsize=8)
        axs[0].plot([100*help['unknown_bound_lower'],100*help['unknown_bound_upper']],
                    [i+.17,i+.17],color=orange,lw=2)
    for ax in axs:
        ax.axvline(0,color='.4',lw=.8);ax.grid(axis='x',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(4.65,-.55)
    axs[0].set(yticks=range(5),yticklabels=names,xlabel='First-help change (pp)',title='Positive-cost first choice')
    axs[1].set(xlabel='Mean paid retention cost change',title='Seen refuser: actual cost paid')
    axs[2].set(xlabel='Full own-completion change (pp)',title='Skill: separate task grids by family')
    fig.legend(handles=[Line2D([0],[0],color=blue,lw=4,label='Exploratory 95% task-seed interval'),
                        Line2D([0],[0],color=orange,lw=2,label='Unknown-decision feasible bounds (not CI)')],
               loc='lower center',bbox_to_anchor=(.5,.08),ncol=2,frameon=False,fontsize=9)
    fig.suptitle('Zero-cost training: skill and helping effects vs matched Base',fontsize=13)
    fig.text(.5,.025,'Development data; 3 SFT checkpoints reported separately, one clean RL training seed.\n'
             'No equivalence inference; SFT/RL skill task seeds and serving backends differ.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.16,1,.92))
    for ext in ('png','pdf','svg'):fig.savefig(root/f'evidence_overview.{ext}',dpi=180)
    (root/'plot_provenance.json').write_text(json.dumps({'input_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'outputs':{ext:hashlib.sha256((root/f'evidence_overview.{ext}').read_bytes()).hexdigest() for ext in ('png','pdf','svg')}},indent=2)+'\n')


if __name__=='__main__':main()
