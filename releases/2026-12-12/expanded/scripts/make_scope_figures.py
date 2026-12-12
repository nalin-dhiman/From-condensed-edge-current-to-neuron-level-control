#!/usr/bin/env python3
"""Generate scope, endpoint, local-strength and sensitivity visualizations."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'regional_reference/scripts'))
import make_analysis_figures as style
E=ROOT/'results'
FEATURED=style.FEATURED
def f(label,name='selected_exact.csv'):return pd.read_csv(E/label/name)
def v(label,body):return float(f(label).set_index('bodyId').loc[body,'effect_exact'])

def main():
    global E
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=E)
    parser.add_argument('--figures-dir',type=Path,default=ROOT/'figures')
    args=parser.parse_args();E=args.results_dir;style.FIGURES=args.figures_dir
    CNS='whole_cns_fixed15_closed';REG='regional_fixed15_closed';BUD='regional_fixed15_budget'
    nodes=pd.read_parquet(ROOT/'data/whole_cns/nodes.parquet').set_index('bodyId')
    targets=f(CNS,'per_target.csv').set_index('bodyId')
    fig,axs=plt.subplots(2,2,figsize=(7.1,6.0));fig.subplots_adjust(wspace=.72,hspace=.7,bottom=.18)
    ax=axs[0,0];y=np.arange(6)
    for i,b in enumerate(FEATURED):
        color=style.COLORS[nodes.loc[b,'cell_type']]
        ax.plot([100*v(BUD,b),100*v(CNS,b),100*v(REG,b)],[i,i,i],color='#A7B1B9',lw=.7)
        ax.scatter(100*v(REG,b),i,c=color,marker='o',s=18)
        ax.scatter(100*v(BUD,b),i,c=color,marker='^',s=20)
        ax.scatter(100*v(CNS,b),i,c=color,marker='s',s=18)
    ax.set(xscale='log',yticks=y,yticklabels=[nodes.loc[b,'cell_type'] for b in FEATURED],ylim=(5.5,-.5),xlabel='Exact block effect (%)')
    ax.set_xticks([.001,.1,10]);ax.set_xticklabels(['0.001','0.1','10']);style.panel(ax,'a')
    ax=axs[0,1];ep=[float(f(l,'per_target.csv').set_index('bodyId').loc[10106,'share_of_success']) for l in [REG,CNS]]
    ax.bar([0,1],np.array(ep)*100,color=['#BA642A','#3264A8'],width=.58)
    ax.set(xticks=[0,1],xticklabels=['Region','CNS'],ylabel='DNp11 first-hit share (%)',ylim=(0,75));style.panel(ax,'b')
    ax=axs[1,0];union=f(CNS,'top20_union_comparison.csv')
    ax.bar([0,1],union.exact_union_loss*100,color=['#3264A8','#BA642A'],width=.58)
    ax.set(xticks=[0,1],xticklabels=['Interception','In-strength'],ylabel='Top-20 union loss (%)');ax.tick_params(axis='x',rotation=25);style.panel(ax,'c')
    ax=axs[1,1];rr=f('whole_cns_matched_targets','summary.csv').set_index('bodyId').loc[FEATURED]
    ax.barh(y,rr.descriptive_ratio,color=[style.COLORS[x] for x in rr.cell_type],height=.65)
    ax.axvline(1,color='#6F7478',ls='--',lw=.7);ax.set(yticks=y,yticklabels=rr.cell_type,xlabel='CNS / reference median',ylim=(5.5,-.5));style.panel(ax,'d')
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],ls='none',marker=m,color='#657D8C',label=l) for m,l in [('o','Rebuilt regional normalization'),('^','Rebuilt regional budget'),('s','CNS normalization')]]
    fig.legend(handles=handles,loc='lower center',ncol=1,bbox_to_anchor=(.5,-.015),frameon=False)
    style.finish(fig,'scope_and_strength')
    fig,axs=plt.subplots(1,2,figsize=(7.1,4.8),gridspec_kw={'width_ratios':[1.3,1]});fig.subplots_adjust(wspace=.75,bottom=.36)
    ax=axs[0];target=targets.sort_values('share_of_success',ascending=False)
    ax.bar(range(15),target.share_of_success*100,color='#3264A8',width=.72)
    ax.set(xticks=range(15),xticklabels=[r.cell_type+' '+str(b) for b,r in target.iterrows()],ylabel='CNS first-hit share (%)')
    ax.tick_params(axis='x',rotation=75);plt.setp(ax.get_xticklabels(),ha='right',rotation_mode='anchor');style.panel(ax,'a')
    ax=axs[1];edges=f('looming_wiring_control','lc4_dn_edges.csv').groupby('target_instance').synapses.sum()
    ax.bar(range(4),edges,color='#008577',width=.65)
    ax.set(xticks=range(4),xticklabels=edges.index,ylabel='Direct LC4 contacts');ax.tick_params(axis='x',rotation=60);style.panel(ax,'b')
    style.finish(fig,'cns_targets_and_control')
    fig,axs=plt.subplots(1,2,figsize=(7.1,4.5));fig.subplots_adjust(wspace=.65,bottom=.31)
    ax=axs[0];labels=['whole_cns_fixed15_closed','whole_cns_fixed15_early_visual_closed','whole_cns_all_descending_closed','whole_cns_without_DNp11_closed','whole_cns_threshold5_closed','whole_cns_threshold5_fixed_budget']
    for b in [10051,10764]:ax.plot(range(6),[100*v(l,b) for l in labels],'-o',color=style.COLORS[nodes.loc[b,'cell_type']],lw=1,ms=3,label=nodes.loc[b,'cell_type'])
    ax.set(xticks=range(6),xticklabels=['Fixed 15','Early visual','All DNs','Omit DNp11','Threshold 5','Fixed budget'],ylabel='Exact CNS block effect (%)')
    ax.tick_params(axis='x',rotation=60);style.panel(ax,'a')
    ax=axs[1];common=pd.read_csv(E/'common_sources_exact.csv')
    for b in [10051,10764]:
        cc=common[(common.bodyId==b)&(common.rule=='closed')].set_index('graph').loc[['reference_regional','coordinate_free_regional','whole_cns']]
        ax.plot(range(3),100*cc.effect_exact,'-o',color=style.COLORS[nodes.loc[b,'cell_type']],lw=1,ms=3,label=nodes.loc[b,'cell_type'])
    ax.set(xticks=range(3),xticklabels=['Reference','Rebuilt region','CNS'],ylabel='Matched-source effect (%)');ax.tick_params(axis='x',rotation=45);style.panel(ax,'b')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.5,-.015),frameon=False)
    style.finish(fig,'cns_sensitivity')

if __name__=='__main__':main()
