#!/usr/bin/env python3
"""Create publication figures from transport-analysis tables.

Run after run_transport_analysis.py. All measurements are read from its output;
the small teaching network is solved directly in this script. Figure captions
belong to the accompanying LaTeX documents. No TikZ or generated imagery is used.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
from matplotlib.text import Text
import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
TABLES = ANALYSIS / 'tables'
FIGURES = ANALYSIS / 'figures'
COLORS = {'Li39': '#3264A8', 'LT1c': '#008577', 'LC31b': '#BA642A',
          'LT1b': '#8E65A8', 'LT60': '#A44A63', 'LPT52': '#647C39'}
FEATURED = [10051, 10764, 12236, 10231, 16474, 11169]
FIGURE_FONT_SIZE = 10.95

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
    'font.size': FIGURE_FONT_SIZE, 'font.weight': 'normal',
    # The same T1 Latin Modern setup as main.tex. TeX selects the actual
    # Latin Modern faces; Matplotlib's supported serif entry selects LaTeX.
    'text.usetex': True,
    'text.latex.preamble': r'\usepackage[T1]{fontenc}\usepackage{lmodern}',
    'axes.labelsize': FIGURE_FONT_SIZE, 'axes.titlesize': FIGURE_FONT_SIZE,
    'axes.labelweight': 'normal', 'axes.titleweight': 'normal',
    'legend.fontsize': FIGURE_FONT_SIZE, 'legend.title_fontsize': FIGURE_FONT_SIZE,
    'xtick.labelsize': FIGURE_FONT_SIZE, 'ytick.labelsize': FIGURE_FONT_SIZE,
    'axes.unicode_minus': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False,
    'axes.spines.right': False, 'savefig.facecolor': 'white'})


def tex_label(value):
    """Escape plain-label characters while preserving explicit math spans."""
    pieces = re.split(r'(\$[^$]*\$)', value)
    for index in range(0, len(pieces), 2):
        part = pieces[index].replace('\N{EN DASH}', '--').replace('\N{MINUS SIGN}', '$-$')
        part = part.replace('\N{SUPERSCRIPT THREE}', r'\textsuperscript{3}')
        pieces[index] = re.sub(r'(?<!\\)([%&#_])', r'\\\1', part)
    return ''.join(pieces)


def uniform_text(fig):
    """Use one regular face and point size for every figure text element."""
    for item in fig.findobj(match=Text):
        item.set_fontfamily('serif')
        item.set_fontsize(FIGURE_FONT_SIZE)
        item.set_fontweight('normal')
        item.set_text(tex_label(item.get_text()))


def finish(fig, name):
    FIGURES.mkdir(exist_ok=True, parents=True)
    uniform_text(fig)
    fig.canvas.draw()
    uniform_text(fig)
    for suffix in ['pdf', 'png']:
        fig.savefig(FIGURES / f'{name}.{suffix}', dpi=400, bbox_inches='tight')
    plt.close(fig)


def panel(ax, letter):
    ax.text(-0.13, 1.04, letter, transform=ax.transAxes,
            weight='normal', fontsize=FIGURE_FONT_SIZE, va='bottom')


def toy_hit(p, h=3):
    mass = np.array([1., 0., 0., 0., 0.])
    hit = 0.
    for _ in range(h + 1):
        hit += mass[3]
        mass[3] = 0.
        mass = mass @ p
    return hit


def teaching_example():
    # s=0, a=1, b=2, t=3, d=4; d is a failure state.
    p = np.zeros((5, 5))
    p[0, 1:3] = [.6, .4]
    p[1, [1, 3, 4]] = [.5, .25, .25]
    p[2, 3] = 1.
    base = toy_hit(p)
    assert abs(base - .625) < 1e-14
    values = []
    for node, current in [(1, .48), (2, .64)]:
        block = p.copy(); block[node] = 0.
        avoid = p.copy(); avoid[node] = 0.; avoid[:, node] = 0.
        strength = avoid.sum(axis=1)
        avoid = np.divide(avoid, strength[:, None], out=np.zeros_like(avoid),
                          where=strength[:, None] > 0)
        values.append([current, 1-toy_hit(block)/base, 1-toy_hit(avoid)/base])
    assert np.allclose(values, [[.48, .36, -.60], [.64, .64, .40]])
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.8),
                            gridspec_kw={'width_ratios': [1.15, 1]})
    fig.subplots_adjust(bottom=.28, wspace=.5)
    ax = axes[0]
    xy = {0: (0., 0.), 1: (1.4, .7), 2: (1.4, -.8),
          3: (3., 0.), 4: (2.9, 1.5)}
    for u, v, label, offset in [(0,1,'0.6',(-.1,.13)), (0,2,'0.4',(-.1,-.15)),
        (1,3,'0.25',(.05,.08)), (1,4,'0.25',(.05,.11)),
        (2,3,'1',(.08,-.1))]:
        a, b = xy[u], xy[v]
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12,
            color='#6B7784', lw=1.4, shrinkA=11, shrinkB=11))
        ax.text((a[0]+b[0])/2+offset[0], (a[1]+b[1])/2+offset[1],
                label, fontsize=FIGURE_FONT_SIZE, ha='center')
    ax.add_patch(FancyArrowPatch((1.18,.83),(1.61,.83),
        connectionstyle='arc3,rad=-2.2', arrowstyle='-|>', mutation_scale=12,
        color='#6B7784', lw=1.4))
    ax.text(1.4,1.38,'0.5',ha='center',fontsize=FIGURE_FONT_SIZE)
    for node, label in enumerate(['s', 'a', 'b', 't', 'd']):
        color = '#DAE7F1' if node not in (3,4) else ('#BEE2D7' if node==3 else '#E8E8E8')
        ax.add_patch(Circle(xy[node],.17,fc=color,ec='#43515E',lw=1))
        ax.text(*xy[node], label, ha='center', va='center', fontsize=FIGURE_FONT_SIZE)
    ax.set(xlim=(-.3,3.35), ylim=(-1.2,1.85), aspect='equal')
    ax.axis('off'); panel(ax,'a')
    ax = axes[1]
    labels = ['Expected visits', 'Output block', 'Structural removal']
    colors = ['#728A99','#3264A8','#BA642A']
    for k in range(3):
        ax.bar(np.arange(2)+(k-1)*.23, np.array(values)[:,k], width=.22,
               color=colors[k],label=labels[k],hatch=['','', '//'][k],
               edgecolor='white',linewidth=.5)
    ax.axhline(0, color='#59636C',lw=.8)
    ax.set(xticks=[0,1],xticklabels=['a','b'],xlabel='Neuron',
           ylabel='Normalized measure',ylim=(-.72,.78))
    panel(ax,'b')
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',
               ncol=3,bbox_to_anchor=(.5,-.01),frameon=False,fontsize=FIGURE_FONT_SIZE)
    finish(fig,'Fig1_method')


def ranking():
    primary = pd.read_csv(TABLES/'all_neuron_primary.csv')
    primary = primary.loc[primary.block_rank.notna()].sort_values('block_rank')
    top = primary.head(20).iloc[::-1]
    fig, axes = plt.subplots(1,2,figsize=(7.1,5.6),
                             gridspec_kw={'width_ratios':[1.3,1]})
    fig.subplots_adjust(wspace=.66,bottom=.19)
    ax=axes[0]
    y=np.arange(len(top)); x=top.block_effect.to_numpy()*100
    colors=[COLORS.get(t,'#A8B1B8') for t in top.cell_type]
    ax.barh(y,x,color=colors,height=.72)
    err=np.vstack([x-top.ci_low.to_numpy()*100,top.ci_high.to_numpy()*100-x])
    ax.errorbar(x,y,xerr=err,fmt='none',ecolor='#333333',capsize=2,lw=.65)
    ax.set(yticks=y,yticklabels=[f'{r.cell_type} ({int(r.bodyId)})' for r in top.itertuples()],
           xlabel='Output-block effect (%)')
    ax.tick_params(axis='y',labelsize=FIGURE_FONT_SIZE); panel(ax,'a')
    robust=pd.read_csv(TABLES/'all_neuron_robustness.csv.gz')
    featured=robust[robust.bodyId.isin(FEATURED)]
    ax=axes[1]
    keys=[('uniform',20),('uniform',50),('uniform',100),
          ('early_visual',20),('early_visual',50),('early_visual',100)]
    matrix=np.array([[featured.loc[(featured.bodyId==b)&(featured.source==s)&
                       (featured.horizon==h),'block_rank'].iloc[0] for s,h in keys]
                       for b in FEATURED])
    im=ax.imshow(matrix,aspect='auto',cmap='Blues_r',vmin=1,vmax=max(25,matrix.max()))
    for i in range(len(FEATURED)):
        for j in range(6):
            ax.text(j,i,str(int(matrix[i,j])),ha='center',va='center',fontsize=FIGURE_FONT_SIZE,
                    color='white' if matrix[i,j] < .4*max(25,matrix.max()) else '#26303A')
    names=primary.set_index('bodyId').loc[FEATURED,'cell_type'].tolist()
    ax.set(yticks=np.arange(len(names)),yticklabels=names,xticks=np.arange(6),
        xticklabels=['U20','U50','U100','V20','V50','V100'])
    ax.tick_params(axis='x',rotation=45); ax.set_xlabel('Source and step budget')
    panel(ax,'b')
    cb=fig.colorbar(im,ax=ax,fraction=.055,pad=.04);cb.set_label('Rank')
    finish(fig,'Fig2_neuron_effects')


def spatial():
    edges=pd.read_csv(TABLES/'successful_current_top3500_edges.csv')
    meta=pd.read_csv(TABLES/'node_metadata.csv')
    targets=pd.read_csv(TABLES/'target_metadata.csv')
    fig, axes=plt.subplots(1,2,figsize=(7.1,4.2))
    fig.subplots_adjust(bottom=.30,wspace=.6)
    from matplotlib.collections import LineCollection
    for j,(ax,vertical) in enumerate(zip(axes,['y','z'])):
        ax.scatter(meta.x/1000,meta[vertical]/1000,s=.5,color='#AEB9C2',alpha=.22)
        # Figure source columns are read from the numerical stage.
        seg=np.stack([edges[['pre_x',f'pre_{vertical}']].to_numpy(),
                      edges[['post_x',f'post_{vertical}']].to_numpy()],axis=1)/1000
        ax.add_collection(LineCollection(seg,color='#506D83',linewidths=.16,alpha=.13))
        ax.scatter(targets.x/1000,targets[vertical]/1000,s=22,marker='D',c='#B33345',
                   linewidths=.4,edgecolors='white',label='Descending targets',zorder=4)
        for body in [10051,10764]:
            r=meta.loc[meta.bodyId.eq(body)].iloc[0]
            ax.scatter([r.x/1000],[r[vertical]/1000],s=42,marker='*' if body==10051 else 'o',
                       color=COLORS[r.cell_type],edgecolor='white',linewidth=.5,label=r.cell_type,zorder=5)
        ax.set(xlabel='Soma x\n(10³ coordinate units)',ylabel=f'Soma {vertical}\n(10³ coordinate units)')
        ax.set_aspect('equal',adjustable='datalim');panel(ax,'ab'[j])
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,
               bbox_to_anchor=(.5,-.015),frameon=False,fontsize=FIGURE_FONT_SIZE)
    finish(fig,'FigS1_spatial')


def target_comparison():
    reference=pd.read_csv(TABLES/'reference_candidate_summary.csv')
    avoidance=pd.read_csv(TABLES/'structural_avoidance.csv')
    primary=pd.read_csv(TABLES/'all_neuron_primary.csv').set_index('bodyId')
    data=reference.merge(avoidance[['bodyId','avoidance_effect']],on='bodyId',validate='one_to_one')
    featured=data.set_index('bodyId').loc[FEATURED].iloc[::-1]
    fig,axes=plt.subplots(1,2,figsize=(7.1,4.4),gridspec_kw={'width_ratios':[1.1,1]})
    fig.subplots_adjust(wspace=.7,bottom=.30)
    ax=axes[0]
    for y,(body,r) in enumerate(featured.iterrows()):
        color=COLORS[r.cell_type]
        ax.plot([100*r.reference_q05,100*r.reference_q95],[y+.12]*2,
                color='#ADB6BE',lw=4,solid_capstyle='round')
        ax.scatter([100*r.reference_median],[y+.12],s=21,color='#5D6A74',marker='s',zorder=3)
        m=primary.loc[body]
        ax.errorbar([100*r.block_effect],[y-.12],
             xerr=[[100*(r.block_effect-m.ci_low)],[100*(m.ci_high-r.block_effect)]],
             fmt='o',color=color,ecolor=color,capsize=2,ms=4,lw=.9,zorder=4)
    ax.set(yticks=np.arange(len(featured)),
        yticklabels=[f'{r.cell_type} ({int(body)})' for body,r in featured.iterrows()],
        xlabel='Output-block effect (%)',ylim=(-.6,len(featured)-.4))
    ax.tick_params(axis='y',labelsize=FIGURE_FONT_SIZE);panel(ax,'a')
    ax=axes[1]
    ax.axhline(0,color='#8A9299',lw=.7,ls='--')
    ax.axvline(1,color='#8A9299',lw=.7,ls='--')
    other=data[~data.bodyId.isin(FEATURED)]
    ax.scatter(other.enrichment_ratio,100*other.avoidance_effect,color='#ADB6BE',s=22,edgecolor='white',lw=.4)
    label_positions={10051:(.15,1.45),10764:(3.55,4.35),
                     12236:(3.55,.55),10231:(2.8,-1.35),
                     16474:(3.3,2.25),11169:(.05,2.65)}
    for body in FEATURED:
        r=data.loc[data.bodyId.eq(body)].iloc[0]
        ax.scatter([r.enrichment_ratio],[100*r.avoidance_effect],s=31,
                   color=COLORS[r.cell_type],edgecolor='white',lw=.5,zorder=4)
        ax.annotate(r.cell_type,(r.enrichment_ratio,100*r.avoidance_effect),
                    xytext=label_positions[body],textcoords='data',fontsize=FIGURE_FONT_SIZE,
                    va='center',ha='left',arrowprops=dict(arrowstyle='-',color='#7D858D',
                    lw=.65,shrinkA=3,shrinkB=4),bbox=dict(facecolor='white',edgecolor='none',pad=.1),zorder=5)
    ax.set(xlabel='Observed / reference median',ylabel='Structural-removal effect (%)',
           xlim=(-.15,7.4),ylim=(-4,4.95))
    panel(ax,'b')
    handles=[Line2D([],[],marker='o',ls='none',color='#3264A8',label='Observed effect (95% interval)'),
             Line2D([],[],marker='s',lw=4,color='#ADB6BE',markerfacecolor='#5D6A74',
                    markeredgecolor='#5D6A74',label='Reference median (5–95% range)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.015),ncol=1,
               frameon=False,fontsize=FIGURE_FONT_SIZE)
    finish(fig,'Fig3_target_comparison')


def graph_sensitivity():
    summary=pd.read_csv(TABLES/'graph_sensitivity_summary.csv')
    featured=pd.read_csv(TABLES/'graph_sensitivity_featured.csv')
    families=['unperturbed_sampling','weight_noise','synapse_thinning','edge_threshold']
    names=['Sampling','Weights','Thinning','Threshold']
    colors=['#5E6D77','#3264A8','#008577','#BA642A']
    fig=plt.figure(figsize=(7.1,5.8))
    grid=fig.add_gridspec(2,2,height_ratios=[1,1.35],hspace=.75,wspace=.65)
    axes=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,:])]
    fig.subplots_adjust(bottom=.23)
    for ax,value,ylabel,letter in zip(axes[:2],['spearman_effect','top20_overlap'],
                  ['Effect-rank correlation','Top-20 overlap'],['a','b']):
        for j,(family,color) in enumerate(zip(families,colors)):
            vals=summary.loc[summary.family.eq(family),value].to_numpy()
            # Symmetric deterministic jitter separates repeated measurements.
            x=j+np.linspace(-.12,.12,len(vals))
            ax.scatter(x,vals,s=16,c=color,alpha=.8,edgecolors='none')
            ax.plot([j-.20,j+.20],[np.median(vals)]*2,color=color,lw=1.8)
        ax.set(xticks=range(4),xticklabels=names,ylabel=ylabel)
        ax.tick_params(axis='x',rotation=20)
        if value=='top20_overlap':ax.set(ylim=(0,21),yticks=[0,5,10,15,20])
        else:ax.set(ylim=(0,1.03))
        panel(ax,letter)
    ax=axes[2]
    primary=pd.read_csv(TABLES/'all_neuron_primary.csv').set_index('bodyId')
    for j,(family,color) in enumerate(zip(families,colors)):
        selected=featured.loc[featured.family.eq(family)&featured.bodyId.isin(FEATURED)]
        grouped=selected.groupby('bodyId')['rank']
        for k,body in enumerate(FEATURED):
            values=grouped.get_group(body)
            x=k+(j-1.5)*.16
            valid=values.dropna()
            if len(valid):
                ax.plot([x,x],[valid.min(),valid.max()],color=color,lw=.9)
                if values.isna().any():
                    ax.scatter(np.repeat(x,len(valid)),valid,color=color,s=19,marker=['o','s','^','D'][j],zorder=3)
                else:
                    ax.scatter([x],[valid.median()],color=color,s=19,marker=['o','s','^','D'][j],zorder=3)
            if values.isna().any():
                ax.scatter([x],[50000],color=color,s=30,marker='x',lw=1.1,zorder=4)
    for k,body in enumerate(FEATURED):
        ax.plot([k-.36,k+.36],[primary.loc[body,'block_rank']]*2,color='#2A3036',lw=.6,ls=':')
    ax.set(yscale='log',xticks=range(6),xticklabels=primary.loc[FEATURED,'cell_type'],
           ylabel='Neuron rank',xlim=(-.6,5.6));ax.invert_yaxis()
    ax.set_yticks([1,10,100,1000,10000,50000]);ax.set_yticklabels(['1','10','100','1,000','10,000','No output'])
    panel(ax,'c')
    handles=[Line2D([],[],marker=['o','s','^','D'][i],color=colors[i],ls='none',label=names[i]) for i in range(4)]
    handles.append(Line2D([],[],marker='x',color='#BA642A',ls='none',label='No surviving output'))
    fig.legend(handles=handles,loc='lower center',ncol=3,
               bbox_to_anchor=(.5,-.01),frameon=False,fontsize=FIGURE_FONT_SIZE)
    finish(fig,'Fig4_graph_sensitivity')


def combined_blocks():
    cumulative=pd.read_csv(TABLES/'cumulative_output_failure.csv')
    pairs=pd.read_csv(TABLES/'pairwise_overlap_top20.csv')
    primary=pd.read_csv(TABLES/'all_neuron_primary.csv').sort_values('block_rank').head(20)
    bodies=primary.bodyId.tolist();names=primary.cell_type.tolist()
    matrix=np.full((20,20),np.nan)
    index={body:i for i,body in enumerate(bodies)}
    for row in pairs.itertuples():
        i,j=index[row.bodyId_i],index[row.bodyId_j]
        matrix[i,j]=matrix[j,i]=row.covariance*100
    fig,axes=plt.subplots(1,2,figsize=(7.1,4.4),gridspec_kw={'width_ratios':[1,1.2]})
    fig.subplots_adjust(bottom=.29,wspace=.65)
    ax=axes[0]
    ax.plot(cumulative.k,cumulative.effect*100,'o-',color='#3264A8',lw=1.3,ms=3,label='Measured union effect')
    ax.fill_between(cumulative.k,cumulative.ci_low*100,cumulative.ci_high*100,color='#3264A8',alpha=.18)
    ax.plot(cumulative.k,cumulative.independence_benchmark*100,'--',color='#A16637',lw=1.2,label='Independent visitation')
    ax.set(xscale='log',xlabel='Number of blocked neurons, k',ylabel='Output-block effect (%)',ylim=(0,101))
    ax.set_xticks([1,10,100,1000]);ax.set_xticklabels(['1','10','100','1,000']);panel(ax,'a')
    ax=axes[1]
    bound=max(abs(np.nanmin(matrix)),abs(np.nanmax(matrix)))
    im=ax.imshow(matrix,cmap='RdBu_r',norm=TwoSlopeNorm(vcenter=0,vmin=-bound,vmax=bound),interpolation='none')
    # Rank labels retain legibility; identities are shared with the top-20 plot.
    ax.set(xticks=[0,4,9,14,19],xticklabels=['1','5','10','15','20'],
           yticks=[0,4,9,14,19],yticklabels=['1','5','10','15','20'],
           xlabel='Primary neuron rank',ylabel='Primary neuron rank')
    cb=fig.colorbar(im,ax=ax,fraction=.05,pad=.035)
    cb.set_label('Joint visitation −\nindependent product (pp)',fontsize=FIGURE_FONT_SIZE)
    panel(ax,'b')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,
               bbox_to_anchor=(.5,-.005),frameon=False,fontsize=FIGURE_FONT_SIZE)
    finish(fig,'Fig6_combined_blocks')


def current_validation():
    validation=pd.read_csv(TABLES/'exact_validation.csv')
    current=pd.read_csv(TABLES/'current_node_aggregation.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.1,4.1))
    fig.subplots_adjust(bottom=.3,wspace=.7)
    ax=axes[0]
    x=100*validation.exact_block_effect.to_numpy();y=100*validation.mc_block_effect.to_numpy()
    ax.errorbar(x,y,yerr=np.vstack([y-100*validation.ci_low,100*validation.ci_high-y]),
                fmt='o',ms=2.5,color='#6E818E',ecolor='#ADB9C1',lw=.6,capsize=1)
    maximum=max(x.max(),y.max())*1.06;ax.plot([0,maximum],[0,maximum],ls='--',color='#6F7478',lw=.8)
    ax.set(xlim=(0,maximum),ylim=(0,maximum),xlabel='Exact output-block effect (%)',ylabel='Path-estimated effect (%)')
    panel(ax,'a')
    ax=axes[1]
    positive=current.loc[current.outgoing_current_given_success.gt(0)&current.block_effect_mc.gt(0)]
    ax.hexbin(positive.block_effect_mc,positive.outgoing_current_given_success,
              xscale='log',yscale='log',gridsize=37,mincnt=1,bins='log',cmap='Greys',linewidths=0)
    ax.plot([1e-5,.2],[1e-5,.2],ls='--',color='#6F7478',lw=.8)
    for body in FEATURED:
        r=current.loc[current.bodyId.eq(body)].iloc[0]
        ax.scatter([r.block_effect_mc],[r.outgoing_current_given_success],s=25,
                   color=COLORS[r.cell_type],edgecolors='white',lw=.4,label=r.cell_type,zorder=4)
    ax.set(xlabel='Output-block probability',ylabel='Expected visits on\nsuccessful paths')
    panel(ax,'b')
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=3,
               bbox_to_anchor=(.5,-.03),frameon=False,fontsize=FIGURE_FONT_SIZE,columnspacing=1.2)
    finish(fig,'FigS2_current_validation')


def target_dependence():
    endpoints=pd.read_csv(TABLES/'endpoint_specific_effects.csv.gz')
    endpoints=endpoints.loc[endpoints.source.eq('uniform')&endpoints.horizon.eq(50)&endpoints.bodyId.isin(FEATURED)]
    # Aggregate endpoints of the same type from actual hit counts, rather than
    # averaging conditional probabilities from differently frequent endpoints.
    endpoints['visited_hits']=endpoints.block_effect_given_endpoint*endpoints.endpoint_hits
    grouped=endpoints.groupby(['bodyId','cell_type','endpoint_type'],as_index=False).agg(
         endpoint_hits=('endpoint_hits','sum'),visited_hits=('visited_hits','sum'))
    grouped['effect']=grouped.visited_hits/grouped.endpoint_hits
    type_order=endpoints.drop_duplicates('endpoint_bodyId').groupby('endpoint_type').endpoint_hits.sum().sort_values(ascending=False).index.tolist()
    values=grouped.pivot(index='bodyId',columns='endpoint_type',values='effect').reindex(index=FEATURED,columns=type_order)*100
    omitted_path=TABLES/'leave_one_target_type_out_all_neurons.csv.gz'
    fig,axes=plt.subplots(1,2,figsize=(7.1,4.8),gridspec_kw={'width_ratios':[1.35,1]})
    fig.subplots_adjust(wspace=.72,bottom=.34)
    ax=axes[0];im=ax.imshow(values.to_numpy(),aspect='auto',cmap='Blues',vmin=0)
    primary=pd.read_csv(TABLES/'all_neuron_primary.csv').set_index('bodyId')
    ax.set(yticks=range(6),yticklabels=primary.loc[FEATURED,'cell_type'],xticks=range(len(type_order)),xticklabels=type_order)
    ax.tick_params(axis='x',rotation=75,labelsize=FIGURE_FONT_SIZE)
    plt.setp(ax.get_xticklabels(),ha='right',rotation_mode='anchor')
    ax.set_xlabel('First-hit target type')
    cb=fig.colorbar(im,ax=ax,fraction=.05,pad=.03)
    cb.set_label('Block effect conditional\non endpoint (%)',fontsize=FIGURE_FONT_SIZE)
    panel(ax,'a');ax=axes[1]
    if omitted_path.exists():
        omitted=pd.read_csv(omitted_path)
        for j,body in enumerate(FEATURED):
            subset=omitted.loc[omitted.bodyId.eq(body)]
            vals=subset.block_effect.to_numpy()*100
            ax.scatter(j+np.linspace(-.13,.13,len(vals)),vals,s=13,color=COLORS[primary.loc[body,'cell_type']],alpha=.7)
            ax.plot([j-.23,j+.23],[100*primary.loc[body,'block_effect']]*2,color='#2B3339',lw=1)
        ax.set(xticks=range(6),xticklabels=primary.loc[FEATURED,'cell_type'],
              ylabel='Output-block effect (%)',xlabel='Neuron')
        ax.tick_params(axis='x',rotation=45)
    else:
        # This alternative is fully data-driven while the leave-type analysis runs.
        shares=endpoints.drop_duplicates('endpoint_bodyId').groupby('endpoint_type').endpoint_hits.sum().reindex(type_order)
        ax.barh(np.arange(len(shares)),100*shares/shares.sum(),color='#8198A7')
        ax.set(yticks=np.arange(len(shares)),yticklabels=type_order,xlabel='Successful paths ending in type (%)')
        ax.invert_yaxis()
    panel(ax,'b');finish(fig,'FigS3_target_dependence')


def matching():
    balance=pd.read_csv(TABLES/'reference_matching_balance_k5.csv')
    sensitivity=pd.read_csv(TABLES/'reference_matching_sensitivity.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.1,4.1))
    fig.subplots_adjust(wspace=.75,bottom=.31)
    ax=axes[0]
    labels={'in_degree':'In-degree','out_degree':'Out-degree','in_strength':'In-strength',
            'out_strength':'Out-strength','x':'Soma x','y':'Soma y','z':'Soma z'}
    balance=balance.iloc[::-1]
    ax.barh(np.arange(len(balance)),balance.absolute_mean_difference,color='#8198A7',height=.65)
    ax.axvline(.1,color='#79828A',lw=.8,ls='--')
    ax.set(yticks=np.arange(len(balance)),yticklabels=[labels.get(c,c) for c in balance.covariate],
           xlabel='Absolute standardized\nmean difference');panel(ax,'a')
    ax=axes[1]
    selected=sensitivity[sensitivity.bodyId.isin(FEATURED)]
    for body in FEATURED:
        subset=selected.loc[selected.bodyId.eq(body)].sort_values('neighborhood')
        ax.plot(subset.neighborhood,subset.enrichment_ratio,'o-',color=COLORS[subset.cell_type.iloc[0]],
                ms=3,lw=1,label=subset.cell_type.iloc[0])
    ax.axhline(1,color='#79828A',lw=.8,ls='--')
    ax.set(xlabel='Nearest-neighbor pool size',ylabel='Observed / reference median',xticks=sorted(selected.neighborhood.unique()))
    panel(ax,'b')
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=3,
               bbox_to_anchor=(.5,-.025),frameon=False,fontsize=FIGURE_FONT_SIZE,columnspacing=1.2)
    finish(fig,'FigS4_matching')


def graded_and_types():
    graded=pd.read_csv(TABLES/'graded_failure.csv')
    types=pd.read_csv(TABLES/'type_level_effects.csv')
    primary=pd.read_csv(TABLES/'all_neuron_primary.csv').set_index('bodyId')
    types=types.loc[types.source.eq('uniform')&types.horizon.eq(50)].set_index('cell_type')
    fig,axes=plt.subplots(1,2,figsize=(7.1,4.2));fig.subplots_adjust(bottom=.32,wspace=.65)
    ax=axes[0]
    for body in FEATURED:
        subset=graded.loc[graded.bodyId.eq(body)].sort_values('failure_probability')
        ax.errorbar(subset.failure_probability,subset.effect*100,yerr=subset.mc_se*196,
                    fmt='o-',ms=3,lw=1,color=COLORS[subset.cell_type.iloc[0]],label=subset.cell_type.iloc[0])
    ax.set(xlabel='Failure probability per visit',ylabel='Output-block effect (%)',xticks=[0,.25,.5,.75,1],xlim=(0,1.03))
    panel(ax,'a');ax=axes[1]
    y=np.arange(6)
    individual=primary.loc[FEATURED]
    whole=types.loc[individual.cell_type]
    ax.barh(y-.16,individual.block_effect*100,height=.3,color='#3264A8',label='Individual body')
    ax.barh(y+.16,whole.block_effect*100,height=.3,color='#BA642A',label='All bodies of type')
    ax.set(yticks=y,yticklabels=[f'{name} (n={int(row.neurons_in_type)})' for name,row in whole.iterrows()],
           xlabel='Output-block effect (%)');ax.invert_yaxis();panel(ax,'b')
    handles=[Line2D([],[],marker='o',ls='-',color=COLORS[t],label=t) for t in individual.cell_type]
    handles.extend([plt.Rectangle((0,0),1,1,color='#3264A8',label='Individual body'),
                    plt.Rectangle((0,0),1,1,color='#BA642A',label='All bodies of type')])
    fig.legend(handles=handles,loc='lower center',ncol=4,bbox_to_anchor=(.5,-.05),frameon=False,fontsize=FIGURE_FONT_SIZE)
    finish(fig,'FigS5_graded_and_types')


def boundary_condition(exclude_target_sources=False, stem='Fig5_boundary'):
    comparison=pd.read_csv(TABLES/'boundary_candidate_comparison.csv').set_index('bodyId').loc[FEATURED]
    with (TABLES/'boundary_summary.json').open() as handle:summary=json.load(handle)
    # Remove zero-step target starts from both source distributions. This is
    # equivalent to normalizing uniform source mass over non-target nodes.
    baseline=pd.read_csv(TABLES/'baselines.csv')
    closed=float(baseline.loc[baseline.source.eq('uniform')&baseline.horizon.eq(50),'exact_hit'].iloc[0])
    zero=summary['zero_step_success_mass']
    if exclude_target_sources:
        hits=np.array([(closed-zero)/(1-zero),(summary['hit_exact']-zero)/(1-zero)])*100
    else:
        hits=np.array([closed,summary['hit_exact']])*100
    fig,axes=plt.subplots(1,3,figsize=(7.1,3.9),gridspec_kw={'width_ratios':[.8,1.35,1]})
    fig.subplots_adjust(wspace=.85,bottom=.32)
    ax=axes[0]
    ax.plot([0,1],hits,color='#A7B1B9',lw=.9,zorder=1)
    ax.scatter([0],[hits[0]],s=28,c='#3264A8',marker='o',zorder=3)
    ax.scatter([1],[hits[1]],s=30,c='#BA642A',marker='^',zorder=3)
    ax.set(yscale='log',xticks=[0,1],xticklabels=['Retained','Budget'],xlim=(-.3,1.3),
           ylabel='Target hit probability (%)');ax.tick_params(axis='x',rotation=40)
    panel(ax,'a')
    y=np.arange(6);ax=axes[1]
    if exclude_target_sources:
        old=comparison.closed_block_exact_excluding_target_sources.to_numpy()*100
        new=comparison.boundary_block_exact_excluding_target_sources.to_numpy()*100
    else:
        old=comparison.closed_block_exact.to_numpy()*100
        new=comparison.boundary_block_exact.to_numpy()*100
    for k in range(6):ax.plot([new[k],old[k]],[k,k],lw=.9,color='#A7B1B9')
    ax.scatter(old,y,s=23,c='#3264A8',marker='o',label='Route-conserving normalization',zorder=3)
    ax.scatter(new,y,s=25,c='#BA642A',marker='^',label='Output-budget loss',zorder=3)
    ax.set(xscale='log',yticks=y,yticklabels=comparison.cell_type,
           xlabel='Exact output-block\neffect (%)',ylim=(5.5,-.5))
    ax.set_xticks([.001,.1,10]);ax.set_xticklabels(['0.001','0.1','10'])
    panel(ax,'b')
    ax=axes[2]
    time_path=TABLES/'boundary_first_hit_times.csv'
    if exclude_target_sources and time_path.exists():
        times=pd.read_csv(time_path)
        times=times.loc[times.step.gt(0)]
        for column,color in [('closed_hit_mass','#3264A8'),('boundary_hit_mass','#BA642A')]:
            masses=times[column].to_numpy()
            ax.step(np.r_[0,times.step.to_numpy()],np.r_[0,np.cumsum(masses)/masses.sum()],
                    where='post',color=color,lw=1.2)
        ax.set(xlabel='First-hit step',ylabel='Cumulative fraction',ylim=(0,1.02),xlim=(0,50),xticks=[0,25,50])
    else:
        retention=comparison.output_survival_probability.to_numpy()*100
        for k,value in enumerate(retention):ax.plot([.1,value],[k,k],lw=1,color='#B5BEC5')
        ax.scatter(retention,y,s=23,c='#657D8C',zorder=3)
        ax.set(xscale='log',yticks=y,yticklabels=[],ylim=(5.5,-.5),
               xlabel='Output budget\nretained (%)',xlim=(.1,100))
        ax.set_xticks([.1,1,10,100]);ax.set_xticklabels(['0.1','1','10','100'])
    panel(ax,'c')
    fig.legend(*axes[1].get_legend_handles_labels(),loc='lower center',ncol=2,
               bbox_to_anchor=(.5,-.04),frameon=False,fontsize=FIGURE_FONT_SIZE)
    finish(fig,stem)


def main():
    global TABLES, FIGURES
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables-dir',type=Path,default=TABLES)
    parser.add_argument('--figures-dir',type=Path,default=FIGURES)
    parser.add_argument('--only',nargs='*',help='Selected figure stems; default generates all available figures.')
    args=parser.parse_args()
    TABLES,FIGURES=args.tables_dir,args.figures_dir
    jobs=[('Fig1_method',teaching_example,[]),
       ('Fig2_neuron_effects',ranking,['all_neuron_primary.csv','all_neuron_robustness.csv.gz']),
       ('Fig3_target_comparison',target_comparison,['reference_candidate_summary.csv','structural_avoidance.csv']),
       ('Fig4_graph_sensitivity',graph_sensitivity,['graph_sensitivity_summary.csv','graph_sensitivity_featured.csv']),
       ('Fig5_boundary',boundary_condition,['boundary_candidate_comparison.csv','boundary_summary.json']),
       ('Fig6_combined_blocks',combined_blocks,['cumulative_output_failure.csv','pairwise_overlap_top20.csv']),
       ('FigS1_spatial',spatial,['successful_current_top3500_edges.csv']),
       ('FigS2_current_validation',current_validation,['exact_validation.csv','current_node_aggregation.csv']),
       ('FigS3_target_dependence',target_dependence,['endpoint_specific_effects.csv.gz']),
       ('FigS4_matching',matching,['reference_matching_balance_k5.csv','reference_matching_sensitivity.csv']),
       ('FigS5_graded_and_types',graded_and_types,['graded_failure.csv','type_level_effects.csv']),
       ('FigS6_boundary_condition',lambda:boundary_condition(True,'FigS6_boundary_condition'),
         ['boundary_candidate_comparison.csv','boundary_summary.json'])]
    for name,make,needed in jobs:
        if args.only and name not in args.only:continue
        if not all((TABLES/path).exists() for path in needed):
            print(f'Waiting for numerical inputs: {name}',flush=True);continue
        make();print(f'Created {name}',flush=True)


if __name__=='__main__':
    main()
