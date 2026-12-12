#!/usr/bin/env python3
"""Run coordinate-independent regional and CNS structural-access analyses."""
from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from route_interception import transition,backward,endpoint_probabilities,sample_successful,wilson

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results';DATA=ROOT/'data';REFERENCE=ROOT.parent/'regional_reference'
TARGETS=pd.read_csv(REFERENCE/'tables/targets.csv').bodyId.to_numpy()
FEATURED=np.array([10051,10764,12236,10231,16474,11169])


def dump(path,x):path.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def load(label):
    d=DATA/label
    return pd.read_parquet(d/'nodes.parquet'),sparse.load_npz(d/'weights.npz')


def uniform(n,excluded,subset=None):
    keep=np.ones(n,bool) if subset is None else np.asarray(subset,bool).copy()
    keep[np.asarray(excluded,int)]=False
    if not keep.any():raise ValueError('No sources')
    return keep/keep.sum()


def indices(nodes,ids):
    ix=pd.Index(nodes.bodyId).get_indexer(ids)
    if np.any(ix<0):raise ValueError(f'Missing body IDs {np.asarray(ids)[ix<0]}')
    return ix


def early_visual(nodes):
    # Both historical labels R1-6 and current labels R1-R6 are accepted.
    return nodes.cell_type.str.match(r'^(?:R1-?R?6|R7|R8|L[1-5])(?:$|[_-])',case=False).to_numpy()


def condition(label,nodes,W,targets,rule='closed',horizon=50,draws=200000,seed=12122026,
              source_mask=None,exclude_sources=None,exact_top=12):
    dest=OUT/label;dest.mkdir(parents=True,exist_ok=True)
    p=transition(W,nodes.output_budget if rule=='budget' else None)
    excluded=targets if exclude_sources is None else np.union1d(targets,exclude_sources)
    mu=uniform(len(nodes),excluded,source_mask)
    type_codes,types=pd.factorize(nodes.cell_type,sort=True)
    counts=[];type_counts=[];ep_counts=[];lengths=[];start=time.time()
    for rep in range(2):
        success,res=sample_successful(p,targets,mu,horizon,draws//2,seed+rep,
            type_codes.astype(np.int32),len(types))
        counts.append(res[0]);type_counts.append(res[1]);ep_counts.append(res[2]);lengths.append(res[3])
    count=sum(counts);draws=2*(draws//2);effect=count/draws
    graph_strength=np.asarray(W.sum(axis=1)).ravel()
    mask=np.ones(len(nodes),bool);mask[targets]=False;mask &= graph_strength>0
    rank=np.full(len(nodes),np.nan);order=np.flatnonzero(mask)[np.argsort(-effect[mask],kind='stable')]
    rank[order]=np.arange(1,len(order)+1)
    f=nodes.drop(columns=['soma_location'],errors='ignore').copy()
    f['graph_out_strength']=graph_strength
    f['visit_count']=count;f['draws_successful']=draws;f['effect_mc']=effect
    f['ci_low'],f['ci_high']=wilson(count,draws)
    f['rank_mc']=rank;f['replicate1_effect']=counts[0]/(draws//2);f['replicate2_effect']=counts[1]/(draws//2)
    f.to_csv(dest/'all_neurons.csv.gz',index=False)
    q=endpoint_probabilities(p,targets,mu,horizon)
    np.testing.assert_allclose(q.sum(),success,rtol=1e-11,atol=1e-14)
    ep=nodes.iloc[targets][['bodyId','cell_type','instance','in_strength','out_strength']].copy()
    ep['hit_probability']=q;ep['share_of_success']=q/success
    ep['sampled_successes']=sum(ep_counts)[targets]
    ep.to_csv(dest/'per_target.csv',index=False)
    panel=np.unique(np.r_[order[:exact_top],indices(nodes,FEATURED)])
    rows=[];eprows=[]
    for idx in panel:
        if idx in targets:continue
        after=endpoint_probabilities(p,targets,mu,horizon,blocked=[idx])
        delta=q-after
        rows.append(dict(bodyId=int(nodes.bodyId.iloc[idx]),cell_type=nodes.cell_type.iloc[idx],
            rank_mc=float(rank[idx]) if np.isfinite(rank[idx]) else None,
            effect_exact=float(delta.sum()/success),effect_mc=float(effect[idx]),
            ci_low=float(f.ci_low.iloc[idx]),ci_high=float(f.ci_high.iloc[idx]),
            absolute_loss=float(delta.sum()),baseline=success,
            in_strength=float(nodes.in_strength.iloc[idx]),out_strength=float(nodes.out_strength.iloc[idx]),
            output_retained_fraction=float(nodes.output_retained_fraction.iloc[idx])))
        for e,t in enumerate(targets):
            eprows.append(dict(candidate_bodyId=int(nodes.bodyId.iloc[idx]),candidate_type=nodes.cell_type.iloc[idx],
                target_bodyId=int(nodes.bodyId.iloc[t]),target_type=nodes.cell_type.iloc[t],
                endpoint_first_hit_probability=float(q[e]),loss_probability=float(delta[e]),
                loss_given_endpoint=float(delta[e]/q[e]) if q[e]>0 else None,
                fraction_of_candidate_loss=float(delta[e]/delta.sum()) if delta.sum()>0 else None))
    exact=pd.DataFrame(rows).sort_values('effect_exact',ascending=False)
    exact.to_csv(dest/'selected_exact.csv',index=False)
    pd.DataFrame(eprows).to_csv(dest/'candidate_per_target_exact.csv',index=False)
    tf=pd.DataFrame({'cell_type':types,'effect_mc':sum(type_counts)/draws})
    tf.to_csv(dest/'type_union_effects.csv',index=False)
    correlations=[]
    for feature in ['in_strength','out_strength','in_degree','out_degree']:
        val=spearmanr(f.loc[mask,feature],effect[mask])
        feature_order=np.flatnonzero(mask)[np.argsort(-f.loc[mask,feature].to_numpy(),kind='stable')]
        correlations.append(dict(feature=feature,spearman=float(val.statistic),
            top20_overlap=int(len(set(order[:20]) & set(feature_order[:20]))),eligible=int(mask.sum())))
    pd.DataFrame(correlations).to_csv(dest/'local_feature_comparison.csv',index=False)
    # Disagreement demonstrates different quantities, not predictive superiority.
    strength_order=np.flatnonzero(mask)[np.argsort(-nodes.in_strength.to_numpy()[mask],kind='stable')]
    n_top=20;blocks=[]
    for name,chosen in [('route_interception',order[:n_top]),('in_strength',strength_order[:n_top])]:
        after=endpoint_probabilities(p,targets,mu,horizon,blocked=chosen).sum()
        blocks.append(dict(selection=name,k=n_top,exact_union_loss=float((success-after)/success),
                           selection_data='same graph and same model; descriptive, not external validation'))
    pd.DataFrame(blocks).to_csv(dest/'top20_union_comparison.csv',index=False)
    summary=dict(label=label,rule=rule,horizon=horizon,nodes=len(nodes),edges=W.nnz,
        synapses=int(W.sum()),targets=len(targets),sources=int((mu>0).sum()),source='uniform non-target annotated neurons' if source_mask is None else 'specified non-target source subset',
        success_exact=success,successful_draws=draws,seeds=[seed,seed+1],
        conditional_sampling=True,mean_steps_given_success=float(np.dot(sum(lengths),np.arange(horizon+1))/draws),
        max_endpoint_share=float(q.max()/success),
        two_replicate_top20_overlap=int(len(set(np.flatnonzero(mask)[np.argsort(-counts[0][mask])[:20]]) & set(np.flatnonzero(mask)[np.argsort(-counts[1][mask])[:20]]))),
        seconds=time.time()-start)
    dump(dest/'summary.json',summary)
    print(label,json.dumps(summary),flush=True)
    return p,mu,f,exact


def references(nodes,W,draws,sets):
    """A new CNS comparison; no transfer of regional reference ratios."""
    dest=OUT/'whole_cns_matched_targets';dest.mkdir(exist_ok=True)
    p=transition(W);t=indices(nodes,TARGETS)
    main=pd.read_csv(OUT/'whole_cns_fixed15_closed/selected_exact.csv')
    panel=indices(nodes,np.unique(np.r_[FEATURED,main.head(6).bodyId]))
    features=['in_degree','out_degree','in_strength','out_strength']
    x=np.log1p(nodes[features].to_numpy(float));x=(x-x.mean(0))/x.std(0)
    rng=np.random.default_rng(20261213);pools=[];pairs=[]
    for idx in t:
        # Exact soma-side stratum, but the presence of coordinates is irrelevant.
        side=nodes.somaSide.iloc[idx]
        allowed=(nodes.superclass!='descending_neuron').to_numpy() & (nodes.somaSide==side).to_numpy()
        allowed[np.r_[t,panel]]=False
        cand=np.flatnonzero(allowed);distance=((x[cand]-x[idx])**2).sum(1)
        near=cand[np.argsort(distance)[:15]];pools.append(near)
        for j in near:pairs.append(dict(target_bodyId=int(nodes.bodyId.iloc[idx]),alternative_bodyId=int(nodes.bodyId.iloc[j]),distance=float(np.linalg.norm(x[idx]-x[j])),**{f'delta_{c}':float(x[j,k]-x[idx,k]) for k,c in enumerate(features)}))
    pd.DataFrame(pairs).to_csv(dest/'matching_pool_pairs.csv',index=False)
    excluded=np.unique(np.r_[t,np.concatenate(pools)]);mu=uniform(len(nodes),excluded)
    q=endpoint_probabilities(p,t,mu,50);base=q.sum()
    observed={int(i):float((base-endpoint_probabilities(p,t,mu,50,blocked=[i]).sum())/base) for i in panel}
    rows=[];set_rows=[]
    for sid in range(sets):
        chosen=[]
        for pool in pools:
            choices=np.setdiff1d(pool,chosen);chosen.append(int(rng.choice(choices)))
        targets=np.array(chosen)
        hit,res=sample_successful(p,targets,mu,50,draws,20261214+sid)
        for idx in panel:rows.append(dict(set_id=sid,bodyId=int(nodes.bodyId.iloc[idx]),cell_type=nodes.cell_type.iloc[idx],effect_mc=float(res[0][idx]/draws),observed_exact=observed[int(idx)]))
        for j,idx in enumerate(targets):set_rows.append(dict(set_id=sid,matched_to_bodyId=int(nodes.bodyId.iloc[t[j]]),alternative_bodyId=int(nodes.bodyId.iloc[idx]),**{f'delta_{c}':float(x[idx,k]-x[t[j],k]) for k,c in enumerate(features)}))
        if sid%10==0:print('reference set',sid,flush=True)
    rf=pd.DataFrame(rows);rf.to_csv(dest/'effects_by_set.csv',index=False)
    pd.DataFrame(set_rows).to_csv(dest/'matched_sets.csv',index=False)
    summary=[]
    for body,g in rf.groupby('bodyId'):
        ref=g.effect_mc;obs=float(g.observed_exact.iloc[0]);med=float(ref.median())
        summary.append(dict(bodyId=int(body),cell_type=g.cell_type.iloc[0],observed_exact=obs,
            reference_median=med,reference_q05=float(ref.quantile(.05)),reference_q95=float(ref.quantile(.95)),
            descriptive_ratio=obs/med if med else None))
    pd.DataFrame(summary).to_csv(dest/'summary.csv',index=False)
    dump(dest/'parameters.json',dict(sets=sets,successful_draws_per_set=draws,common_sources=int((mu>0).sum()),
        features=features,matching='15 nearest non-descending candidates in same soma-side stratum; standardized log1p features; no coordinate requirement',
        interpretation='Exploratory structural comparisons; ratios are not p-values or biological validation'))


def positive_control(nodes,W):
    dest=OUT/'looming_wiring_control';dest.mkdir(exist_ok=True)
    sources=np.flatnonzero(nodes.cell_type.eq('LC4'))
    targets=np.flatnonzero(nodes.cell_type.isin(['DNp02','DNp11']))
    P=transition(W);mu=uniform(len(nodes),targets,nodes.cell_type.eq('LC4'))
    rows=[]
    for i in sources:
        for j in targets:
            rows.append(dict(source_bodyId=int(nodes.bodyId.iloc[i]),source_instance=nodes.instance.iloc[i],
                target_bodyId=int(nodes.bodyId.iloc[j]),target_instance=nodes.instance.iloc[j],
                synapses=float(W[i,j]),one_step_probability=float(P[i,j])))
    pd.DataFrame(rows).to_csv(dest/'lc4_dn_edges.csv',index=False)
    q=endpoint_probabilities(P,targets,mu,50)
    f=nodes.iloc[targets][['bodyId','cell_type','instance']].copy();f['first_hit_probability']=q
    f.to_csv(dest/'per_target.csv',index=False)
    dump(dest/'summary.json',dict(lc4_sources=len(sources),targets=len(targets),nonzero_direct_pairs=int(sum(x['synapses']>0 for x in rows)),
        direct_synapses=int(sum(x['synapses'] for x in rows)),one_step_success=float(np.mean(np.asarray(P[sources][:,targets].sum(axis=1)))),
        horizon50_success=float(q.sum()),interpretation='Wiring positive control: known LC4-to-DNp02/DNp11 connectivity. This does not validate a behavioral model, a spatial synaptic gradient, or the interception ranking.'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--draws',type=int,default=200000)
    parser.add_argument('--stage',choices=['regional','cns','references','control','all'],default='all')
    parser.add_argument('--reference-sets',type=int,default=100);parser.add_argument('--reference-draws',type=int,default=20000)
    a=parser.parse_args()
    if a.stage in ['regional','all']:
        n,W=load('region_no_coordinates');t=indices(n,TARGETS)
        for rule in ['budget','closed']:
            condition('regional_fixed15_'+rule,n,W,t,rule=rule,draws=a.draws)
        condition('regional_fixed15_early_visual_budget',n,W,t,'budget',source_mask=early_visual(n),draws=a.draws,exact_top=3)
        selection=pd.read_csv(REFERENCE/'tables/target_selection.csv');all_ids=selection.loc[~selection.cell_type.eq('DN1a'),'bodyId'].unique()
        all_t=indices(n,all_ids)
        condition('regional_all31_budget',n,W,all_t,'budget',draws=a.draws,exact_top=3)
    if a.stage in ['cns','all']:
        n,W=load('whole_cns');t=indices(n,TARGETS)
        for rule in ['closed','budget']:
            condition('whole_cns_fixed15_'+rule,n,W,t,rule=rule,draws=a.draws)
        condition('whole_cns_fixed15_early_visual_closed',n,W,t,source_mask=early_visual(n),draws=a.draws,exact_top=6)
        all_t=np.flatnonzero(n.superclass.eq('descending_neuron'))
        condition('whole_cns_all_descending_closed',n,W,all_t,draws=a.draws,exact_top=6)
        keep=t[~n.cell_type.iloc[t].eq('DNp11').to_numpy()]
        condition('whole_cns_without_DNp11_closed',n,W,keep,draws=a.draws,exclude_sources=t,exact_top=6)
        # Keep original denominators when thresholding, sending discarded mass
        # to failure. Also report renormalized threshold sensitivity separately.
        filt=W.copy();filt.data[filt.data<5]=0;filt.eliminate_zeros()
        condition('whole_cns_threshold5_closed',n,filt,t,draws=a.draws,exact_top=6)
        n2=n.copy();n2['output_budget']=n.out_strength
        condition('whole_cns_threshold5_fixed_budget',n2,filt,t,'budget',draws=a.draws,exact_top=6)
        for h in [20,100]:condition(f'whole_cns_horizon{h}',n,W,t,horizon=h,draws=a.draws,exact_top=3)
    if a.stage in ['references','all']:
        n,W=load('whole_cns');references(n,W,a.reference_draws,a.reference_sets)
    if a.stage in ['control','all']:
        n,W=load('whole_cns');positive_control(n,W)


if __name__=='__main__':main()
