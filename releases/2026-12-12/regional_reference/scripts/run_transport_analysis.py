#!/usr/bin/env python3
"""Reproducible, staged structural-accessibility analysis of the optic-lobe graph.

The reference-target comparisons are descriptive. They are not randomization
tests and do not provide false-discovery-controlled biological discoveries.
Run each stage once; completed stage outputs are reused unless --force is set.
All random seeds and work budgets are recorded in the output tables.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy import sparse
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parents[1]
TABLES = OUT / "tables"
CACHE = OUT / "cache"
PRIMARY_IDS = np.array([10063,10065,10068,10106,10143,10264,10286,10705,
                       11103,11369,20418,512245,517830,536048,575082], dtype=np.uint64)
FEATURED = [10051,10764,12236,10231,16474,11169]
HORIZONS = np.array([20,50,100], dtype=np.int32)


def emit(message):
    print(message, flush=True)


def save_json(name, data):
    (TABLES/name).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


@dataclass
class Graph:
    meta: pd.DataFrame
    pre: np.ndarray
    post: np.ndarray
    weights: np.ndarray
    transition: sparse.csr_matrix  # row-stochastic pre -> post, dead rows zero
    indptr: np.ndarray
    indices: np.ndarray
    cdf: np.ndarray
    targets: np.ndarray
    target_mask: np.ndarray
    sources: dict
    type_codes: np.ndarray
    types: np.ndarray


def walk_arrays(matrix):
    counts = np.diff(matrix.indptr)
    cdf = matrix.data.copy()
    for i in range(matrix.shape[0]):
        start,end = matrix.indptr[i:i+2]
        if end>start:
            np.cumsum(cdf[start:end], out=cdf[start:end])
            # Keep a genuine row deficit as probability of leaving the
            # modeled network. Only repair floating-point roundoff for a
            # stochastic row, preserving all historical stochastic draws.
            if abs(cdf[end-1]-1.0)<=1e-12:cdf[end-1]=1.0
    return matrix.indptr.astype(np.int64),matrix.indices.astype(np.int32),cdf


def weighted_transition(pre, post, weights, n):
    strengths = np.bincount(pre, weights=weights, minlength=n)
    probs = np.divide(weights,strengths[pre],out=np.zeros_like(weights),where=strengths[pre]>0)
    return sparse.csr_matrix((probs,(pre,post)),shape=(n,n))


def load_graph(canonical_dir=None, annotations_dir=None):
    local_canonical=OUT/"data/canonical"
    canonical=Path(canonical_dir) if canonical_dir else local_canonical
    local_annotations=OUT/"data/annotations"
    annotations=Path(annotations_dir) if annotations_dir else local_annotations
    nodes = pd.read_parquet(canonical/"nodes.parquet")
    edges = pd.read_parquet(canonical/"edges.parquet",columns=["pre","post","s_ij"])
    meta = nodes[["bodyId","x","y","z","in_degree","out_degree","in_strength","out_strength"]].copy()
    for name,old in [("cell_type","type"),("instance","instance:string")]:
        meta[name] = nodes[old].astype("string").fillna("").astype(str)
    compartment = pd.read_csv(annotations/"neuron_compartment_membership.csv")
    meta["compartment"] = meta.bodyId.map(compartment.drop_duplicates("bodyId").set_index("bodyId").compartment).fillna("unknown")
    meta["compartment"] = meta.compartment.replace("","unknown")
    body_to_index = pd.Series(np.arange(len(meta)),index=meta.bodyId)
    pre=edges.pre.map(body_to_index).to_numpy(np.int32)
    post=edges.post.map(body_to_index).to_numpy(np.int32)
    weights=edges.s_ij.to_numpy(float)
    matrix=weighted_transition(pre,post,weights,len(meta))
    indptr,indices,cdf=walk_arrays(matrix)
    targets=body_to_index.loc[PRIMARY_IDS].to_numpy(np.int32)
    mask=np.zeros(len(meta),bool);mask[targets]=True
    optic=meta.cell_type.str.match(r"^(?:R1-?R?6|R7|R8|L[1-5])(?:$|[_-])",case=False,na=False)
    types=np.array(sorted(x for x in meta.cell_type.unique() if x),dtype=str)
    codes=meta.cell_type.map({t:i for i,t in enumerate(types)}).fillna(-1).to_numpy(np.int32)
    return Graph(meta,pre,post,weights,matrix,indptr,indices,cdf,targets,mask,
                 {"uniform":np.flatnonzero(~mask).astype(np.int32),"early_visual":np.flatnonzero(optic & ~mask).astype(np.int32)},codes,types)


@njit(cache=True)
def sample_next(indptr,indices,cdf,node):
    lo=indptr[node]; hi=indptr[node+1]-1
    if hi<lo:return -1
    r=np.random.random()
    if r>cdf[hi]:return -1
    while lo<hi:
        mid=(lo+hi)//2
        if r<=cdf[mid]:hi=mid
        else:lo=mid+1
    return indices[lo]


@njit(cache=True)
def simulate(indptr,indices,cdf,target_mask,sources,type_codes,n_types,horizons,n_walks,seed,endpoint_codes,n_endpoints):
    """One shared path ensemble for every node, type, horizon and endpoint."""
    np.random.seed(seed)
    n=len(target_mask); nh=len(horizons); max_h=horizons[-1]
    hits=np.zeros(nh,np.int64); nodes=np.zeros((nh,n),np.int64)
    type_counts=np.zeros((nh,n_types),np.int64)
    endpoint_hits=np.zeros((nh,n_endpoints),np.int64)
    endpoint_nodes=np.zeros((nh,n_endpoints,n),np.int64)
    visits=np.zeros(n,np.int64)
    seen=np.zeros(n,np.int64);seen_type=np.zeros(n_types,np.int64)
    path=np.empty(max_h+1,np.int32)
    for run in range(n_walks):
        current=sources[np.random.randint(len(sources))]
        path[0]=current;length=1;hit=-1
        if target_mask[current]:hit=0
        else:
            for step in range(1,max_h+1):
                current=sample_next(indptr,indices,cdf,current)
                if current<0:break
                path[length]=current;length+=1
                if target_mask[current]:hit=step;break
        if hit<0:continue
        endpoint=endpoint_codes[current] if n_endpoints else -1
        stamp=run+1
        for hidx in range(nh):
            if hit<=horizons[hidx]:
                hits[hidx]+=1
                if n_endpoints:endpoint_hits[hidx,endpoint]+=1
        for p in range(length):
            node=path[p]
            if target_mask[node]:continue
            if hit<=50:visits[node]+=1
            if seen[node]!=stamp:
                seen[node]=stamp
                for hidx in range(nh):
                    if hit<=horizons[hidx]:
                        nodes[hidx,node]+=1
                        if n_endpoints:endpoint_nodes[hidx,endpoint,node]+=1
            code=type_codes[node]
            if code>=0 and seen_type[code]!=stamp:
                seen_type[code]=stamp
                for hidx in range(nh):
                    if hit<=horizons[hidx]:type_counts[hidx,code]+=1
    return hits,nodes,type_counts,endpoint_hits,endpoint_nodes,visits


def wilson(count,total,z=1.96):
    p=np.asarray(count,float)/total;denom=1+z*z/total
    center=(p+z*z/(2*total))/denom
    radius=z*np.sqrt((p*(1-p)+z*z/(4*total))/total)/denom
    return np.maximum(0,center-radius),np.minimum(1,center+radius)


def ranks(effect,eligible):
    rank=np.full(len(effect),np.nan);idx=np.flatnonzero(eligible)
    order=idx[np.argsort(-effect[idx],kind="stable")]
    rank[order]=np.arange(1,len(order)+1)
    return rank


def exact_hit(matrix,target_mask,horizon,sources,blocked=None):
    h=target_mask.astype(float)
    for _ in range(horizon):
        h=matrix@h;h[target_mask]=1
        if blocked is not None:h[blocked]=0
    return float(h[sources].mean())


def primary_frame(graph):
    return pd.read_csv(TABLES/"all_neuron_primary.csv")


def stage_primary(g,args):
    if (TABLES/"primary_summary.json").exists() and not args.force:
        saved=json.loads((TABLES/"primary_summary.json").read_text())
        if saved["primary_walks_per_replicate"]!=args.primary_walks:
            raise RuntimeError("Existing primary results use a different work budget; rerun with --force")
        return
    start=time.perf_counter();n=len(g.meta);frames=[];tframes=[];baseline=[];endframes=[]
    endpoint_codes=np.full(n,-1,np.int32);endpoint_codes[g.targets]=np.arange(len(g.targets))
    primary_cache=None
    for source_id,(source_name,sources) in enumerate(g.sources.items()):
        reps=[]
        for rep in range(4):
            seed=20261105+10000*source_id+rep
            cache=CACHE/f"primary_{source_name}_{rep}.npz"
            if cache.exists() and not args.force:
                loaded=np.load(cache);result=tuple(loaded[k] for k in ["hits","nodes","types","endpoint_hits","endpoint_nodes","visits"])
            else:
                result=simulate(g.indptr,g.indices,g.cdf,g.target_mask,sources,g.type_codes,len(g.types),HORIZONS,args.primary_walks,seed,endpoint_codes,len(g.targets))
                np.savez_compressed(cache,**dict(zip(["hits","nodes","types","endpoint_hits","endpoint_nodes","visits"],result)))
            reps.append(result);emit(f"primary {source_name} replicate{rep}: hits={result[0].tolist()}")
        sums=[sum(r[i] for r in reps) for i in range(6)]
        for hidx,h in enumerate(HORIZONS):
            total=int(sums[0][hidx]);effect=sums[1][hidx]/total
            lo,hi=wilson(sums[1][hidx],total)
            frame=g.meta.copy();frame["source"]=source_name;frame["horizon"]=int(h)
            frame["successful_walks"]=total;frame["visit_count"]=sums[1][hidx]
            frame["block_effect"]=effect;frame["ci_low"]=lo;frame["ci_high"]=hi
            frame["is_target"]=g.target_mask
            frame["block_rank"]=ranks(effect,(~g.target_mask)&(g.meta.out_strength.to_numpy()>0))
            frames.append(frame)
            exact=exact_hit(g.transition,g.target_mask,int(h),sources)
            baseline.append(dict(source=source_name,horizon=int(h),source_count=len(sources),target_count=len(g.targets),walks=4*args.primary_walks,successful_walks=total,mc_hit=total/(4*args.primary_walks),exact_hit=exact))
            teffect=sums[2][hidx]/total;tlo,thi=wilson(sums[2][hidx],total)
            tf=pd.DataFrame(dict(source=source_name,horizon=int(h),cell_type=g.types,neurons_in_type=np.bincount(g.type_codes[g.type_codes>=0],minlength=len(g.types)),block_effect=teffect,ci_low=tlo,ci_high=thi))
            tf["block_rank"]=tf.block_effect.rank(method="first",ascending=False);tframes.append(tf)
            for e,tidx in enumerate(g.targets):
                ehits=int(sums[3][hidx,e])
                ef=frame[["bodyId","cell_type"]].copy();ef["source"]=source_name;ef["horizon"]=int(h)
                ef["endpoint_bodyId"]=int(g.meta.bodyId.iloc[tidx]);ef["endpoint_type"]=g.meta.cell_type.iloc[tidx]
                ef["endpoint_hits"]=ehits;ef["endpoint_share"]=ehits/total
                ef["blocked_fraction_of_all_successes"]=sums[4][hidx,e]/total
                ef["block_effect_given_endpoint"]=sums[4][hidx,e]/ehits if ehits else 0
                endframes.append(ef)
            if source_name=="uniform" and h==50:
                frame.to_csv(TABLES/"all_neuron_primary.csv",index=False)
                np.savez_compressed(CACHE/"primary_visits.npz",visits=sums[5],hits=total)
                emit("PRIMARY TOP10 "+frame.nsmallest(10,"block_rank")[["bodyId","cell_type","block_effect","block_rank"]].to_json(orient="records"))
    pd.concat(frames,ignore_index=True).to_csv(TABLES/"all_neuron_robustness.csv.gz",index=False,compression="gzip")
    pd.concat(tframes,ignore_index=True).to_csv(TABLES/"type_level_effects.csv",index=False)
    pd.concat(endframes,ignore_index=True).to_csv(TABLES/"endpoint_specific_effects.csv.gz",index=False,compression="gzip")
    pd.DataFrame(baseline).to_csv(TABLES/"baselines.csv",index=False)
    g.meta.assign(is_target=g.target_mask).to_csv(TABLES/"node_metadata.csv",index=False)
    g.meta.iloc[g.targets].to_csv(TABLES/"target_metadata.csv",index=False)
    save_json("primary_summary.json",dict(seconds=time.perf_counter()-start,nodes=n,edges=len(g.weights),weight_sum=float(g.weights.sum()),targets=len(g.targets),sources={k:len(v) for k,v in g.sources.items()},primary_walks_per_replicate=args.primary_walks,replicates=4,baselines=baseline))


def stage_exact(g,args):
    if (TABLES/"exact_validation.csv").exists() and not args.force:return
    start=time.perf_counter();primary=primary_frame(g);rng=np.random.default_rng(5202601)
    top=primary.nsmallest(25,"block_rank").index.to_numpy()
    remaining=primary.index[(~primary.is_target)&primary.block_rank.notna()&(~primary.index.isin(top))].to_numpy()
    # Equal allocation across quintiles of nonzero out-degree prevents only
    # near-zero nodes dominating the numerical validation panel.
    strat=pd.qcut(np.log1p(primary.loc[remaining,"out_degree"]),5,labels=False,duplicates="drop")
    controls=np.concatenate([rng.choice(strat.index[strat.eq(q)],5,replace=False) for q in sorted(strat.unique())])
    panel=np.r_[top,controls];sources=g.sources["uniform"]
    baseline=exact_hit(g.transition,g.target_mask,50,sources);rows=[]
    for j,idx in enumerate(panel):
        begin=time.perf_counter();after=exact_hit(g.transition,g.target_mask,50,sources,blocked=int(idx))
        obs=primary.iloc[idx];effect=(baseline-after)/baseline
        rows.append(dict(bodyId=int(obs.bodyId),cell_type=obs.cell_type,panel="top25" if j<25 else "degree_stratified_random",exact_block_effect=effect,mc_block_effect=float(obs.block_effect),ci_low=float(obs.ci_low),ci_high=float(obs.ci_high),covered=bool(obs.ci_low<=effect<=obs.ci_high),seconds=time.perf_counter()-begin))
        if j%10==0:emit(f"exact validation {j+1}/{len(panel)}")
    frame=pd.DataFrame(rows);frame.to_csv(TABLES/"exact_validation.csv",index=False)
    save_json("exact_validation_summary.json",dict(n=len(frame),mae=float(abs(frame.exact_block_effect-frame.mc_block_effect).mean()),rmse=float(np.sqrt(np.mean((frame.exact_block_effect-frame.mc_block_effect)**2))),coverage=float(frame.covered.mean()),seconds=time.perf_counter()-start))


def stage_current(g,args):
    if (TABLES/"current_node_aggregation.csv").exists() and not args.force:return
    begin=time.perf_counter();n=len(g.meta);horizon=50
    backward=np.zeros((horizon+1,n));backward[0]=g.target_mask
    for h in range(1,horizon+1):
        backward[h]=g.transition@backward[h-1];backward[h,g.target_mask]=1
    strength=np.bincount(g.pre,weights=g.weights,minlength=n)
    prob=g.weights/strength[g.pre]
    mass=np.zeros(n);mass[g.sources["uniform"]]=1/len(g.sources["uniform"]);current=np.zeros(len(g.weights));matrix_t=g.transition.T.tocsr()
    for t in range(horizon):
        mass[g.target_mask]=0
        current+=mass[g.pre]*prob*backward[horizon-t-1,g.post]
        mass=matrix_t@mass
    exact=float(backward[horizon,g.sources["uniform"]].mean())
    out=np.bincount(g.pre,weights=current,minlength=n)/exact
    primary=primary_frame(g);frame=g.meta[["bodyId","cell_type"]].copy()
    frame["outgoing_current_given_success"]=out
    frame["block_effect_mc"]=primary.block_effect
    counts=np.load(CACHE/"primary_visits.npz")
    frame["mean_visits_given_success_mc"]=counts["visits"]/int(counts["hits"])
    frame["visits_given_visited_mc"]=np.divide(frame.mean_visits_given_success_mc,frame.block_effect_mc,out=np.zeros(n),where=frame.block_effect_mc.to_numpy()>0)
    frame["carriage_to_block_ratio"]=np.divide(out,frame.block_effect_mc,out=np.full(n,np.nan),where=frame.block_effect_mc.to_numpy()>0)
    frame.to_csv(TABLES/"current_node_aggregation.csv",index=False)
    k=max(1,int(len(current)*.01));top=np.argpartition(current,-3500)[-3500:];top=top[np.argsort(-current[top])]
    edge=pd.DataFrame(dict(pre_bodyId=g.meta.bodyId.to_numpy()[g.pre[top]],post_bodyId=g.meta.bodyId.to_numpy()[g.post[top]],current=current[top],weight=g.weights[top]))
    for coord in ["x","y","z"]:
        edge[f"pre_{coord}"]=g.meta[coord].to_numpy()[g.pre[top]];edge[f"post_{coord}"]=g.meta[coord].to_numpy()[g.post[top]]
    edge.to_csv(TABLES/"successful_current_top3500_edges.csv",index=False)
    np.save(CACHE/"successful_current_edges.npy",current)
    save_json("current_summary.json",dict(exact_hit=exact,current_total=float(current.sum()),mean_length_given_success=float(current.sum()/exact),top1pct_fraction=float(np.partition(current,-k)[-k:].sum()/current.sum()),top1pct_edges=k,seconds=time.perf_counter()-begin,mean_visit_mae=float(abs(frame.mean_visits_given_success_mc-out).mean())))
    emit("current completed")


def displayed_panel(primary):
    selected=primary.nsmallest(25,"block_rank").index.to_list()
    nod=primary.index[primary.bodyId.eq(10915)].to_list()
    return np.array(selected+[i for i in nod if i not in selected],dtype=np.int32)


def matching_features(g):
    columns=["in_degree","out_degree","in_strength","out_strength","x","y","z"]
    values=g.meta[columns].to_numpy(float)
    values[:,:4]=np.log1p(np.maximum(0,values[:,:4]))
    for j in range(values.shape[1]):
        bad=~np.isfinite(values[:,j]);values[bad,j]=np.nanmedian(values[:,j])
    scale=values.std(axis=0);scale[scale==0]=1
    return (values-values.mean(axis=0))/scale,columns


def matched_sets(g,panel,nsets,k,seed):
    rng=np.random.default_rng(seed);features,columns=matching_features(g)
    compartments=g.meta.compartment.to_numpy(str)
    excluded=np.zeros(len(g.meta),bool);excluded[g.targets]=True;excluded[panel]=True
    order=sorted(g.targets,key=lambda i:np.sum(compartments==compartments[i]))
    sets=[];pairs=[]
    for sid in range(nsets):
        unavailable=excluded.copy();chosen=[]
        for target in order:
            pool=np.flatnonzero((compartments==compartments[target])&(~unavailable))
            if not len(pool):raise RuntimeError("Exact-compartment matching pool exhausted")
            distance=np.linalg.norm(features[pool]-features[target],axis=1)
            nearest=np.argsort(distance,kind="stable")[:k]
            d=distance[nearest];positive=d[d>0];temperature=np.median(positive) if len(positive) else 1
            weight=np.exp(-d/max(temperature,1e-9));weight/=weight.sum()
            selected=int(pool[rng.choice(nearest,p=weight)])
            chosen.append(selected);unavailable[selected]=True
            row=dict(reference_set=sid,neighborhood=k,real_target_bodyId=int(g.meta.bodyId.iloc[target]),matched_target_bodyId=int(g.meta.bodyId.iloc[selected]),real_compartment=compartments[target],matched_compartment=compartments[selected],distance=float(np.linalg.norm(features[selected]-features[target])))
            for j,name in enumerate(columns):row[f"standardized_difference_{name}"]=float(features[selected,j]-features[target,j])
            pairs.append(row)
        sets.append(chosen)
    return np.array(sets,np.int32),pd.DataFrame(pairs)


def simple_simulation(g,matrix,targets,nwalks,seed):
    indptr,indices,cdf=walk_arrays(matrix)
    mask=np.zeros(len(g.meta),bool);mask[targets]=True
    return simulate(indptr,indices,cdf,mask,g.sources["uniform"][~mask[g.sources["uniform"]]],np.full(len(g.meta),-1,np.int32),0,np.array([50],np.int32),nwalks,seed,np.full(len(g.meta),-1,np.int32),0)


def reference_summary(g,primary,panel,counts,hits,k):
    effect=counts[:,panel]/hits[:,None]
    obs=primary.iloc[panel]
    median=np.median(effect,axis=0)
    return pd.DataFrame(dict(bodyId=obs.bodyId.to_numpy(),cell_type=obs.cell_type.to_numpy(),block_rank=obs.block_rank.to_numpy(),block_effect=obs.block_effect.to_numpy(),reference_sets=len(hits),neighborhood=k,reference_median=median,reference_q05=np.quantile(effect,.05,axis=0),reference_q95=np.quantile(effect,.95,axis=0),reference_min=effect.min(axis=0),reference_max=effect.max(axis=0),descriptive_percentile=100*np.mean(effect<obs.block_effect.to_numpy()[None,:],axis=0),enrichment_ratio=obs.block_effect.to_numpy()/median))


def stage_reference(g,args):
    if (TABLES/"reference_summary.json").exists() and not args.force:
        saved=json.loads((TABLES/"reference_summary.json").read_text())
        if saved["main_sets"]!=args.reference_sets or saved["walks_per_set"]!=args.reference_walks:
            raise RuntimeError("Existing reference results use a different work budget; rerun with --force")
        return
    begin=time.perf_counter();primary=primary_frame(g);panel=displayed_panel(primary)
    outputs=[]
    for k,nsets in [(5,args.reference_sets),(15,100)]:
        sets,pairs=matched_sets(g,panel,nsets,k,6012026+k)
        pairs.to_csv(TABLES/f"reference_matching_pairs_k{k}.csv.gz",index=False,compression="gzip")
        count_path=CACHE/f"reference_counts_k{k}.npy"
        hit_path=CACHE/f"reference_hits_k{k}.npy"
        done_path=CACHE/f"reference_done_k{k}.json"
        if count_path.exists() and not args.force:
            counts=np.lib.format.open_memmap(count_path,mode="r+")
            hits=np.lib.format.open_memmap(hit_path,mode="r+")
            done=json.loads(done_path.read_text())["done"]
            if counts.shape!=(nsets,len(g.meta)):raise RuntimeError("Reference budget changed; use --force")
        else:
            counts=np.lib.format.open_memmap(count_path,mode="w+",dtype=np.int32,shape=(nsets,len(g.meta)))
            hits=np.lib.format.open_memmap(hit_path,mode="w+",dtype=np.int64,shape=(nsets,))
            done=0
        for sid in range(done,nsets):
            mask=np.zeros(len(g.meta),bool);mask[sets[sid]]=True
            result=simulate(g.indptr,g.indices,g.cdf,mask,g.sources["uniform"][~mask[g.sources["uniform"]]],np.full(len(g.meta),-1,np.int32),0,np.array([50],np.int32),args.reference_walks,7022026+k*1000+sid,np.full(len(g.meta),-1,np.int32),0)
            hits[sid]=result[0][0];counts[sid]=result[1][0]
            if (sid+1)%10==0 or sid==nsets-1:
                counts.flush();hits.flush();done_path.write_text(json.dumps(dict(done=sid+1))+"\n")
                emit(f"reference k{k} {sid+1}/{nsets}; elapsed={time.perf_counter()-begin:.1f}s")
        summary=reference_summary(g,primary,panel,counts,hits,k);outputs.append(summary)
        summary.to_csv(TABLES/("reference_candidate_summary.csv" if k==5 else "reference_candidate_summary_k15.csv"),index=False)
        baseline=pd.DataFrame(dict(reference_set=np.arange(nsets),neighborhood=k,walks=args.reference_walks,successful_walks=np.asarray(hits),hit_probability=np.asarray(hits)/args.reference_walks))
        baseline["target_bodyIds"]=[";".join(map(str,g.meta.bodyId.to_numpy()[target])) for target in sets]
        baseline.to_csv(TABLES/f"reference_baselines_k{k}.csv",index=False)
        balance=[]
        for col in pairs.columns:
            if col.startswith("standardized_difference_"):
                balance.append(dict(neighborhood=k,covariate=col.removeprefix("standardized_difference_"),mean_difference=float(pairs[col].mean()),absolute_mean_difference=float(abs(pairs[col].mean())),median_absolute_pair_difference=float(pairs[col].abs().median())))
        pd.DataFrame(balance).to_csv(TABLES/f"reference_matching_balance_k{k}.csv",index=False)
        np.save(CACHE/f"reference_target_indices_k{k}.npy",sets)
    pd.concat(outputs,ignore_index=True).to_csv(TABLES/"reference_matching_sensitivity.csv",index=False)
    save_json("reference_summary.json",dict(seconds=time.perf_counter()-begin,main_sets=args.reference_sets,sensitivity_sets=100,walks_per_set=args.reference_walks,main_neighborhood=5,sensitivity_neighborhood=15,inference="Descriptive comparison of a discovery panel; no p-values, q-values, or FDR claim.",excluded_target_pool="Primary targets and displayed discovery panel",fixed_graph=True,source_rule="uniform original non-target nodes excluding any current alternative targets"))


def stage_avoidance(g,args):
    if (TABLES/"structural_avoidance.csv").exists() and not args.force:return
    primary=primary_frame(g);panel=displayed_panel(primary);sources=g.sources["uniform"]
    baseline=exact_hit(g.transition,g.target_mask,50,sources);rows=[]
    for j,idx in enumerate(panel):
        begin=time.perf_counter();keep=(g.pre!=idx)&(g.post!=idx)
        matrix=weighted_transition(g.pre[keep],g.post[keep],g.weights[keep],len(g.meta))
        after=exact_hit(matrix,g.target_mask,50,sources)
        block=exact_hit(g.transition,g.target_mask,50,sources,blocked=idx)
        obs=primary.iloc[idx]
        rows.append(dict(bodyId=int(obs.bodyId),cell_type=obs.cell_type,block_rank=float(obs.block_rank),block_effect=float(obs.block_effect),block_effect_exact=(baseline-block)/baseline,avoidance_effect=(baseline-after)/baseline,baseline_exact=baseline,avoidance_exact=after,removed_edges=int((~keep).sum()),removed_source_mass=1/len(g.sources["uniform"]),seconds=time.perf_counter()-begin))
        if j%5==0:emit(f"avoidance {j+1}/{len(panel)}")
    pd.DataFrame(rows).to_csv(TABLES/"structural_avoidance.csv",index=False)
    save_json("avoidance_summary.json",dict(source_rule="Uniform probability remains over the original non-target source set; the removed cell retains its original source mass as failure.",counterfactual="All incident edges removed; surviving presynaptic output probabilities renormalized; no biological plasticity simulated.",candidates=len(rows)))


@njit(cache=True)
def simulate_graded(indptr,indices,cdf,mask,sources,probs,nwalks,seed):
    np.random.seed(seed);n=len(mask);total=0
    sums=np.zeros((len(probs),n));squares=np.zeros_like(sums)
    visits=np.zeros(n,np.int32);path=np.empty(51,np.int32)
    for run in range(nwalks):
        current=sources[np.random.randint(len(sources))];length=1;path[0]=current;hit=mask[current]
        if not hit:
            for step in range(1,51):
                current=sample_next(indptr,indices,cdf,current)
                if current<0:break
                path[length]=current;length+=1
                if mask[current]:hit=True;break
        if not hit:continue
        total+=1
        for j in range(length):
            node=path[j]
            if not mask[node]:visits[node]+=1
        for j in range(length):
            node=path[j]
            if mask[node] or visits[node]==0:continue
            count=visits[node];visits[node]=0
            for pidx,p in enumerate(probs):
                value=1-(1-p)**count;sums[pidx,node]+=value;squares[pidx,node]+=value*value
    return total,sums,squares


def stage_graded(g,args):
    if (TABLES/"graded_failure.csv").exists() and not args.force:return
    probs=np.array([.25,.5,.75,1.]);sums=np.zeros((4,len(g.meta)));squares=np.zeros_like(sums);hits=0
    for rep in range(4):
        total,values,ss=simulate_graded(g.indptr,g.indices,g.cdf,g.target_mask,g.sources["uniform"],probs,args.primary_walks,8102026+rep)
        hits+=total;sums+=values;squares+=ss;emit(f"graded replicate{rep}: {total} successes")
    frames=[]
    for j,p in enumerate(probs):
        effect=sums[j]/hits;variance=np.maximum(0,(squares[j]-hits*effect*effect)/(hits-1));se=np.sqrt(variance/hits)
        frame=g.meta[["bodyId","cell_type"]].copy();frame["failure_probability"]=p
        frame["effect"]=effect;frame["mc_se"]=se;frame["successful_walks"]=hits
        frame["rank"]=ranks(effect,(~g.target_mask)&g.meta.out_strength.to_numpy().astype(bool));frames.append(frame)
    pd.concat(frames,ignore_index=True).to_csv(TABLES/"graded_failure.csv",index=False)


@njit(cache=True)
def simulate_cumulative(indptr,indices,cdf,mask,sources,node_rank,ks,nwalks,seed):
    np.random.seed(seed);counts=np.zeros(len(ks),np.int64);hits=0
    pairs=np.zeros((20,20),np.int64);ordered=np.zeros_like(pairs);single=np.zeros(20,np.int64)
    marginals=np.zeros(1000,np.int64);seen_ranks=np.zeros(1000,np.int64)
    first_positions=np.empty(20,np.int32)
    path=np.empty(51,np.int32)
    for run in range(nwalks):
        current=sources[np.random.randint(len(sources))];path[0]=current;length=1;hit=mask[current]
        if not hit:
            for step in range(1,51):
                current=sample_next(indptr,indices,cdf,current)
                if current<0:break
                path[length]=current;length+=1
                if mask[current]:hit=True;break
        if not hit:continue
        hits+=1;best=1000000;first_positions[:]=-1
        for pos in range(length):
            rank=node_rank[path[pos]]
            if rank>0 and rank<best:best=rank
            if rank>0 and rank<=1000 and seen_ranks[rank-1]!=run+1:
                seen_ranks[rank-1]=run+1;marginals[rank-1]+=1
            if rank>0 and rank<=20 and first_positions[rank-1]<0:first_positions[rank-1]=pos
        for j,k in enumerate(ks):
            if best<=k:counts[j]+=1
        for i in range(20):
            if first_positions[i]<0:continue
            single[i]+=1
            for j in range(20):
                if first_positions[j]<0:continue
                pairs[i,j]+=1
                if first_positions[i]<first_positions[j]:ordered[i,j]+=1
    return hits,counts,single,pairs,ordered,marginals


def stage_cumulative(g,args):
    if (TABLES/"cumulative_output_failure.csv").exists() and not args.force:return
    primary=primary_frame(g);node_rank=primary.block_rank.fillna(-1).to_numpy(np.int32)
    ks=np.array([1,2,5,10,20,50,100,250,500,1000],np.int32)
    hits,counts,single,pairs,ordered,marginals=simulate_cumulative(g.indptr,g.indices,g.cdf,g.target_mask,g.sources["uniform"],node_rank,ks,1000000,9102026)
    effect=counts/hits;lo,hi=wilson(counts,hits)
    ranked=primary.nsmallest(1000,"block_rank")
    benchmark=np.array([1-np.prod(1-marginals[:k]/hits) for k in ks])
    marginals_frame=ranked[["bodyId","cell_type","block_rank","block_effect"]].copy()
    marginals_frame["heldout_visit_count"]=marginals
    marginals_frame["heldout_block_effect"]=marginals/hits
    marginals_frame["heldout_successful_walks"]=hits
    marginals_frame.to_csv(TABLES/"cumulative_marginals_top1000.csv",index=False)
    pd.DataFrame(dict(k=ks,blocked_successes=counts,successful_walks=hits,effect=effect,ci_low=lo,ci_high=hi,independence_benchmark=benchmark)).to_csv(TABLES/"cumulative_output_failure.csv",index=False)
    rows=[];top20=ranked.iloc[:20]
    for i in range(20):
        for j in range(i+1,20):
            pi=single[i]/hits;pj=single[j]/hits;pij=pairs[i,j]/hits
            rows.append(dict(bodyId_i=int(top20.bodyId.iloc[i]),cell_type_i=top20.cell_type.iloc[i],rank_i=i+1,bodyId_j=int(top20.bodyId.iloc[j]),cell_type_j=top20.cell_type.iloc[j],rank_j=j+1,visit_probability_i=pi,visit_probability_j=pj,joint_visit_probability=pij,covariance=pij-pi*pj,lift=pij/(pi*pj) if pi*pj else np.nan,i_before_j_probability_given_both=ordered[i,j]/pairs[i,j] if pairs[i,j] else np.nan,co_visits=int(pairs[i,j]),successful_walks=hits))
    pd.DataFrame(rows).to_csv(TABLES/"pairwise_overlap_top20.csv",index=False)
    save_json("cumulative_summary.json",dict(walks=1000000,successful_walks=int(hits),seed=9102026,independent_of_discovery_paths=True,independence_benchmark="Computed from individual visit probabilities in the same held-out ensemble as the cumulative union.",positive_covariance_pairs=int(sum(r["covariance"]>0 for r in rows)),evaluated_pairs=len(rows)))


def stage_sensitivity(g,args):
    if (TABLES/"graph_sensitivity_summary.csv").exists() and (TABLES/"graph_sensitivity_featured.csv").exists() and not args.force:
        if "eligible" in pd.read_csv(TABLES/"graph_sensitivity_featured.csv",nrows=0).columns and "seconds" not in pd.read_csv(TABLES/"graph_sensitivity_summary.csv",nrows=0).columns:return
    primary=primary_frame(g);effect0=primary.block_effect.to_numpy();eligible0=(~g.target_mask)&(g.meta.out_strength.to_numpy()>0)
    ranks0=ranks(effect0,eligible0);top0=set(np.flatnonzero(ranks0<=20));rows=[];featured=[]
    conditions=[]
    for rep in range(10):conditions.append(("unperturbed_sampling",f"repeat_{rep}",rep,0.0))
    for threshold in [2,5,10]:conditions.append(("edge_threshold",f"weight_ge_{threshold}",0,float(threshold)))
    for sigma in [.1,.25]:
        for rep in range(5):conditions.append(("weight_noise",f"sigma_{sigma}_rep_{rep}",rep,sigma))
    for retention in [.9,.75]:
        for rep in range(5):conditions.append(("synapse_thinning",f"retention_{retention}_rep_{rep}",rep,retention))
    for cid,(family,label,rep,param) in enumerate(conditions):
        rng=np.random.default_rng(10102026+cid);begin=time.perf_counter()
        cache=CACHE/f"sensitivity_{label}.npz"
        if cache.exists() and not args.force:
            saved=np.load(cache);eff=saved["effect"];hits=int(saved["hits"]);retained=int(saved["retained_edges"]);weight_sum=float(saved["weight_sum"]);eligible=saved["eligible"]
        else:
            if family=="unperturbed_sampling":weights=g.weights;keep=np.ones(len(g.weights),bool)
            elif family=="edge_threshold":weights=g.weights;keep=g.weights>=param
            elif family=="weight_noise":weights=g.weights*rng.lognormal(-.5*param*param,param,len(g.weights));keep=np.ones(len(g.weights),bool)
            else:weights=rng.binomial(np.rint(g.weights).astype(np.int64),param).astype(float);keep=weights>0
            matrix=g.transition if family=="unperturbed_sampling" else weighted_transition(g.pre[keep],g.post[keep],weights[keep],len(g.meta))
            result=simple_simulation(g,matrix,g.targets,200000,11102026+cid)
            hits=int(result[0][0]);eff=result[1][0]/hits;retained=int(keep.sum());weight_sum=float(weights[keep].sum());eligible=(~g.target_mask)&(np.asarray(matrix.sum(axis=1)).ravel()>0)
            np.savez_compressed(cache,effect=eff,hits=hits,retained_edges=retained,weight_sum=weight_sum,eligible=eligible)
        rank=ranks(eff,eligible);top=set(np.flatnonzero(rank<=20));common=eligible&eligible0
        rows.append(dict(family=family,condition=label,replicate=rep,parameter=param,walks=200000,successful_walks=hits,spearman_effect=float(spearmanr(eff[common],effect0[common]).statistic),top20_overlap=len(top&top0),top20_jaccard=len(top&top0)/len(top|top0),retained_edges=retained,retained_edge_fraction=retained/len(g.weights),weight_fraction=weight_sum/g.weights.sum()))
        for body in FEATURED:
            idx=int(primary.index[primary.bodyId.eq(body)][0]);featured.append(dict(family=family,condition=label,replicate=rep,parameter=param,bodyId=body,cell_type=primary.cell_type.iloc[idx],eligible=bool(eligible[idx]),rank=float(rank[idx]),effect=float(eff[idx])))
        emit(f"sensitivity {cid+1}/{len(conditions)} {label}: rho={rows[-1]['spearman_effect']:.3f}, top20={len(top&top0)}")
    pd.DataFrame(rows).to_csv(TABLES/"graph_sensitivity_summary.csv",index=False)
    pd.DataFrame(featured).to_csv(TABLES/"graph_sensitivity_featured.csv",index=False)
    retention=[]
    for body in FEATURED:
        idx=int(primary.index[primary.bodyId.eq(body)][0]);weights=g.weights[g.pre==idx]
        for threshold in [1,2,5,10]:
            surviving=weights[weights>=threshold]
            retention.append(dict(bodyId=body,cell_type=primary.cell_type.iloc[idx],synapse_threshold=threshold,original_out_degree=len(weights),original_out_strength=float(weights.sum()),surviving_out_degree=len(surviving),surviving_out_strength=float(surviving.sum()),retained_out_weight_fraction=float(surviving.sum()/weights.sum()),eligible=bool(len(surviving))))
    pd.DataFrame(retention).to_csv(TABLES/"featured_output_edge_retention.csv",index=False)


def stage_target_types(g,args):
    """Endpoint-identity sensitivity, retaining every other curated DN type."""
    if (TABLES/"leave_one_target_type_out_summary.csv").exists() and not args.force:return
    primary=primary_frame(g);frames=[];summary=[]
    types=sorted(g.meta.cell_type.iloc[g.targets].unique())
    for number,label in enumerate(types):
        targets=g.targets[g.meta.cell_type.iloc[g.targets].to_numpy()!=label]
        cache=CACHE/f"leave_target_type_{label}.npz"
        if cache.exists() and not args.force:
            saved=np.load(cache);hits=int(saved["hits"]);effect=saved["effect"]
        else:
            result=simple_simulation(g,g.transition,targets,500000,12102026+number)
            hits=int(result[0][0]);effect=result[1][0]/hits
            np.savez_compressed(cache,hits=hits,effect=effect)
        mask=np.zeros(len(g.meta),bool);mask[targets]=True
        rank=ranks(effect,(~mask)&(g.meta.out_strength.to_numpy()>0))
        frame=g.meta[["bodyId","cell_type"]].copy();frame["omitted_target_type"]=label
        frame["block_effect"]=effect;frame["block_rank"]=rank;frames.append(frame)
        li=int(primary.index[primary.bodyId.eq(10051)][0]);lt=int(primary.index[primary.bodyId.eq(10764)][0])
        summary.append(dict(omitted_target_type=label,remaining_targets=len(targets),walks=500000,successful_walks=hits,mc_hit=hits/500000,exact_hit=exact_hit(g.transition,mask,50,g.sources["uniform"]),li39_rank=float(rank[li]),li39_effect=float(effect[li]),lt1c_rank=float(rank[lt]),lt1c_effect=float(effect[lt])))
        emit(f"leave-target-type {label}: Li39 rank{rank[li]}, LT1c rank{rank[lt]}")
    pd.concat(frames,ignore_index=True).to_csv(TABLES/"leave_one_target_type_out_all_neurons.csv.gz",index=False,compression="gzip")
    pd.DataFrame(summary).to_csv(TABLES/"leave_one_target_type_out_summary.csv",index=False)


def stage_boundary(g,args):
    """Missing output probability enters failure, rather than being rerouted.

    The denominator uses an anatomical synapse budget, not knowledge of any
    missing destination or of return paths through unmodeled brain regions.
    """
    if (TABLES/"boundary_summary.json").exists() and not args.force:
        if "hit_exact_non_target_sources" in json.loads((TABLES/"boundary_summary.json").read_text()):return
    path=TABLES/"output_budgets.csv"
    if not path.exists():raise FileNotFoundError("First generate tables/output_budgets.csv from original downstream:int metadata")
    budget=pd.read_csv(path).set_index("bodyId")
    total=g.meta.bodyId.map(budget.downstream_synapse_count).to_numpy(float)
    retained=np.bincount(g.pre,weights=g.weights,minlength=len(g.meta))
    missing=~np.isfinite(total);total[missing]=retained[missing]
    denominator=np.maximum(retained,total)
    survival=np.divide(retained,denominator,out=np.zeros(len(g.meta)),where=denominator>0)
    transition=g.transition.multiply(survival[:,None]).tocsr()
    actual=np.asarray(transition.sum(axis=1)).ravel()
    if not np.allclose(actual,survival,rtol=0,atol=1e-12):raise AssertionError("Open-boundary row probabilities disagree with anatomical budgets")
    begin=time.perf_counter();nwalks=5000000;seed=13102026
    result=simple_simulation(g,transition,g.targets,nwalks,seed)
    hits=int(result[0][0]);counts=result[1][0];effect=counts/hits;lo,hi=wilson(counts,hits)
    eligible=(~g.target_mask)&(retained>0);rank=ranks(effect,eligible)
    frame=g.meta.copy();frame["metadata_downstream_count"]=total;frame["retained_out_strength_recomputed"]=retained
    frame["output_normalization_denominator"]=denominator;frame["row_survival_probability"]=survival
    frame["successful_walks"]=hits;frame["visit_count"]=counts;frame["block_effect"]=effect
    frame["ci_low"]=lo;frame["ci_high"]=hi;frame["block_rank"]=rank;frame["is_target"]=g.target_mask
    frame.to_csv(TABLES/"boundary_node_effects.csv",index=False)
    primary=primary_frame(g);panel=np.unique(np.r_[displayed_panel(primary),np.flatnonzero(rank<=10)]).astype(np.int32)
    baseline=exact_hit(transition,g.target_mask,50,g.sources["uniform"]);rows=[]
    zero_step=0.0  # revised sources exclude all original targets
    closed_baseline=exact_hit(g.transition,g.target_mask,50,g.sources["uniform"])
    original_exact=pd.read_csv(TABLES/"structural_avoidance.csv").set_index("bodyId")
    for idx in panel:
        after=exact_hit(transition,g.target_mask,50,g.sources["uniform"],blocked=int(idx));obs=primary.iloc[idx];body=int(obs.bodyId)
        closed_exact=float(original_exact.loc[body,"block_effect_exact"]) if body in original_exact.index else (exact_hit(g.transition,g.target_mask,50,g.sources["uniform"])-exact_hit(g.transition,g.target_mask,50,g.sources["uniform"],blocked=int(idx)))/exact_hit(g.transition,g.target_mask,50,g.sources["uniform"])
        delta=(baseline-after)/baseline
        rows.append(dict(bodyId=body,cell_type=obs.cell_type,closed_block_rank=float(obs.block_rank),closed_block_mc=float(obs.block_effect),closed_block_exact=closed_exact,closed_block_exact_excluding_target_sources=closed_exact/(1-zero_step/closed_baseline),boundary_block_rank=float(rank[idx]),boundary_visit_count=int(counts[idx]),boundary_block_mc=float(effect[idx]),boundary_block_exact=float(delta),boundary_block_exact_excluding_target_sources=float(delta/(1-zero_step/baseline)),boundary_ci_low=float(lo[idx]),boundary_ci_high=float(hi[idx]),output_survival_probability=float(survival[idx]),retained_out_strength=float(retained[idx]),metadata_downstream_count=float(total[idx])))
    pd.DataFrame(rows).sort_values("closed_block_rank").to_csv(TABLES/"boundary_candidate_comparison.csv",index=False)
    save_json("boundary_summary.json",dict(walks=nwalks,seed=seed,horizon=50,source="uniform over original non-target nodes",successful_walks=hits,hit_mc=hits/nwalks,hit_exact=baseline,hit_exact_non_target_sources=(baseline-zero_step)/(1-zero_step),closed_hit_exact=closed_baseline,closed_hit_exact_non_target_sources=(closed_baseline-zero_step)/(1-zero_step),zero_step_success_mass=zero_step,zero_step_share_of_exact_success=zero_step/baseline,retained_weight_total=float(retained.sum()),metadata_downstream_total=float(total.sum()),missing_budget_nodes=int(missing.sum()),nodes_with_outgoing_mass_deficit=int(np.sum((survival>0)&(survival<1-1e-12))),seconds=time.perf_counter()-begin,interpretation="A sensitivity scenario: missing synaptic budget leads to failure; unseen destinations and return paths are not reconstructed or inferred.",normalization="W_ij / max(retained_out_strength_i, metadata_downstream_i); deficit goes to a cemetery state",rank_caution="Monte Carlo ranks can reflect very small interception counts and ties. Featured-candidate effects are additionally recomputed exactly.",sampled_top10=frame.nsmallest(10,"block_rank")[["bodyId","cell_type","block_effect","block_rank"]].to_dict(orient="records")))
    emit("BOUNDARY "+json.dumps(dict(exact_hit=baseline,mc_hit=hits/nwalks,successes=hits)))


def stage_summary(g,args):
    """Publish compact, machine-readable numbers for captions and prose."""
    primary=primary_frame(g)
    references=pd.read_csv(TABLES/"reference_matching_sensitivity.csv")
    avoidance=pd.read_csv(TABLES/"structural_avoidance.csv")
    carriage=pd.read_csv(TABLES/"current_node_aggregation.csv")
    sensitivity=pd.read_csv(TABLES/"graph_sensitivity_summary.csv")
    featured=pd.read_csv(TABLES/"graph_sensitivity_featured.csv")
    endpoint=pd.read_csv(TABLES/"endpoint_specific_effects.csv.gz")
    endpoint=endpoint[endpoint.source.eq("uniform")&endpoint.horizon.eq(50)]
    cumulative=pd.read_csv(TABLES/"cumulative_output_failure.csv")
    pairs=pd.read_csv(TABLES/"pairwise_overlap_top20.csv")
    all_conditions=pd.read_csv(TABLES/"all_neuron_robustness.csv.gz")
    types=pd.read_csv(TABLES/"type_level_effects.csv")
    types=types[types.source.eq("uniform")&types.horizon.eq(50)]
    details=[]
    for body in FEATURED:
        obs=primary[primary.bodyId.eq(body)].iloc[0]
        av=avoidance[avoidance.bodyId.eq(body)].iloc[0]
        ca=carriage[carriage.bodyId.eq(body)].iloc[0]
        ref=references[references.bodyId.eq(body)]
        sens=featured[featured.bodyId.eq(body)]
        ends=endpoint[endpoint.bodyId.eq(body)].sort_values("blocked_fraction_of_all_successes",ascending=False)
        across=all_conditions[all_conditions.bodyId.eq(body)]
        t=types[types.cell_type.eq(obs.cell_type)].iloc[0]
        # Expected traversal multiplicity is at least the probability of one
        # traversal. Check against exact effects rather than noisy estimates.
        if ca.outgoing_current_given_success+1e-10<av.block_effect_exact:
            raise AssertionError("Current/visitation lower bound failed")
        details.append(dict(bodyId=body,cell_type=obs.cell_type,block_rank=int(obs.block_rank),block_effect_mc=float(obs.block_effect),block_ci_low=float(obs.ci_low),block_ci_high=float(obs.ci_high),block_effect_exact=float(av.block_effect_exact),avoidance_effect=float(av.avoidance_effect),outgoing_current_given_success=float(ca.outgoing_current_given_success),sample_mean_visits_given_visited=float(ca.visits_given_visited_mc),type_neurons=int(t.neurons_in_type),type_union_effect=float(t.block_effect),six_condition_rank_min=int(across.block_rank.min()),six_condition_rank_max=int(across.block_rank.max()),reference_comparisons=[dict(neighborhood=int(row.neighborhood),sets=int(row.reference_sets),ratio=float(row.enrichment_ratio),percentile=float(row.descriptive_percentile),median=float(row.reference_median)) for row in ref.itertuples()],leading_endpoint_bodyId=int(ends.endpoint_bodyId.iloc[0]),leading_endpoint_type=ends.endpoint_type.iloc[0],leading_endpoint_share_of_intercepted=float(ends.blocked_fraction_of_all_successes.iloc[0]/obs.block_effect),sensitivity_ineligible_conditions=sens.loc[~sens.eligible,"condition"].to_list(),sensitivity_eligible_rank_min=int(sens["rank"].min()),sensitivity_eligible_rank_max=int(sens["rank"].max())))
    families=[]
    for family,group in sensitivity.groupby("family"):
        families.append(dict(family=family,conditions=len(group),median_spearman=float(group.spearman_effect.median()),min_spearman=float(group.spearman_effect.min()),max_spearman=float(group.spearman_effect.max()),median_top20_overlap=float(group.top20_overlap.median())))
    aggregate=dict(featured=details,sensitivity_families=families,cumulative=[dict(k=int(row.k),effect=float(row.effect),ci_low=float(row.ci_low),ci_high=float(row.ci_high),independence_benchmark=float(row.independence_benchmark)) for row in cumulative.itertuples()],pairwise_top20=dict(pairs=len(pairs),positive_covariance_pairs=int((pairs.covariance>0).sum()),negative_covariance_pairs=int((pairs.covariance<0).sum()),median_covariance=float(pairs.covariance.median()),minimum_covariance=float(pairs.covariance.min()),maximum_covariance=float(pairs.covariance.max())),numerical_checks=dict(exact_carriage_greater_than_exact_block_for_featured=True))
    if (TABLES/"boundary_summary.json").exists():
        boundary=json.loads((TABLES/"boundary_summary.json").read_text())
        comparison=pd.read_csv(TABLES/"boundary_candidate_comparison.csv")
        budget=pd.read_csv(TABLES/"output_budgets.csv").set_index("bodyId")
        retained=np.bincount(g.pre,weights=g.weights,minlength=len(g.meta))
        downstream=g.meta.bodyId.map(budget.downstream_synapse_count).to_numpy(float)
        denom=np.maximum(retained,downstream)
        survival=np.divide(retained,denom,out=np.zeros(len(g.meta)),where=denom>0)
        opened=g.transition.multiply(survival[:,None]).tocsr()
        times=pd.DataFrame(dict(step=np.arange(51)))
        for label,matrix in [("closed",g.transition),("boundary",opened)]:
            mass=np.zeros(len(g.meta));mass[g.sources["uniform"]]=1/len(g.sources["uniform"]);transpose=matrix.T.tocsr();hit_mass=[]
            for step in range(51):
                hit_mass.append(float(mass[g.target_mask].sum()));mass[g.target_mask]=0
                if step<50:mass=transpose@mass
            total=sum(hit_mass);mean=float(np.dot(np.arange(51),hit_mass)/total)
            times[f"{label}_hit_mass"]=hit_mass
            times[f"{label}_conditional_first_hit_probability"]=np.array(hit_mass)/total
            boundary[f"{label}_mean_steps_given_success"]=mean
            boundary[f"{label}_mean_steps_given_nonzero_step_success"]=float(np.dot(np.arange(51),hit_mass)/(total-hit_mass[0]))
        times.to_csv(TABLES/"boundary_first_hit_times.csv",index=False)
        save_json("boundary_summary.json",boundary)
        aggregate["boundary_scenario"]=boundary
        aggregate["boundary_featured"] = comparison[comparison.bodyId.isin(FEATURED)].to_dict(orient="records")
    save_json("analysis_summary.json",aggregate)
    save_json("execution_parameters.json",dict(primary=dict(replicates=4,walks_per_replicate=args.primary_walks,horizons=HORIZONS.tolist(),sources=list(g.sources),seed_rule="20261105 + 10000*source_index + replicate; source order uniform, early_visual; replicates 0..3"),exact_validation=dict(top_nodes=25,random_degree_quintile_nodes=25,selection_seed=5202601,horizon=50,source="uniform"),current=dict(horizon=50,source="uniform",method="Exact forward mass times residual backward hitting probability; all outgoing edge currents aggregated before normalization by exact success probability."),references=dict(main_sets=args.reference_sets,sensitivity_sets=100,walks_per_set=args.reference_walks,neighborhoods=[5,15],matching_seed_rule="6012026 + neighborhood",walk_seed_rule="7022026 + 1000*neighborhood + reference_set_index",reference_set_index="0-based"),avoidance=dict(horizon=50,source="uniform non-target, fixed over original non-target nodes",candidates="top25 primary + Nod1",method="deterministic sparse recurrence"),graded=dict(replicates=4,walks_per_replicate=args.primary_walks,probabilities=[.25,.5,.75,1],seed_rule="8102026 + replicate",horizon=50),cumulative=dict(walks=1000000,seed=9102026,horizon=50,ranking="primary discovery ranking",benchmark="individual marginals from same independent held-out ensemble"),graph_sensitivity=dict(walks_per_condition=200000,conditions=33,weight_randomization_seed_rule="10102026 + condition_index",walk_seed_rule="11102026 + condition_index",condition_order="10 unperturbed repeats, thresholds 2/5/10, sigma .1/.25 with5 repeats each, retention .9/.75 with5 repeats each; 0-based condition_index"),target_type_sensitivity=dict(walks_per_condition=500000,horizon=50,conditions=11,seed_rule="12102026 + omitted_type_index; lexicographically sorted original15 target types"),open_boundary=dict(walks=5000000,seed=13102026,horizon=50,normalization="retained W_ij / max(retained out_strength, metadata downstream:int)",source_rule="Uniform non-target sources; time-zero target starts excluded"),cache_policy="Completed stages are reused without recomputing. Use --stage all --force after changing graph inputs, target definitions, work budgets, seeds, or implementation. Cached-stage read time is not a simulation benchmark."))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["primary","exact","current","reference","avoidance","graded","cumulative","sensitivity","target_types","boundary","summary","supporting","all"],default="all")
    parser.add_argument("--canonical-dir",type=Path,help="Directory containing nodes.parquet and edges.parquet; defaults to data/canonical when packaged")
    parser.add_argument("--annotations-dir",type=Path,help="Directory containing neuron_compartment_membership.csv; defaults to data/annotations when packaged")
    parser.add_argument("--primary-walks",type=int,default=250000)
    parser.add_argument("--reference-sets",type=int,default=500)
    parser.add_argument("--reference-walks",type=int,default=100000)
    parser.add_argument("--force",action="store_true")
    args=parser.parse_args();TABLES.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    emit("Loading canonical graph");graph=load_graph(args.canonical_dir,args.annotations_dir);emit(f"Graph {len(graph.meta)} nodes {len(graph.weights)} edges; targets {len(graph.targets)}")
    stages={"primary":stage_primary,"exact":stage_exact,"current":stage_current,"reference":stage_reference,"avoidance":stage_avoidance,"graded":stage_graded,"cumulative":stage_cumulative,"sensitivity":stage_sensitivity,"target_types":stage_target_types,"boundary":stage_boundary,"summary":stage_summary}
    if args.stage=="all":
        for name,fn in stages.items():emit(f"Starting {name}");fn(graph,args)
    elif args.stage=="supporting":
        for name in ["graded","cumulative","sensitivity","target_types"]:
            emit(f"Starting {name}");stages[name](graph,args)
    else:stages[args.stage](graph,args)


if __name__=="__main__":main()
