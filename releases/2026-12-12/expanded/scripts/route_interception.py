"""Finite-horizon route interception for stochastic/substochastic graphs.

Sampling successful paths directly uses the finite-horizon Doob transform.
The estimator is the same conditional distinct-visit probability for output-block effects. Direct sampling concentrates computation on
successful paths, including rare-success budget models.
"""
import numpy as np
from numba import njit
from scipy import sparse


def transition(weights, budget=None):
    strength=np.asarray(weights.sum(axis=1),dtype=float).ravel()
    den=strength if budget is None else np.maximum(strength,np.asarray(budget,float))
    scale=np.divide(1.,den,out=np.zeros_like(den),where=den>0)
    p=sparse.diags(scale) @ weights
    p=p.tocsr();p.sort_indices()
    if p.data.size and (p.data.min()<0 or np.asarray(p.sum(axis=1)).max()>1+1e-12):
        raise ValueError('Invalid transition matrix')
    return p


def backward(p, targets, horizon):
    mask=np.zeros(p.shape[0],bool);mask[targets]=True
    h=np.empty((horizon+1,p.shape[0]),float);h[0]=mask
    for k in range(1,horizon+1):
        h[k]=p @ h[k-1];h[k,mask]=1.
    return h


def endpoint_probabilities(p,targets,mu,horizon,blocked=()):
    """First-arrival mass per endpoint, all other endpoints absorbing failure.

    Blocking means zeroing a neuron's outgoing row with no redistribution.
    Multiple blocked neurons compute a union effect exactly.
    """
    targets=np.asarray(targets,int);blocked=np.atleast_1d(blocked).astype(int)
    mass=mu.copy();out=mass[targets].copy();mass[targets]=0;mass[blocked]=0
    pt=p.T.tocsr()
    for _ in range(horizon):
        mass=pt @ mass
        out+=mass[targets];mass[targets]=0;mass[blocked]=0
    return out


@njit(cache=True)
def _sample(indptr,indices,prob,h,target_mask,source_cdf,type_codes,ntypes,draws,seed):
    np.random.seed(seed)
    n=h.shape[1];H=h.shape[0]-1
    counts=np.zeros(n,np.int64);type_counts=np.zeros(ntypes,np.int64)
    endpoint_counts=np.zeros(n,np.int64);lengths=np.zeros(H+1,np.int64)
    seen=np.zeros(n,np.int64);seen_type=np.zeros(ntypes,np.int64)
    for run in range(draws):
        cur=np.searchsorted(source_cdf,np.random.random(),side='right')
        if cur>=n:cur=n-1
        stamp=run+1
        for step in range(H+1):
            if target_mask[cur]:
                endpoint_counts[cur]+=1;lengths[step]+=1
                break
            if seen[cur]!=stamp:
                counts[cur]+=1;seen[cur]=stamp
            code=type_codes[cur]
            if code>=0 and seen_type[code]!=stamp:
                type_counts[code]+=1;seen_type[code]=stamp
            remaining=H-step
            if remaining==0:raise ValueError('Conditioned path failed at horizon')
            u=np.random.random()*h[remaining,cur]
            acc=0.;next_node=-1;fallback=-1
            for j in range(indptr[cur],indptr[cur+1]):
                nxt=indices[j];a=prob[j]*h[remaining-1,nxt]
                if a>0:fallback=nxt
                acc+=a
                if u<acc:
                    next_node=nxt;break
            if next_node<0:next_node=fallback
            if next_node<0:raise ValueError('No successful continuation')
            cur=next_node
    return counts,type_counts,endpoint_counts,lengths


def sample_successful(p,targets,mu,horizon,draws,seed,type_codes=None,ntypes=0):
    h=backward(p,targets,horizon)
    success=float(mu @ h[-1])
    if success<=0:raise ValueError('No successful paths under this source rule')
    cdf=np.cumsum(mu*h[-1]/success);cdf[-1]=1.
    mask=np.zeros(p.shape[0],bool);mask[targets]=True
    if type_codes is None:type_codes=np.full(p.shape[0],-1,np.int32)
    result=_sample(p.indptr,p.indices,p.data,h,mask,cdf,type_codes,ntypes,draws,seed)
    assert result[2].sum()==draws and result[3].sum()==draws
    return success,result


def wilson(counts,total):
    z=1.959963984540054;p=counts/total;den=1+z*z/total
    mid=(p+z*z/(2*total))/den
    half=z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return mid-half,mid+half
