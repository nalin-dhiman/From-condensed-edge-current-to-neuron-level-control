"""Scope comparison with identical source body IDs and target body IDs."""
from analyze_scope import *

n0=pd.read_parquet(REFERENCE/'data/canonical/nodes.parquet')
e0=pd.read_parquet(REFERENCE/'data/canonical/edges.parquet')
index=pd.Index(n0.bodyId);pre=index.get_indexer(e0.pre);post=index.get_indexer(e0.post)
W0=sparse.csr_matrix((e0.s_ij,(pre,post)),shape=(len(n0),len(n0)))
n0=n0.rename(columns={'type':'cell_type'})
n1,W1=load('region_no_coordinates');n2,W2=load('whole_cns')
common=np.setdiff1d(np.intersect1d(np.intersect1d(n0.bodyId,n1.bodyId),n2.bodyId),TARGETS)
rows=[]
for name,n,W in [('reference_regional',n0,W0),('coordinate_free_regional',n1,W1),('whole_cns',n2,W2)]:
    t=indices(n,TARGETS);mu=np.zeros(len(n));mu[indices(n,common)]=1/len(common)
    for rule in (['closed','budget'] if name!='reference_regional' else ['closed']):
        P=transition(W,n.output_budget if rule=='budget' else None)
        base=endpoint_probabilities(P,t,mu,50).sum()
        for i in indices(n,FEATURED):
            after=endpoint_probabilities(P,t,mu,50,blocked=[i]).sum()
            rows.append(dict(graph=name,rule=rule,sources=len(common),bodyId=int(n.bodyId.iloc[i]),cell_type=n.cell_type.iloc[i],
                baseline_exact=base,effect_exact=float((base-after)/base)))
pd.DataFrame(rows).to_csv(OUT/'common_sources_exact.csv',index=False)
pd.DataFrame({'bodyId':common}).to_csv(OUT/'common_source_ids.csv.gz',index=False)
print(pd.DataFrame(rows).to_string(index=False))
