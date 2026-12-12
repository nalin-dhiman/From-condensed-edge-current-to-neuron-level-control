#!/usr/bin/env python3
"""Build coordinate-independent neuron graphs; account for every exported edge.

Unresolved segments are not silently promoted to neurons. Their outgoing
probability allocation is preserved as a deficit, not redistributed. No soma
coordinate is required for inclusion. Full tables and original files are read
without modification. The neuronal-universe definitions are recorded below.
"""
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while b := f.read(8*1024*1024): h.update(b)
    return h.hexdigest()


def build(label, nodes, edge_path, cols, denominator=None):
    out = ROOT/'data'/label
    out.mkdir(exist_ok=True, parents=True)
    nodes = nodes.sort_values('bodyId').reset_index(drop=True)
    assert nodes.bodyId.is_unique
    index = pd.Index(nodes.bodyId)
    n = len(nodes)
    raw_out = np.zeros(n, np.float64)
    raw_in = np.zeros(n, np.float64)
    pp, qq, ww = [], [], []
    stats = dict(export_rows=0, export_weight=0, autapse_rows=0, autapse_weight=0,
                 neuronal_presynaptic_rows=0, neuronal_presynaptic_weight=0,
                 neuronal_pair_rows_including_autapses=0,
                 neuronal_pair_weight_including_autapses=0)
    table = feather.read_table(edge_path, columns=cols, memory_map=True)
    for batch in table.to_batches(max_chunksize=131072):
        p, q, w = [batch.column(j).to_numpy(zero_copy_only=False) for j in range(3)]
        assert np.all(w > 0)
        pre, post = index.get_indexer(p), index.get_indexer(q)
        auto = p == q
        pre_ok, post_ok = pre >= 0, post >= 0
        pair = pre_ok & post_ok
        keep = pair & ~auto
        stats['export_rows'] += len(w); stats['export_weight'] += int(w.sum())
        stats['autapse_rows'] += int(auto.sum()); stats['autapse_weight'] += int(w[auto].sum())
        stats['neuronal_presynaptic_rows'] += int(pre_ok.sum())
        stats['neuronal_presynaptic_weight'] += int(w[pre_ok].sum())
        stats['neuronal_pair_rows_including_autapses'] += int(pair.sum())
        stats['neuronal_pair_weight_including_autapses'] += int(w[pair].sum())
        # Autapses are removed before defining both raw and retained budgets.
        np.add.at(raw_out, pre[pre_ok & ~auto], w[pre_ok & ~auto])
        np.add.at(raw_in, post[post_ok & ~auto], w[post_ok & ~auto])
        pp.append(pre[keep].astype(np.int32)); qq.append(post[keep].astype(np.int32))
        ww.append(w[keep].astype(np.float64))
    del table
    p, q, w = np.concatenate(pp), np.concatenate(qq), np.concatenate(ww)
    W = sparse.csr_matrix((w, (p, q)), shape=(n,n))
    W.sum_duplicates(); W.sort_indices()
    nodes['in_strength'] = np.asarray(W.sum(axis=0)).ravel()
    nodes['out_strength'] = np.asarray(W.sum(axis=1)).ravel()
    nodes['in_degree'] = np.bincount(W.indices, minlength=n)
    nodes['out_degree'] = np.diff(W.indptr)
    nodes['export_out_strength'] = raw_out
    nodes['export_in_strength'] = raw_in
    if denominator is None:
        budget = raw_out
        budget_rule = 'All non-autaptic exported outputs, including those to unresolved segments and non-neuronal bodies.'
    else:
        budget = nodes.bodyId.map(denominator).to_numpy(float)
        assert np.all(np.isfinite(budget)) and np.all(budget >= 0)
        budget_rule = 'max(neuron-neuron retained strength, original downstream:int); metadata includes output outside the regional edge export.'
    nodes['output_budget'] = np.maximum(budget, nodes.out_strength)
    nodes['output_retained_fraction'] = np.divide(nodes.out_strength, nodes.output_budget,
                                                  out=np.zeros(n), where=nodes.output_budget>0)
    nodes.to_parquet(out/'nodes.parquet', index=False)
    sparse.save_npz(out/'weights.npz', W)
    stats.update(neurons=n, edges=W.nnz, synapses=int(W.sum()),
                 source_file=edge_path.name, source_sha256=sha(edge_path),
                 budget_rule=budget_rule, coordinate_filter=False,
                 zero_incident_neurons=int(((nodes.in_strength+nodes.out_strength)==0).sum()),
                 budget_raised_to_retained_count=int((budget < nodes.out_strength).sum()),
                 retained_budget_fraction=float(W.sum()/nodes.output_budget.sum()))
    (out/'provenance.json').write_text(json.dumps(stats, indent=2)+'\n')
    print(label, json.dumps(stats), flush=True)
    return nodes, stats


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--raw-dir',type=Path,required=True,help='Regional neuPrint Feather table directory')
    parser.add_argument('--cns-raw-dir',type=Path,required=True,help='Official CNS Feather table directory')
    args=parser.parse_args(); start=time.time()
    raw=args.raw_dir
    columns=[':ID(Body-ID)','type:string','instance:string','status:string',
             'somaLocation:point{srid:9157}',':LABEL','downstream:int']
    t=feather.read_table(raw/'Neuprint_Neurons.feather', columns=columns, memory_map=True)
    keep=pc.and_(pc.match_substring(t[':LABEL'],';Neuron;'),
                 pc.invert(pc.fill_null(pc.equal(t['status:string'],'Glia'),False)))
    n=t.filter(keep).to_pandas().rename(columns={':ID(Body-ID)':'bodyId',
        'type:string':'cell_type','instance:string':'instance','status:string':'status',
        'somaLocation:point{srid:9157}':'soma_location'})
    n['has_soma']=n.soma_location.notna()
    n['superclass']='regional_neuron_label'
    n['cell_type']=n.cell_type.fillna('');n['instance']=n.instance.fillna('')
    denominator=n.set_index('bodyId')['downstream:int']
    build('region_no_coordinates', n.drop(columns=[':LABEL','downstream:int']),
          raw/'Neuprint_Neuron_Connections.feather',
          [':START_ID(Body-ID)',':END_ID(Body-ID)','weight:int'],denominator)
    del t,n
    p=args.cns_raw_dir
    n=pd.read_feather(p/'body-annotations-male-cns-v1.0-minconf-0.5.feather')
    # Official superclass annotations define precisely 166,700 neuronal bodies.
    n=n[n.superclass.notna()].copy()
    n['has_soma']=n.somaLocation.notna()
    n['soma_location']=n.somaLocation.map(lambda x: json.dumps(x.tolist()) if x is not None else None)
    n=n.rename(columns={'type':'cell_type'})
    for col in ['cell_type','instance']:n[col]=n[col].fillna('')
    n=n[['bodyId','cell_type','instance','status','superclass','somaSide','rootSide',
         'has_soma','soma_location','class','subclass']]
    build('whole_cns',n,p/'connectome-weights-male-cns-v1.0-minconf-0.5.feather',
          ['body_pre','body_post','weight'])
    print('Build seconds',time.time()-start,flush=True)


if __name__=='__main__': main()
