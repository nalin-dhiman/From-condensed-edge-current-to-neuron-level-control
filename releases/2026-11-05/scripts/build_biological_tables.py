#!/usr/bin/env python3
"""Extract original output budgets and quantify retained connection coverage.

The raw neuPrint table fields pre:int and downstream:int count different things:
presynaptic sites and downstream synaptic connections, respectively. Neither is
an inferred physiological transmission rate. The original export is required
only to regenerate these metadata tables; output_budgets.csv is distributed with
the numerical inputs used for the transport analysis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.compute as pc

FEATURED = [10051, 10764, 12236, 10231, 16474, 11169]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, required=True,
                        help='Original optic-lobe-v1.1-neuprint-tables directory')
    parser.add_argument('--canonical-dir', type=Path,
                        default=Path(__file__).resolve().parents[2] /
                        'Phase1_Canonical_Build/v2_b/canonical')
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'tables')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_parquet(args.canonical_dir / 'nodes.parquet',
                             columns=['bodyId', 'type', 'out_degree', 'out_strength'])
    raw = pd.read_feather(args.raw_dir / 'Neuprint_Neurons.feather',
                           columns=[':ID(Body-ID)', 'bodyId:long', 'type:string',
                                    'pre:int', 'downstream:int'])
    raw = raw.rename(columns={':ID(Body-ID)': 'bodyId'})
    raw = raw.loc[raw.bodyId.isin(nodes.bodyId)].set_index('bodyId')
    assert (raw.index.to_numpy() == raw['bodyId:long'].to_numpy()).all()
    joined = nodes.set_index('bodyId').join(raw[['pre:int', 'downstream:int']],
                                           validate='one_to_one')
    assert len(joined) == len(nodes)
    assert joined['downstream:int'].notna().all()
    assert joined['downstream:int'].ge(0).all()
    budget = joined[['downstream:int', 'out_strength']].rename(columns={
        'downstream:int': 'downstream_synapse_count',
        'out_strength': 'retained_out_strength'})
    budget['downstream_synapse_count'] = budget.downstream_synapse_count.astype('int64')
    budget.to_csv(args.output_dir / 'output_budgets.csv', index=True)
    print(f'Wrote output_budgets.csv: {len(budget)} original body identifiers', flush=True)

    # Iterate record batches to avoid loading the large raw connection table.
    reader = ipc.open_file(pa.memory_map(str(args.raw_dir / 'Neuprint_Neuron_Connections.feather')))
    counts = {body: {'degree': 0, 'weight': 0, 'ol_right_posts': 0, 'roi_matches': True}
              for body in FEATURED}
    featured = np.array(FEATURED, dtype=np.uint64)
    edge_rows = 0
    equal_rows = 0
    missing_roi_rows = 0
    total_weight = 0
    total_ol_posts = 0
    roi_pattern = r'"OL\(R\)"\s*:\s*\{[^}]*"post"\s*:\s*(?P<post>[0-9]+)'
    for batch_index in range(reader.num_record_batches):
        batch = reader.get_batch(batch_index)
        pre = batch.column(batch.schema.get_field_index(':START_ID(Body-ID)')).to_numpy()
        selected = np.flatnonzero(np.isin(pre, featured))
        weights = batch.column(batch.schema.get_field_index('weight:int'))
        roi_info = batch.column(batch.schema.get_field_index('roiInfo:string'))
        extracted = pc.struct_field(pc.extract_regex(roi_info, roi_pattern), 'post')
        no_value = pc.or_(pc.is_null(extracted), pc.equal(pc.fill_null(extracted, ''), ''))
        posts = pc.cast(pc.if_else(no_value, '0', extracted), pa.int64())
        edge_rows += batch.num_rows
        equal_rows += int(pc.sum(pc.cast(pc.equal(weights, posts), pa.int64())).as_py())
        missing_roi_rows += int(pc.sum(pc.cast(no_value, pa.int64())).as_py())
        total_weight += int(pc.sum(weights).as_py())
        total_ol_posts += int(pc.sum(posts).as_py())
        for index in selected:
            body, weight = int(pre[index]), int(weights[int(index)].as_py())
            roi = json.loads(roi_info[int(index)].as_py())
            right_posts = int(roi.get('OL(R)', {}).get('post', 0))
            counts[body]['degree'] += 1
            counts[body]['weight'] += weight
            counts[body]['ol_right_posts'] += right_posts
            counts[body]['roi_matches'] &= weight == right_posts
    rows = []
    for body in FEATURED:
        meta, exported = joined.loc[body], counts[body]
        raw_weight = exported['weight']
        metadata_count = meta['downstream:int']
        rows.append(dict(bodyId=body, cell_type=meta['type'],
            raw_export_out_degree=exported['degree'], raw_export_out_weight=raw_weight,
            canonical_out_degree=int(meta.out_degree), canonical_out_weight=meta.out_strength,
            canonical_over_raw_weight=meta.out_strength/raw_weight if raw_weight else np.nan,
            metadata_presynaptic_sites=int(meta['pre:int']),
            metadata_downstream_connections=int(metadata_count),
            raw_weight_over_metadata_downstream=raw_weight/metadata_count if metadata_count else np.nan,
            canonical_weight_over_metadata_downstream=meta.out_strength/metadata_count if metadata_count else np.nan,
            exported_ol_right_post_connections=exported['ol_right_posts'],
            all_raw_edge_weights_match_ol_right_posts=exported['roi_matches']))
    pd.DataFrame(rows).to_csv(args.output_dir / 'candidate_retained_coverage.csv', index=False)
    print('Wrote candidate_retained_coverage.csv: six individual candidate bodies', flush=True)
    scope = dict(raw_edge_rows=edge_rows, weight_equals_ol_right_posts_rows=equal_rows,
                 missing_ol_right_post_rows=missing_roi_rows,
                 total_exported_weight=total_weight, total_ol_right_posts=total_ol_posts)
    pd.DataFrame([scope]).to_csv(args.output_dir / 'exported_edge_scope.csv', index=False)
    print(f'Right optic-lobe weight identity: {equal_rows}/{edge_rows} raw edges', flush=True)


if __name__ == '__main__':
    main()
