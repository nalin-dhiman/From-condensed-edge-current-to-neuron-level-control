# Data dictionary

## Canonical inputs

### `data/canonical/nodes.parquet`

One row per neuron.

| Column | Meaning |
|---|---|
| `bodyId` | neuPrint neuron identifier |
| `type` | cell-type annotation used as the primary type label |
| `flywireType:string` | optional cross-resource type annotation |
| `instance:string` | annotated instance/side label |
| `hemilineage:string` | optional hemilineage annotation |
| `predictedNt:string` | predicted neurotransmitter annotation |
| `consensusNt:string` | consensus neurotransmitter annotation |
| `x`, `y`, `z` | canonical neuron-centroid coordinates |
| `in_degree`, `out_degree` | directed neighbor counts |
| `in_strength`, `out_strength` | summed incoming/outgoing synapse counts |

### `data/canonical/edges.parquet`

One row per directed neuron pair retained in the canonical graph.

| Column | Meaning |
|---|---|
| `pre` | presynaptic body ID |
| `post` | postsynaptic body ID |
| `s_ij` | retained synapse count; transition weight |

The exact Euclidean edge distance is derived at load time from the `x`, `y`,
and `z` node-centroid fields rather than duplicated in every edge row.

Transition probabilities are row-normalized as
`P(pre, post) = s_ij / sum_post s_ij`.

## Principal result tables

### `exhaustive_all_neuron_ablation_primary.parquet`

Primary 17-target, uniform-source, 50-step result for every neuron. Important
fields include `ablation_rank`, `relative_drop_all_outgoing_mc`, Wilson interval
bounds, graph degree/strength, target status, and successful-path visit counts.

### `all_neuron_ablation_robustness.parquet`

Neuron effects across two target definitions, two source definitions, and
horizons 20, 50, and 100. Repeated neuron annotations are normalized out of
this table and can be joined by `bodyId` from `nodes.parquet` and the annotation
tables.

### `flow_definition_candidate_ranks.csv.gz`

Neuron-level incident rankings under forward target-seeded PageRank,
reverse-target PageRank, and finite-horizon successful-path current.

### `matched_random_target_specificity_summary.csv`

Observed candidate effects compared with 200 matched alternative-target sets.
Includes empirical exceedance probability, BH-adjusted value, observed
percentile, and observed-to-random-median enrichment ratio.

### `integrated_candidate_evidence.csv`

Joined specificity and structural-avoidance evidence. `integrated_class` is a
model-based classification, not an experimental phenotype.

### `structural_avoidance_sensitivity.csv`

Exact response after deleting a candidate and all incident edges and
renormalizing surviving presynaptic outputs.

### `graph_uncertainty_rank_stability.csv`

Rank agreement and top-20 overlap for edge thresholds, mean-preserving weight
noise, and binomial synapse thinning.

### `cumulative_topk_neuron_output_failure.csv`

Observed path-union loss after blocking nested top-*k* neuron sets, Wilson
intervals, and the conditional-independence benchmark.

### `target_match_balance_summary.csv`

Standardized-difference diagnostics for target matching. These diagnostics must
be consulted when interpreting target-enrichment results.

### `imported_image_reuse_audit.csv`

Source, license, annotation, match assessment, and reuse restriction for each
bundled FlyLight image.

## Confidence intervals and adjusted values

Monte Carlo intervals are Wilson binomial intervals conditional on successful
baseline paths. They do not represent uncertainty in synapse reconstruction or
between-animal variation. BH-adjusted values control the false-discovery rate
within the evaluated candidate panel only.
