# Data dictionary

## Graph inputs

The reference graph uses `regional_reference/data/canonical/nodes.parquet`
and `edges.parquet`. Body IDs identify reconstructed fly neuronal bodies.
Edge columns `pre`, `post` and `s_ij` specify presynaptic body, postsynaptic
body and positive synaptic-contact count. Soma coordinates and compartment
annotations support reference matching and spatial plots.

Each expanded graph contains:

- `nodes.parquet`: ordered body IDs, cell-type/instance annotations, status,
  soma availability, graph degrees/strengths, exported outputs and output budget.
- `weights.npz`: SciPy CSR matrix aligned to node order. Entry `(i,j)` is the
  retained contact count from node `i` to node `j`.
- `provenance.json`: source identity, exported/retained counts, coordinate
  selection rule, denominator definition and coverage.

`in_strength` and `out_strength` count retained neuronal contacts.
`export_out_strength` includes non-autaptic exported destinations outside
the retained neuronal-pair graph. `output_budget` is at least retained
out-strength. `output_retained_fraction` divides retained out-strength by
that budget, with zero for a zero denominator. Regional budgets use downstream
metadata; CNS budgets use all exported non-autaptic allocations from neuronal
presynaptic bodies.

## Per-condition results

- `summary.json`: graph/rule/horizon, source/target counts, exact baseline,
  successful draws, seeds, mean successful path length and repeat overlap.
- `all_neurons.csv.gz`: annotations, distinct-visit counts, block effects,
  Wilson intervals, eligible ranks and replicate effects.
- `selected_exact.csv`: exact block effects and absolute access losses for
  leading and featured candidates.
- `per_target.csv`: endpoint identities, strengths, exact first-arrival
  probabilities, shares of success and sampled arrivals.
- `candidate_per_target_exact.csv`: candidate-by-endpoint baseline, absolute
  loss, endpoint-conditional loss and contribution to pooled loss.
- `local_feature_comparison.csv`: correlations and top-20 overlaps for
  in/out degree and strength over eligible non-target bodies.
- `top20_union_comparison.csv`: exact joint block losses for interception
  and in-strength selections.
- `type_union_effects.csv`: sampled probability of visiting any non-target
  member of each type on a successful path.

Effects store fractions unless explicitly labelled as percentages.
Target and zero-output ranks are missing. Target absorption records competing
first arrivals. Ratios with zero denominators remain missing.

## Additional outputs

`all_conditions_summary.csv` combines 13 expanded conditions.
`common_sources_exact.csv` and `common_source_ids.csv.gz` describe scope
comparisons with identical source and target IDs.
`output_coverage_denominators.csv` distinguishes raw regional, retained
reference, rebuilt regional neuronal, CNS neuronal and metadata denominators.
`target_annotations.csv` supplies anatomical classifications and the fixed
readout definition.

`whole_cns_matched_targets/` contains matching pools, sampled endpoint sets,
per-set effects, summaries and parameters. `looming_wiring_control/` contains
LC4-to-DNp02/DNp11 contact counts, one-step probabilities and endpoint access.

## Metadata

`expanded/metadata/source_files.json` records official CNS URLs, sizes and hashes.
`regional_preprocessing.csv` accounts for regional annotation/soma filters.
`source_composition.csv` records legacy/corrected source-label counts.
`body_identity.csv` compares reference and CNS body/type annotations.
