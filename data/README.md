# Data provenance and packaging

## Canonical graph

`canonical/nodes.parquet` and `canonical/edges.parquet` are compact,
analysis-complete versions of the canonical graph built from the public
Janelia/neuPrint `optic-lobe:v1.1` dataset.

The distribution files retain all 46,463 neurons and 6,099,492 directed edges
used in the analysis. Only unused node columns and redundant edge fields were
omitted. Edge distance is reconstructed exactly from the retained node
centroids when the graph is loaded. Parquet compression was changed to
Zstandard level 19 to keep the release compact and directly cloneable.

Canonical-build parameters:

| Parameter | Value |
|---|---|
| Weight mapping | Linear synapse count |
| Minimum synapses | 1 |
| Autapses | Removed |
| Missing positions | Dropped |
| Seed | 42 |
| Strict build mode | True |
| Total retained synapse weight | 23,753,506 |

The original build summary is retained in `canonical/summaries.json`. The
distribution checksums in `canonical/SHA256SUMS` apply to the compact files in
this repository, not the larger upstream canonical Parquet files.

## Annotation tables

- `annotations/descending_neurons.csv`: primary 17-neuron target set.
- `annotations/DN_identification_audit.csv`: legacy 27-row target audit.
- `annotations/DN_validated_list.csv`: body ID and final-inclusion flag needed
  for the strict 11-target sensitivity definition.
- `annotations/neuron_compartment_membership.csv`: compartment assignments.
- `annotations/neuron_type_groups.csv`: cell types, compartments, and type
  groups used for metadata completion and type-level analysis.

The 46,463-row strict-target table was column-reduced to the two fields consumed
by the released code. Row identities and final-inclusion values are unchanged.

## Reagent-search imagery

`reagent_images/` contains five FlyLight maximum-intensity projections. They
are bundled solely to reproduce the reagent-image audit figure. The associated
line annotations, source URLs, biological-match assessments, and reuse terms
are in `reagent_image_metadata.csv`.

These images are proxies or mismatches and must not be described as anatomical
or experimental validation of a ranked neuron.

## Derived data

All archived result tables are in `../results/tables/`. Large repeated-row
tables use gzip-compressed CSV or Zstandard Parquet. The robustness archive
stores body IDs and measurements; repeated neuron annotations can be joined
from the canonical node and annotation tables. No hidden database is required.
