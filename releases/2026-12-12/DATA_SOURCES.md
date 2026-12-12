# Source datasets and attribution

## Regional visual-system data

Dataset: `optic-lobe:v1.1`, public neuPrint neuron and connection tables.
Regional weights count right-optic-lobe postsynaptic contacts.

- Nern et al. (2025), *Connectome-driven neural inventory of a complete visual system*. <https://doi.org/10.1038/s41586-025-08746-0>
- Dataset documentation: <https://reiserlab.github.io/male-drosophila-visual-system-connectome/>

Original provider terms and attribution apply to these data and annotations.

## CNS data

Dataset: official `male-cns:v1.0` flat-connectome exports, minimum synapse
confidence 0.5. Source URLs, byte sizes and SHA256 hashes are in
[`expanded/metadata/source_files.json`](expanded/metadata/source_files.json).
Processed graphs preserve original body IDs and contact weights. Per-graph
provenance records specify neuronal selection, autapse exclusions and budgets.

- Berg et al. (2026), *Sexual dimorphism in the complete Drosophila male central nervous system connectome*. <https://doi.org/10.1016/j.cell.2026.08.015>
- Provider directory: <https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/>
- CNS source-data license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Anatomical and pathway annotations

Individual classifications link to FlyBase ontology entries in the distributed
tables. The LC4-to-DNp02/DNp11 wiring comparison uses:

- Dombrovski et al. (2023), *Synaptic gradients transform object location to action*. <https://doi.org/10.1038/s41586-022-05562-8>

This release introduces no new software license and does not relicense
third-party datasets or assets. Source-data rights and attribution remain
with their original providers.
