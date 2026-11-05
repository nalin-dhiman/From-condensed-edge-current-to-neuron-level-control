# Neuron-level transport vulnerability

Analysis software, graph inputs, numerical outputs, and figures for measuring
finite-horizon structural access in a *Drosophila* visual connectome.

**Current release: [2026-11-05](releases/2026-11-05/).** Use this directory for
the curated 15-target analysis. The older files at the repository root and
the existing interactive explorer are historical resources, described below.

## Current release

The release contains a standalone Python workflow with explicit target
identities, source populations, transition rules, random seeds, and analytical
tests. It supports individual-neuron and cell-type output blocks, successful-path
edge current, structural removal with renormalization, matched endpoint
comparisons, combined blocks, and sensitivity to graph weights and output budgets.

| Resource | Location |
|---|---|
| Executable workflow and input checker | [scripts](releases/2026-11-05/scripts/) |
| Compact canonical graph and compartment annotations | [data](releases/2026-11-05/data/) |
| Numerical outputs and biological input definitions | [tables](releases/2026-11-05/tables/) |
| Regenerated PDF/PNG visualizations | [figures](releases/2026-11-05/figures/) |

No article, supplementary document, submission letter, or private working notes
are distributed in this repository.

## Install and check

Use Python 3.12 and the release's pinned dependencies:

```sh
git clone https://github.com/nalin-dhiman/From-condensed-edge-current-to-neuron-level-control.git
cd From-condensed-edge-current-to-neuron-level-control/releases/2026-11-05
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
python scripts/check_inputs.py
python -m unittest discover -s scripts -p 'test_*.py' -v
```

The input checker verifies graph dimensions, synapse weights, identifiers,
endpoint membership, cached node degrees and strengths, the curated targets,
the 701-cell early-visual source set, and output-budget normalization.
The six analytical tests check finite horizons, target absorption, failure
states, current factorization, distinct visits, type unions, graded failures,
and substochastic transitions.

## Recompute and visualize

Run these commands from `releases/2026-11-05/`:

```sh
python scripts/run_transport_analysis.py --stage all --force
python scripts/make_submission_figures.py --tables-dir tables --figures-dir figures
```

`--force` recomputes the numerical outputs and replaces generated tables.
Keep an untouched copy when comparing recomputed and archived results.
Without `--force`, completed stages reuse their saved outputs. Input-directory
and work-budget options are listed by `--help`.

The complete workflow includes 500 matched reference sets, a further 100 sets
for matching sensitivity, 33 graph/sampling conditions, 11 target-type
omissions, and a five-million-walk output-budget scenario. It needs adequate
RAM for several million edges. Figure generation also requires LaTeX with
Latin Modern fonts, `dvipng`, and Ghostscript for the configured text rendering.
No credentials or online data access are required for transport recomputation.

`tables/execution_parameters.json` records the work budgets and seed rules;
`tables/analysis_summary.json` provides a compact numerical summary. Numerical
tables are the source of the figures, and regenerating figures does not rerun
the transport simulations.

## Reference values for this version

These values can be used to check the supplied outputs. The primary condition
uses uniform sources over the original graph nodes, 15 descending-neuron
targets, and a 50-transition budget.

| Output | Value |
|---|---:|
| Graph | 46,463 neurons; 6,099,492 directed connections |
| Retained synapses | 23,753,506 |
| Curated targets | 15 bodies; 11 descending-neuron types |
| Exact primary target-hit probability | 0.0438266644 |
| Exact Li39 output-block effect | 9.3652% |
| Exact LT1c output-block effect | 5.6438% |
| Top-10 cumulative block effect, independent evaluation | 39.23% |
| Top-100 cumulative block effect, independent evaluation | 80.75% |
| Successful-path current on the largest 1% of edges | 32.47% |

Effects depend on the model configuration. With missing output budget sent
to failure, the exact hit probability is 0.0006268007; the corresponding
Li39 and LT1c block effects are 0.2910% and 0.03319%. These comparisons retain
the original uniform source convention, including target starts. Exact values
with target-start sources excluded are supplied separately.

The current target table excludes DN1a circadian neurons. Matched endpoint
outputs are descriptive ratios, percentiles, and distributions; they do not
provide a false-discovery-controlled candidate list. Undefined ranks after
loss of all outgoing connections are recorded explicitly. Simulation intervals
describe sampling error for the specified graph process, rather than biological
variation or experimental effects.

## Data scope and provenance

The graph derives from the public `optic-lobe:v1.1` neuPrint export. Connection
weights count postsynaptic contacts in the right optic lobe. Autapses,
connections requiring missing endpoint coordinates, and resulting isolated
nodes are excluded. Compact inputs preserve all graph rows, original body
identifiers, synapse counts, and required attributes. Coordinates represent
soma locations.

Neuron-level downstream metadata provide a broader output budget than the
retained regional edges. The alternative transition rule divides a retained
weight by the maximum of retained outgoing strength and the metadata output
count; missing probability enters a failure state. This is an explicit
sensitivity scenario and does not reconstruct unrepresented destinations or
return paths. Walks measure structural accessibility, with no assigned spike
dynamics, transmission sign, or physiological time per step.

Source resources:

- [Male visual-system connectome and cell catalog](https://reiserlab.github.io/male-drosophila-visual-system-connectome/).
- Nern et al. (2025), [Connectome-driven neural inventory of a complete visual system](https://doi.org/10.1038/s41586-025-08746-0).
- Dhiman and Panwar (2026), earlier edge-level analysis:
  [Flow condensation and nonlinear fragility in spatially embedded directed networks](https://doi.org/10.1016/j.physa.2026.131773).

## Historical resources

The existing root-level `data/`, `scripts/`, `results/`, `docs/`, and `tests/`
belong to the earlier 17-target analysis and its historical 11-target naming
filter. Their candidate classifications, adjusted statistics, and numerical
values are not the current 15-target results. In particular,
`tests/test_release.py` checks the historical release; use the checks inside
`releases/2026-11-05/` for the current workflow.

The [live interactive explorer](https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/)
and [downloadable interactive HTML](results/figures/advanced/interactive_connectome_control_map.html)
also display the historical analysis. They have not been regenerated for the
current target definition or output-budget comparisons.

## Citation and reuse

[CITATION.cff](CITATION.cff) identifies this software/data release and its
authors, Nalin Dhiman and Siddharth Panwar, Indian Institute of Technology Mandi.
The published edge-level reference above has its own DOI; no article DOI is
assigned here to the current software release.

No general software license has been selected for this repository. Source data
remain subject to their providers' terms. Historical FlyLight images retain
their separate attribution and reuse requirements in
[THIRD_PARTY_ASSETS.md](docs/THIRD_PARTY_ASSETS.md).

Contact: Nalin Dhiman — `d24008@students.iitmandi.ac.in`.
