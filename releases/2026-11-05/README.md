# Neuron-level transport vulnerability

Code and data for *Neuron-level transport vulnerability in
a Drosophila visual connectome*. Release `2026-11-05`, Python 3.12.
Journal: *Neuroinformatics*. Authors: Nalin Dhiman and Siddharth Panwar.
Both authors are affiliated with the School of Computing and Electrical
Engineering, Indian Institute of Technology Mandi, Mandi, Himachal Pradesh,
India. Correspondence: Nalin Dhiman, <d24008@students.iitmandi.ac.in>.

This resource measures finite-horizon structural access on a directed,
synapse-weighted graph. A walk is not a spike, a transition has no assigned
physical duration, and a block effect is not a measured behavioral effect.
The primary model conserves probability on retained regional outputs.
The output-budget scenario treats unrepresented output as failure; it does
not reconstruct omitted connections or their return routes.

## Contents

- `scripts/run_transport_analysis.py`: all-neuron screens, exact checks,
  successful-path current, matched target comparisons, intervention rules,
  graph sensitivity, target omission, output budgets and combined blocks.
- `scripts/test_transport.py`: six analytical small-graph tests.
- `scripts/check_inputs.py`: graph identities, degrees, strengths and inputs.
- `scripts/check_figure_typography.py`: embedded Latin Modern fonts without bold faces.
- `scripts/make_submission_figures.py`: six main and six supplementary figures.
- `scripts/build_biological_tables.py`: optional reconstruction of output-budget
  and regional-coverage tables from the original neuPrint export.
- `data/canonical/`: all 46,463 graph nodes and 6,099,492 edges, preserving body
  identifiers, order, synapse counts and necessary node attributes.
- `data/annotations/`: compartment membership used for target matching.
- `tables/`: complete numerical outputs, target identities, anatomical links,
  model parameters, random seeds, runtime conventions and output budgets.
- `provenance.json`: source identities, transformations and numerical checks.
- `SHA256SUMS`: checksums of every other file in this release.

Graph input tables are compact, lossless projections of the canonical inputs:
unused columns are omitted and integral columns stored at smaller integer
widths only after range checks. Soma coordinates are unchanged and are not
arbor centroids or reconstructed brain surfaces.

## Environment and checks

From the code directory:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
python scripts/check_inputs.py
python -m unittest discover -s scripts -p 'test_*.py' -v
```

The pinned versions are those used for the supplied calculations. A suitable
Numba-compatible compiler environment and adequate RAM are needed; the full
graph uses several hundred MB once sparse matrices and arrays are constructed.
Exact Monte Carlo values can depend on implementation and environment, so
compare the supplied checksums and analytical tests as well as final values.

## Reproduce calculations

The supplied tables contain the results used in the article. To recompute
every stage with the recorded default work budgets and seeds:

```sh
python scripts/run_transport_analysis.py --stage all --force
```

This command replaces generated numerical tables and builds `cache/`.
Keep an untouched copy of the release when comparing recomputed outputs.
No remote data download, credentials or raw neuPrint export is required for
the transport calculations. The 15 target IDs are explicit in the source and
in `tables/targets.csv`. Output-budget metadata are in `tables/output_budgets.csv`.

Completed stages are reused without simulation unless `--force` is supplied.
Cached-stage reads are not computational benchmarks. Parameters, seed rules,
work budgets and timing conventions are in `tables/execution_parameters.json`.
The full workflow includes 500 matched reference sets and 100 wider-pool
reference sets, each with 100,000 walks; 33 graph sensitivity conditions;
11 target-type omissions; and exact candidate recomputations. Runtime depends
on hardware and compilation. The supplied code prints each stage's progress.

Individual stages are `primary`, `exact`, `current`, `reference`, `avoidance`,
`graded`, `cumulative`, `sensitivity`, `target_types`, `boundary`, and `summary`.
Run `--help` for input-directory and work-budget options. After changing the
graph, targets, work budgets, seeds or implementation, recompute all dependent
stages rather than mixing newly computed and cached outputs.

## Reproduce figures

```sh
python scripts/make_submission_figures.py --tables-dir tables --figures-dir figures
```

The command writes vector PDFs and 400-dpi PNGs from the saved numerical tables.
Captions and interpretation are supplied in the article and Supplementary Material.
No generated or reagent-search anatomical images are used as biological evidence.

Figure text uses the manuscript's T1-encoded Latin Modern serif fonts, with
regular weight and a uniform 10.95-point source size (the body size of an
11-point LaTeX article) for labels, ticks, legends, annotations and panel
letters. Reproducing figures requires a LaTeX installation
including `lmodern`, `type1cm`, and `type1ec`, together with `dvipng`.
These are TeX/system dependencies, not Python packages. On Debian/Ubuntu,
the relevant packages include `texlive-latex-extra`, `lmodern`, `cm-super`,
and `dvipng`. The plotting code uses Matplotlib and LaTeX text rendering,
not TikZ. Figure text stays vector-embedded in the PDFs.

If Poppler's `pdffonts` is installed, check the figure fonts with:

```sh
python scripts/check_figure_typography.py --figures-dir figures
```

## Source data and scope

The source is the public `optic-lobe:v1.1` neuPrint export described by Nern
et al. (2025), *Connectome-driven neural inventory of a complete visual system*,
Nature 641, 1225–1237, DOI: <https://doi.org/10.1038/s41586-025-08746-0>.
Consult `provenance.json` and the cited article for the precise bibliographic
record and source resources; original data terms and attribution apply.
Cell-type resources: <https://reiserlab.github.io/male-drosophila-visual-system-connectome/>.
Graph lineage: Dhiman and Panwar (2026), *Flow condensation and nonlinear
fragility in spatially embedded directed networks*, DOI:
<https://doi.org/10.1016/j.physa.2026.131773>.
Canonical graph repository:
<https://github.com/nalin-dhiman/From-condensed-edge-current-to-neuron-level-control>.
The release and checksums identify the computations accompanying
this article. Repository HEAD observed on 2026-11-05:
`44209eae49b2be4fe0b64c916dab885ec37098c4` (canonical graph distribution;
not the identifier of this computational release).

No general software license has been assigned here. Source data remain
subject to their providers' terms; distributing this resource does not
relicense third-party material.

The connection export counts postsynaptic contacts within the right optic lobe,
not all outputs of every neuron. Autapses, connections with missing endpoint
coordinates and resulting isolated nodes are excluded from the canonical
graph. Body IDs match the original neuPrint namespace. Coordinates match
`somaLocation`, not arbor centroids. Sixteen additional descending-labelled
bodies have no retained edges; two DN1a circadian neurons are not descending
targets. The primary target population contains 15 bodies of 11 descending
types. This is not a complete whole-brain or all-descending-neuron connectome.

`tables/exported_edge_scope.csv` records the correspondence between all source
connection weights and their `OL(R)` postsynaptic counts. To repeat that
source-export comparison, obtain the original `Neuprint_Neurons.feather` and
`Neuprint_Neuron_Connections.feather` files, then run:

```sh
python scripts/build_biological_tables.py --raw-dir /path/to/optic-lobe-v1.1-neuprint-tables --canonical-dir data/canonical --output-dir tables
```

The raw export is not included; all inputs needed for transport recomputation
are included. Predicted neurotransmitters and cross-resource labels are metadata,
not experimental confirmation of the highlighted neurons' functions.
