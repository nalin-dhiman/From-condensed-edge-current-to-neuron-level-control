# Regional and CNS route-interception analysis

Version: 2026-12-12. Python: 3.12.

Code, processed neuronal graphs, numerical tables, and visualizations for
finite-horizon structural accessibility in directed, synapse-weighted networks.
The workflow estimates output-block effects from successful paths and checks
selected effects with deterministic sparse recurrences.

## Components

| Component | Graph | Outputs |
|---|---|---|
| `regional_reference/` | 46,463 bodies; 6,099,492 connections; 23,753,506 contacts | Screens, exact effects, edge current, matched endpoints, structural removal, perturbations, graded and combined blocks, output budgets |
| `expanded/data/region_no_coordinates/` | 56,426 bodies; 6,533,333 connections; 26,769,966 contacts | Coordinate-independent regional neuronal graph |
| `expanded/data/whole_cns/` | 166,700 bodies; 25,582,837 connections; 124,177,143 contacts | CNS neuronal graph |
| `expanded/results/` | 13 graph/source/endpoint/normalization conditions | All-neuron screens, per-target probabilities, exact candidate effects, local-feature comparisons, joint losses, matched endpoints and LC4 wiring |
| `expanded/metadata/` | Source identities and graph construction | Source-file URLs/hashes, preprocessing counts, source composition and body/type correspondence |

The reference graph retains its coordinate-based selection as an explicit
comparison condition. The expanded graphs require neuronal annotations and
exclude autapses, with no soma-coordinate requirement. Annotated isolates
remain in their source universes. Original body IDs and weights are preserved.

All current analyses exclude target starts. The reference workflow has
46,448 uniform non-target sources and a corrected 711-body early-visual set.
The source pattern accepts both `R1-6` and `R1-R6`. Expanded early-visual sets
contain 7,356 regional and 13,107 CNS bodies.

## Install and verify

From this directory:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
python regional_reference/scripts/check_inputs.py
python -m unittest discover -s regional_reference/scripts -p 'test_*.py' -v
python -m unittest discover -s expanded/scripts -p 'test_*.py' -v
python expanded/scripts/validate_scope_results.py
```

The 13 analytical tests cover horizons, absorption, substochastic deficits,
current factorization, recurrent distinct visits, conditional sampling,
source exclusion, integer weights, type unions and joint blocks.
Output validation checks endpoint sums, eligible ranks, source/target
identities and exact candidate-by-target loss decompositions.

## Recompute analyses

```sh
python regional_reference/scripts/run_transport_analysis.py --stage all --force
python expanded/scripts/analyze_scope.py --stage all
python expanded/scripts/common_sources_check.py
python expanded/scripts/summarize_results.py
python expanded/scripts/validate_scope_results.py
```

These commands replace generated tables. Preserve a copy when comparing
supplied and recomputed outputs. Input graphs are included; transport
calculations require no network access or credentials. Adequate RAM is
needed for the CNS sparse matrices and sampling arrays.

The reference workflow uses ordinary walk sampling. The expanded workflow
draws successful paths with a finite-horizon Doob transform, using two
independent ensembles of 100,000 successful paths per condition. Baselines
and selected blocks are evaluated deterministically. Seeds, source counts,
draw counts and run parameters are recorded with the results.

Regional and CNS endpoint-matching constructions have separate feature sets
and source rules. Each set of ratios describes its own design. The common-source
calculation holds 46,291 non-target body IDs and the fixed 15 target IDs
constant across graph scopes.

## Regenerate visualizations

```sh
python regional_reference/scripts/make_analysis_figures.py --tables-dir regional_reference/tables --figures-dir regional_reference/figures
python expanded/scripts/make_scope_figures.py
python regional_reference/scripts/check_figure_typography.py --figures-dir regional_reference/figures
python regional_reference/scripts/check_figure_typography.py --figures-dir expanded/figures --all-pdfs
```

Vector PDFs and matching 400 dpi PNGs are included. Plots use regular Latin
Modern text at 10.95 pt with a consistent palette. Install TeX Live with
Latin Modern, `type1cm`, `type1ec`, `dvipng`, Ghostscript and Poppler for the
configured rendering and PDF-font checks. Regenerating plots reads saved
tables and does not rerun the transport calculations.

## Optional raw-data reconstruction

The processed graphs are sufficient for analysis. To reconstruct them,
obtain the regional neuPrint Neurons and Neuron Connections Feather exports
and the two official CNS files listed in
[`source_files.json`](expanded/metadata/source_files.json).

```sh
python expanded/scripts/build_scope_graphs.py --raw-dir /path/to/regional-tables --cns-raw-dir /path/to/cns-tables
python regional_reference/scripts/build_biological_tables.py --raw-dir /path/to/regional-tables --canonical-dir regional_reference/data/canonical --output-dir regional_reference/tables
```

Raw exports and regenerable sampling caches are excluded. Provenance records
identify inputs by filename and SHA256. See [DATA_DICTIONARY.md](DATA_DICTIONARY.md)
for schemas and [DATA_SOURCES.md](DATA_SOURCES.md) for attribution and reuse terms.

## Interpretation

The calculation measures access within a stated number of graph transitions.
Output blocks terminate paths at selected non-target bodies. Row-normalized
and output-budget transitions answer different structural questions, and
are recorded explicitly for each condition. Synaptic sign, firing dynamics
and physical time per transition are outside this model.

The CNS neuronal graph spans CNS neuropils within an annotated-neuron
universe. Its additional budget condition allocates exported outputs to
unresolved or non-neuronal destinations to failure. Those residual allocations
have uncertain identity. Simulation intervals quantify sampling uncertainty
for each specified graph process.
