# From condensed edge current to neuron-level control

Reproducible code, compact analysis inputs, derived data, static figures, and a
live and downloadable interactive visualization for neuron-level transport
attribution in the *Drosophila* optic-lobe connectome.

[Launch the live 3D connectome-control explorer](https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/)

This repository contains computational research artifacts only. Draft article
files, typesetting sources, submission documents, and experimental-planning
dossiers are intentionally excluded.

## What this analysis asks

Earlier edge-level analysis showed that modeled edge current is highly
concentrated and that deleting the highest-current edge backbone sharply
reduces finite-horizon access to descending-neuron targets. This analysis asks
a different set of neuron-level questions:

1. Which individual neurons intercept the largest fraction of successful
   target-reaching paths?
2. Is a large effect specific to the audited descending-neuron target set, or
   is it a general hub effect?
3. Does a candidate remain important when removal permits immediate rerouting?
4. How stable are rankings to target definitions, source populations, time
   horizons, edge thresholds, weight noise, and synapse thinning?

The central conclusion is an **intervention-dependent control spectrum**, not a
single universal bottleneck. Li39 is the strongest general output-block
vulnerability, whereas LT1c, LC31b, LT1b, LT60, and LPT52 show corrected target
enrichment and positive effects under the structural-avoidance counterfactual.
LPT52 is substantially less stable under aggressive edge thresholding and
should not be treated as equally robust.

## Key results

| Quantity | Result |
|---|---:|
| Canonical graph | 46,463 neurons; 6,099,492 directed edges |
| Primary exact target-hit probability | 0.0445898234 |
| Li39 complete output-block effect | 9.30% |
| Li39 matched-target BH-adjusted value | 0.911 |
| Top-10 cumulative path-union effect | 38.27% |
| Top-100 cumulative path-union effect | 79.96% |
| Monte Carlo vs exact ablation correlation | 0.999569 |
| Successful-path-current share on top 1% of edges | 32.43% |

These values are properties of the specified graph process. They are not
measurements of spike propagation, behavior, biological necessity, or
inter-animal variability.

## Repository layout

```text
.
├── data/
│   ├── canonical/          # compact graph inputs and build provenance
│   ├── annotations/        # target, compartment, and type definitions
│   └── reagent_images/     # attributed CC BY 4.0 FlyLight proxy images
├── docs/
│   ├── DATA_DICTIONARY.md
│   ├── REPRODUCIBILITY.md
│   └── THIRD_PARTY_ASSETS.md
├── results/
│   ├── figures/            # fixed PDF/PNG figures and interactive HTML
│   └── tables/             # complete derived numerical outputs
├── scripts/                # analysis and visualization code
└── tests/test_release.py   # integrity and numerical smoke tests
```

## Installation

Python 3.11 or 3.12 is recommended.

```bash
git clone https://github.com/nalin-dhiman/From-condensed-edge-current-to-neuron-level-control.git
cd From-condensed-edge-current-to-neuron-level-control
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The archived environment versions are listed in `requirements.txt`. Exact
pinning is provided for repeatability; later compatible releases may also work
but were not used for the archived outputs.

## Validate the release

```bash
python tests/test_release.py
```

The validation checks:

- graph dimensions, total synapse weight, and exact primary hit probability;
- 17-target and strict 11-target definitions;
- the 701-neuron early-visual source proxy;
- Li39, matched-target, rerouting, graph-uncertainty, and cumulative-effect
  values in the archived tables;
- absence of draft/submission files, secrets with common token formats, and
  files at or above GitHub's 100 MB boundary.

## Reproduce the analysis

The commands below are ordered by dependency. Run them from the repository
root. The full Monte Carlo pipeline is computationally expensive; use the
archived tables for inspection and the test above for a fast integrity check.

### 1. Audit target definitions

```bash
python scripts/run_target_set_audit.py
```

### 2. Exhaustive neuron attribution

```bash
python scripts/run_neuron_attribution.py \
  --replicates 4 \
  --walks-per-replicate 250000 \
  --horizons 20 50 100 \
  --matched-controls 250 \
  --matched-candidates 25 \
  --seed 20260807
```

This stage screens every eligible non-target neuron, compares three directional
current definitions, evaluates two target sets and two source populations, and
validates the path-coupled estimator against 75 exact ablations.

### 3. Target specificity and intervention definition

```bash
python scripts/run_specificity_and_rerouting.py \
  --random-target-sets 200 \
  --random-target-walks 100000 \
  --target-match-neighborhood 3 \
  --partial-replicates 4 \
  --partial-walks-per-replicate 250000 \
  --failure-probabilities 0.25 0.50 0.75 1.00 \
  --structural-candidates 25 \
  --horizon 50 \
  --seed 20260808
```

This stage constructs the matched alternative-target ensemble, estimates graded
per-visit output failure, computes exact structural avoidance, applies
Benjamini-Hochberg correction, and assigns integrated candidate classes.

### 4. Graph uncertainty and cumulative perturbations

```bash
python scripts/run_submission_robustness.py
```

This stage evaluates 23 perturbed graphs, cumulative top-*k* output failure, and
matched-target covariate balance.

### 5. Regenerate fixed and interactive visualizations

```bash
python scripts/make_visualizations.py
```

The live explorer is hosted with GitHub Pages:

[Launch the live 3D connectome-control explorer](https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/)

The same self-contained file can also be downloaded and opened offline:

[Open the offline 3D connectome-control map](results/figures/advanced/interactive_connectome_control_map.html)

## Figure preview

### Spatial target-reaching current

![Spatial successful-path current](results/figures/advanced/Fig_spatial_successful_path_current.png)

### Target specificity versus structural avoidance

![Integrated candidate classification](results/figures/integrated_target_specificity_and_rerouting.png)

### Cumulative perturbation response

![Cumulative top-k output failure](results/figures/cumulative_topk_neuron_output_failure.png)

## Data provenance

The compact graph in `data/canonical/` retains all analysis-relevant rows from
the canonical `optic-lobe:v1.1` build:

- linear synapse-count weights;
- minimum synapse threshold 1;
- autapses removed;
- neurons without positions removed;
- deterministic build seed 42.

The graph files are column-reduced and recompressed for distribution; no neuron
or edge used by the analysis was removed. See [data/README.md](data/README.md),
[the data dictionary](docs/DATA_DICTIONARY.md), and
`data/canonical/SHA256SUMS` for details.

The five FlyLight images are public reagent-search records, not candidate
validation. Their annotations identify proxies or mismatches. Reuse conditions
and source URLs are recorded in
[THIRD_PARTY_ASSETS.md](docs/THIRD_PARTY_ASSETS.md) and
`data/reagent_image_metadata.csv`.

## Critical interpretation

- Complete output block and structural avoidance are different mathematical
  interventions; neither is a literal optogenetic or genetic manipulation.
- Forward target-seeded PageRank propagates away from restart targets along
  synaptic direction. It must not be described as literal current into targets.
- Monte Carlo intervals quantify simulation error, not reconstruction error or
  biological variability.
- The matched-target ensemble retains moderate residual imbalance, with maximum
  absolute mean standardized difference 0.288 for out-strength.
- Independent-connectome replication is not included because no validated
  neuPrint-to-FlyWire identity mapping was available.
- The imported FlyLight images cannot be used as evidence that Li39, LT83, or
  another ranked candidate has been experimentally validated.

## Citation

This analysis extends:

> Dhiman, N. and Panwar, S. (2026). Flow condensation and nonlinear fragility
> in spatially embedded directed networks. *Physica A*, 698, 131773.
> https://doi.org/10.1016/j.physa.2026.131773

Repository citation metadata are provided in `CITATION.cff`.

## Licensing status

No software license has yet been selected by the authors, so the repository
does not grant a general open-source software license. The bundled FlyLight
images have their own CC BY 4.0 terms and required attribution. Other source
data remain subject to their original providers' terms. See
[THIRD_PARTY_ASSETS.md](docs/THIRD_PARTY_ASSETS.md).

## Contact

Nalin Dhiman — `d24008@students.iitmandi.ac.in`
