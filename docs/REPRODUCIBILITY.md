# Reproducibility notes

## Determinism

The canonical build used seed 42. Analysis stages use explicit seeds:

| Stage | Seed |
|---|---:|
| Exhaustive attribution | 20260807 |
| Matched targets and alternative interventions | 20260808 |
| Graph uncertainty | fixed internally in `run_submission_robustness.py` |
| Network layouts | 37 |

Numba and NumPy random-number generation are seeded inside the simulation
kernels. Identical software and hardware should reproduce tables to Monte Carlo
precision; bit-for-bit graphical identity can still vary with rendering stack.

## Mathematical estimands

For target set `A`, source distribution `mu`, and horizon `H`, the response is
the first-hitting probability `Pr_mu(tau_A <= H)`.

Successful-path edge current combines forward pre-absorption occupancy with a
backward finite-horizon committor. Complete output block turns a visited
candidate into a failure state. Consequently, the relative loss equals the
fraction of successful baseline trajectories that visit the candidate. This
path-coupling identity permits an exhaustive all-neuron screen from one baseline
ensemble per condition.

Structural avoidance answers a different question: the candidate and its
incident edges are removed, and upstream rows are renormalized over surviving
outputs. Avoidance effects can therefore be negative.

## Computational stages

`run_candidate_analysis.py` supplies graph loading, weighted transitions,
finite-horizon access, edge-current aggregation, and the initial exact ablation
functions used by later stages.

`run_target_set_audit.py` reconstructs the 17-, 27-, and strict 11-target
definitions and evaluates target-set sensitivity.

`run_neuron_attribution.py` performs the exhaustive neuron and cell-type
screens, directional-current comparison, matched local controls, and exact
validation.

`run_specificity_and_rerouting.py` performs matched alternative-target tests,
graded failure, structural avoidance, multiple-testing correction, and
integrated classification.

`run_submission_robustness.py` performs graph perturbations, cumulative top-*k*
failure, and target-match balance diagnostics.

`make_visualizations.py` generates fixed figures, the self-contained Plotly
explorer, and the attributed reagent-image audit.

## Archived versus regenerated outputs

The repository contains the full archived output tables so results can be
inspected without rerunning millions of random walks. Rerunning a Monte Carlo
stage overwrites the corresponding files under `results/`. Preserve a copy if
you want to compare an alternative seed or parameterization.

## Non-equivalences that must be preserved

- Current carriage is not counterfactual vulnerability.
- General output-block vulnerability is not target specificity.
- Output block is not structural avoidance.
- Simulation uncertainty is not biological uncertainty.
- Centroid projections and force-directed layouts are not neuronal
  reconstructions.
- Reagent-search images are not validation images.
