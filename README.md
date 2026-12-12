# Neuron-level route interception

Reproducible analysis of finite-horizon structural access in directed,
synapse-weighted *Drosophila* neuronal graphs.

**[Open the live connectome workspace →](https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/)**

[![Interactive CNS graph: select neurons, edit synapses, and recompute local access](site/assets/preview.png)](https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/)

| Explore in your browser | What you can do |
|---|---|
| [Live connectome graph](https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/#connectome) | Rotate actual CNS neighborhoods; select sources and targets; block bodies; edit synapse weights; recompute exact local access; animate successful routes; export and import scenarios. |
| [Saved results](https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/#results) | Browse 13 conditions, search the candidate snapshot, inspect exact effects and first-target contributions, and open the full numerical tables. |
| [Compare conditions](https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/#compare) | Follow six bodies across graph scopes and output rules, with a default comparison that holds sources and targets fixed. |
| [Live route model](https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/#simulator) | Change a teaching network's weights, horizon, targets and interventions. Access probabilities update exactly; seeded random paths can be animated. |
| [Original 3D map](https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/historical.html) | Rotate the archived spatial map and inspect its original 17-target configuration. |
| [Download the current offline explorer](https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/explorer-offline.html) | Save the standalone HTML and open it locally. Graphs, local calculations, and saved results run without installation. |

The graph workspace computes new results on explicitly selected CNS subgraphs.
The default output rule preserves the full-CNS neuronal output denominator,
so routes leaving the neighborhood count as failure. These local experiments
are distinct from the saved whole-CNS analyses. The separate teaching model
uses a schematic network. All calculations and scenario files stay in the browser.
[Explorer source, build instructions and model definitions](site/README.md).

**Current computational release: [2026-12-12](releases/2026-12-12/).**

The workflow combines a regional reference graph, a coordinate-independent
regional neuronal graph and a CNS neuronal graph. It provides non-target-source
screens, exact candidate effects, successful-path edge current, matched endpoints,
per-target losses, local-strength comparisons, graph perturbations, output-budget
conditions and combined blocks.

| Resource | Location |
|---|---|
| Setup and complete commands | [Release README](releases/2026-12-12/README.md) |
| Regional reference code, graph, tables and figures | [regional_reference](releases/2026-12-12/regional_reference/) |
| Expanded graph construction and analysis code | [expanded/scripts](releases/2026-12-12/expanded/scripts/) |
| Processed regional and CNS sparse graphs | [expanded/data](releases/2026-12-12/expanded/data/) |
| Numerical outputs for 13 expanded conditions | [expanded/results](releases/2026-12-12/expanded/results/) |
| Additional visualizations | [expanded/figures](releases/2026-12-12/expanded/figures/) |
| Input hashes, preprocessing and identity metadata | [expanded/metadata](releases/2026-12-12/expanded/metadata/) |
| Schemas and units | [Data dictionary](releases/2026-12-12/DATA_DICTIONARY.md) |
| Source attribution and reuse terms | [Data sources](releases/2026-12-12/DATA_SOURCES.md) |

## Quick start

Use Python 3.12. From `releases/2026-12-12/`:

```sh
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
python regional_reference/scripts/check_inputs.py
python -m unittest discover -s regional_reference/scripts -p 'test_*.py' -v
python -m unittest discover -s expanded/scripts -p 'test_*.py' -v
python expanded/scripts/validate_scope_results.py
```

Processed inputs and numerical outputs are included. Raw-data downloads are
optional for reconstructing graphs; transport calculations run offline.
The release README describes full reruns, source rules, normalization options,
figure dependencies, seeds and computational requirements.

## Current graph scopes

| Graph | Neuronal bodies | Directed connections | Synaptic contacts |
|---|---:|---:|---:|
| Regional reference | 46,463 | 6,099,492 | 23,753,506 |
| Region without soma selection | 56,426 | 6,533,333 | 26,769,966 |
| CNS neuronal graph | 166,700 | 25,582,837 | 124,177,143 |

All current source rules exclude targets. Source selection accepts both
`R1-6` and `R1-R6` spellings. Body IDs and contact counts retain their source
dataset identities. Output-budget conditions record missing allocation as
explicit failure probability.

The model measures structural route access under stated graph, endpoint,
source and transition choices. Biological activity, transmission sign and
physical time per transition require additional model assumptions.

## Earlier resources

[2026-11-05](releases/2026-11-05/) remains available as a versioned archive.
The root-level analytical `data/`, `results/`, `docs/` and older analysis scripts
describe earlier configurations. The [original HTML](results/figures/advanced/interactive_connectome_control_map.html)
remains at its existing path and is also served through the archive page above.
Use the current dated release for the non-target-source and expanded-scope
workflow. The `site/` directory and `scripts/build_explorer.py` provide the current
interactive companion.
