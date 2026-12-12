# Connectome route explorer

Live site: <https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/>

The workspace uses a teal interface accent, flat surfaces, and compact controls.
Graph markers use distinct colors by neuron class. Cell-type modes can color
every type or highlight eight named types with an explicit “Other types” group.
Groups are fixed for each neighborhood, independent of selection. Every legend
swatch is a color picker. Class colors are shared with the surrounding soma
sample and remain consistent across neighborhoods. Source rings, target squares,
selection halos and blocked crosses remain distinct in every color mode.

The **Appearance** drawer provides independent visibility, color, opacity and
size/width controls for graph bodies, surrounding somata and synaptic links.
It also provides contrast, background color, one color for all layers, and a
fit-to-sample view. Its smaller marker defaults reduce overlap. Display changes
never rerun or change the scientific model. Context remains a deterministic
sample of 4,000 actual soma positions, with source neuron-class metadata; these
points are not additional model nodes. All-cell-type colors are categorical,
with no numerical ordering or claim that every type has a perceptually unique
color. The scrollable legend provides exact labels and editable swatches.
Definitions and model notes are available in expandable help panels. The
archived 3D map retains its original class colors inside the viewer.

The graph workspace opens first. The repository README links to these views:

- **Connectome:** three actual CNS neighborhoods, each with 220 bodies and all induced synaptic edges. Rotate the 3D topology, inspect soma positions, edit existing edge weights, choose source/target sets, block outputs, run exact local calculations, screen 12 high-current bodies, animate conditional successful routes, and export/import reproducible scenarios.

- **Results:** 13 precomputed graph/source/target/normalization conditions, candidate ranks, exact selected effects, sampling intervals, endpoint distributions, local-strength comparisons, and downloadable full tables.
- **Compare:** six selected bodies across graph choices. The default comparison holds 46,291 source bodies and 15 target bodies fixed. A separate view exposes the native source sets of all 13 conditions.
- **Live model:** a six-node network with exact finite-horizon probabilities and seeded Monte Carlo paths. Controls change the horizon, target set, outgoing weights, intervention, and output rule.
- **Original 3D map:** the unchanged offline HTML, presented behind a page that identifies its original 17-target configuration. It is not a visualization of the current 15-target results.

The numerical browser uses `data.json`, exported from the processed tables in
`releases/2026-12-12/expanded/results/`. It includes the top 200 Monte Carlo ranks
per condition, plus featured and exactly evaluated bodies. Full screens remain
available through table links. Candidate ordering always uses the recorded
Monte Carlo rank. Exact selected effects are shown separately.

All first-target shares are exported; charts show the largest 15. Candidate
loss charts also show the largest 15 exact endpoint contributions. The exported
snapshot contains SHA256 hashes of every numerical input it reads.

## Build, verify, and preview

From the repository root, using Python 3.12 and Node 18 or newer:

```sh
python scripts/build_explorer.py
python scripts/build_explorer.py --check --site-dir _site
python -m unittest discover -s tests -p 'test_explorer_export.py' -v
node --test tests/test_route_toy.cjs
python -m http.server 8000 --directory _site
```

Open `http://localhost:8000`. The build copies the archived 3D HTML from its
existing location into `_site/archive/`, without duplicating it in source
control. It also creates `_site/explorer-offline.html`: a self-contained
download with the current numerical snapshot, styling, and live model embedded.
The offline results and teaching model need no server or external libraries;
links to full source tables and the separate 3D map require network access.

Optional browser checks require Playwright with Chromium installed:

```sh
python tests/explorer_browser_smoke.py --site-dir _site
```

GitHub Pages publishes the `gh-pages` branch. Maintainers can rebuild and publish
the verified site with:

```sh
python scripts/publish_explorer.py --push --browser-check
```

This requires a clean source checkout, Node, optional Playwright for the browser
check, and normal Git push access. Omitting `--push` prepares `_site/` without
changing the remote repository. The publisher uses a temporary worktree, keeps
existing published files and domain configuration, and never force-pushes.
Only the assembled static site is copied to the publishing branch.
New computational releases require an explicit change to the versioned input
directory and condition definitions in `scripts/build_explorer.py`.

## Teaching model

The six nodes and weighted directed edges are schematic. They are not sampled
neurons, and their probabilities are not connectome results. Every path starts
at S. T, or T together with U, absorbs on first arrival. A target start would
have success probability one at horizon zero; the displayed source is S.

For retained edge weights `w_ij`, the row-normalized transition rule is
`P_ij = w_ij / sum_j w_ij`. Under the output-budget rule, A also has an external
weight `e_A`, and `P_Aj = w_Aj / (sum_j w_Aj + e_A)`. The missing row mass goes
to failure. Rows with no surviving outputs also terminate.

An output block of probability `b` multiplies the selected row by `1-b`, with
the lost probability sent to failure. Removal deletes the chosen body and its
incident edges, then recomputes each surviving row under the selected output
rule. External weight is held fixed during removal. This is an explicitly
defined pedagogical removal rule.

For horizon `h`, target values are fixed at one; non-target values start at
zero and are updated by `f_(t+1)(i) = sum_j P_ij f_t(j)`. The displayed access is
`f_h(S)`. Monte Carlo uses an explicitly seeded 32-bit linear congruential
generator and reports 95% Wilson intervals over 10,000 ordinary sampled paths.
The animation shows the first 40 paths. It is disabled when reduced motion is
requested. Changing any model input clears the previous sampled result.

No external fonts, analytics, third-party JavaScript, account, or server-side
computation is needed. The archived HTML embeds its original Plotly library.


## Live connectome subgraphs

`graphs.json` contains three induced neighborhoods: LC4 visuomotor (15,386
connections), featured neurons (4,095), and CNS interception (8,050). Each has
220 bodies. All LC4 source bodies and the four DNp02/DNp11 target bodies are
retained in the LC4 preset. The other presets use the fixed 15 target bodies.
Partner selection uses deterministic total contacts to each anchor set;
all induced edges, including weak ones, are retained in the exported graph.
The drawing limit renders the highest successful-route currents plus local
connections to the selected body. It changes no calculation. The separate
minimum-synapse threshold changes the model and triggers a rerun.

Graph export and independent verification against the full CNS sparse matrix:

```sh
python scripts/export_graph_lab.py
python scripts/export_graph_lab.py --check
python -m unittest discover -s tests -p 'test_graph_lab_export.py' -v
node --test tests/test_graph_engine.cjs
python tests/graph_lab_browser.py --site-dir _site
```

Regeneration and full-matrix tests require the scientific packages in the
computational release. Snapshot/source-hash verification and site assembly
use only the Python standard library. No full graph is downloaded by the
browser. Each dataset records source hashes, selection rules, original soma
coordinates or explicit missing positions, and full CNS neuronal in/out sums.
A 4,000-point deterministic soma sample provides visual context in soma mode.
Its aligned source classes and their counts have a separate content fingerprint.
It does not enter the model. Topology coordinates are schematic. Unlocated
bodies remain in calculations and appear in a separate side group in soma mode.
Connections are graph edges between bodies, not traced neurite geometries.

The default live rule divides each retained outgoing weight by the source
body's full CNS neuronal output sum. Outputs leaving the selected subgraph,
including weight removed by a threshold, count as failure. This CNS neuronal
sum differs from the unresolved/non-neuronal export budgets used in some saved
analysis conditions. Choosing “Normalize inside” instead divides by the
eligible subgraph row sum. Such local normalization can greatly increase access.

For an existing edge edited from `w` to `w_new`, the default denominator is
`CNS_out_strength + sum(w_new - w)` for that source body, keeping its omitted
external weight fixed. All weights are finite nonnegative integers; zero
removes an edge. The unblocked and blocked access metrics both use current
edge edits. Relative block loss compares those two values. When weights are
edited, the status line also reports exact access under the original weights,
with the current sources, targets, threshold, horizon and output rule.

A source set is uniform and excludes targets. Targets absorb immediately.
Multiple output blocks terminate departures and do not redistribute probability.
Exact recurrences calculate access and first-target probabilities up to 100
transitions. Forward/backward recurrences calculate expected visits and edge
traversals among successful routes. These currents can exceed one under
recurrence and are not individual output-block effects. The optional screen
calculates exact additional block losses for 12 high-current candidate bodies;
it is an exploratory subset, not an exhaustive whole-CNS ranking.

Animations use 24 paths sampled conditional on success, with seed 20261212.
They demonstrate successful routes; their frequency is not a success-rate
estimate. Reduced-motion preferences disable animation. The scenario JSON
includes graph release/source hashes and an exact neighborhood fingerprint,
body IDs, threshold, output rule, horizon,
blocks, edited edges, camera settings, color mode, marker scale, custom palettes,
layer appearance and exact summary results. Older scenarios without display
settings use the current class-color defaults and an 80% marker scale. Imported
results are recomputed rather than trusted. Editing never changes repository
data. PNG export captures the graph view. The standalone HTML includes both
current graph data and the graph engine and works offline.

## Original map display

The Original map wrapper also offers independent appearance controls for its
surrounding soma layers, highlighted bodies and synaptic links. Original colors
can be restored at any time. Its archived HTML and computational data are
unchanged; the wrapper adjusts Plotly display properties. The separate original
HTML download retains its archived appearance. The wrapper adapts the scene and
legend to narrow screens.

```sh
python tests/historical_browser.py --site-dir _site
```
