# Connectome route explorer

Live site: <https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/>

The workspace uses a single teal accent, flat surfaces, and compact controls.
Definitions and model notes are available in expandable help panels. The
archived 3D map retains its original class colors inside the viewer.

The repository README links directly to these views:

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
