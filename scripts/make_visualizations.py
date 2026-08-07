#!/usr/bin/env python3
"""Create publication figures and an offline interactive connectome explorer.

The figures deliberately separate three kinds of evidence:

1. canonical graph coordinates and successful-path current (computational data);
2. abstract topology among high-current nodes (a layout, not anatomy); and
3. imported FlyLight MIPs (reagent-search proxies, not candidate validation).

All outputs are deterministic.  The Janelia montage carries a visible CC BY
4.0 attribution and an explicit warning about the proxy/mismatch status.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from run_candidate_analysis import STUDY, load_graph  # noqa: E402
from run_neuron_attribution import (  # noqa: E402
    graph_with_targets,
    successful_path_edge_current,
)
from run_target_set_audit import target_definitions  # noqa: E402


RESULTS_DIR = STUDY / "results"
OUT_DIR = RESULTS_DIR / "figures" / "advanced"
TABLE_DIR = RESULTS_DIR / "tables"
REPORT_DIR = RESULTS_DIR / "audits"
EVIDENCE_PATH = TABLE_DIR / "integrated_candidate_evidence.csv"
PRIMARY_PATH = TABLE_DIR / "exhaustive_all_neuron_ablation_primary.parquet"
REAGENT_PATH = STUDY / "data" / "reagent_image_metadata.csv"

COMPARTMENT_COLORS = {
    "medulla": "#65A5D1",
    "lobula": "#7BC8A4",
    "lobula_plate": "#E6A15A",
    "unknown": "#B8BEC7",
    "": "#B8BEC7",
}

CLASS_COLORS = {
    "dn_enriched_and_persists_under_rerouting": "#008F83",
    "dn_enriched_output_block_only": "#E07A2D",
    "nonspecific_but_persists_under_rerouting": "#3264A8",
    "general_or_nonspecific_output_block_vulnerability": "#A7ADB5",
}

CLASS_LABELS = {
    "dn_enriched_and_persists_under_rerouting": "DN-enriched + rerouting-robust",
    "dn_enriched_output_block_only": "DN-enriched, output-block only",
    "nonspecific_but_persists_under_rerouting": "Nonspecific, rerouting-positive",
    "general_or_nonspecific_output_block_vulnerability": "General output-block vulnerability",
}

FEATURED_DUAL = [10764, 12236, 10231, 16474, 11169]
FEATURED_OUTPUT_ONLY = [10771, 16549]
FEATURED_GENERAL = [10051]
FEATURED = FEATURED_GENERAL + FEATURED_DUAL + FEATURED_OUTPUT_ONLY


def top_indices(values: np.ndarray, count: int) -> np.ndarray:
    count = min(int(count), len(values))
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    idx = np.argpartition(values, -count)[-count:]
    return idx[np.argsort(values[idx])[::-1]]


def load_evidence(graph) -> pd.DataFrame:
    evidence = pd.read_csv(EVIDENCE_PATH)
    primary = pd.read_parquet(PRIMARY_PATH)
    cols = ["bodyId", "x", "y", "z", "compartment", "out_degree", "out_strength"]
    spatial = graph.meta[cols].copy()
    out = evidence.merge(
        primary[["bodyId", "relative_drop_all_outgoing_mc", "ablation_rank"]],
        on="bodyId",
        how="left",
        suffixes=("", "_primary"),
    ).merge(spatial, on="bodyId", how="left", suffixes=("", "_graph"))
    out["display_name"] = out["cell_type"].fillna("").astype(str)
    blank = out["display_name"].eq("")
    out.loc[blank, "display_name"] = out.loc[blank, "bodyId"].astype(str)
    return out


def save_figure(fig: plt.Figure, stem: str) -> None:
    for suffix in ["png", "pdf"]:
        fig.savefig(OUT_DIR / f"{stem}.{suffix}", dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def projected_segments(graph, edge_idx: np.ndarray, a: str, b: str) -> np.ndarray:
    coords = graph.meta[[a, b]].to_numpy(dtype=float)
    return np.stack([coords[graph.pre_idx[edge_idx]], coords[graph.post_idx[edge_idx]]], axis=1)


def plot_spatial_map(graph, current: np.ndarray, evidence: pd.DataFrame) -> None:
    """Two canonical-coordinate projections of the actual graph and current."""
    edge_idx = top_indices(current, 3500)
    positive = current[edge_idx] > 0
    edge_idx = edge_idx[positive]
    edge_values = current[edge_idx]
    norm = LogNorm(vmin=max(float(edge_values.min()), 1e-16), vmax=float(edge_values.max()))

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), constrained_layout=True)
    projections = [("x", "y", "Canonical x", "Canonical y"), ("x", "z", "Canonical x", "Canonical z")]
    meta = graph.meta.copy()
    comp = meta["compartment"].replace("", "unknown")
    target_bodies = set(map(int, graph.target_body_ids))

    for panel_i, (ax, (a, b, xlabel, ylabel)) in enumerate(zip(axes, projections)):
        for name in ["medulla", "lobula", "lobula_plate", "unknown"]:
            mask = comp.eq(name).to_numpy()
            ax.scatter(
                meta.loc[mask, a], meta.loc[mask, b], s=1.5,
                c=COMPARTMENT_COLORS[name], alpha=0.17, linewidths=0,
                rasterized=True, label=name.replace("_", " ") if panel_i == 0 else None,
            )

        segments = projected_segments(graph, edge_idx, a, b)
        lc = LineCollection(
            segments,
            array=edge_values,
            cmap="magma_r",
            norm=norm,
            linewidths=0.25 + 1.6 * norm(edge_values),
            alpha=0.42,
            rasterized=True,
            zorder=2,
        )
        ax.add_collection(lc)

        target_rows = meta[meta["bodyId"].astype(int).isin(target_bodies)]
        ax.scatter(
            target_rows[a], target_rows[b], marker="D", s=32, c="#C92A3A",
            edgecolor="white", linewidth=0.6, zorder=5,
            label="DN targets" if panel_i == 0 else None,
        )

        featured = evidence[evidence["bodyId"].astype(int).isin(FEATURED)].copy()
        marker_map = {
            "dn_enriched_and_persists_under_rerouting": "o",
            "dn_enriched_output_block_only": "^",
            "nonspecific_but_persists_under_rerouting": "*",
        }
        for class_name, group in featured.groupby("integrated_class"):
            ax.scatter(
                group[a], group[b],
                marker=marker_map.get(class_name, "o"),
                s=150 if class_name == "nonspecific_but_persists_under_rerouting" else 72,
                c=CLASS_COLORS[class_name], edgecolor="white", linewidth=0.9,
                zorder=7, label=CLASS_LABELS[class_name] if panel_i == 0 else None,
            )
        ax.set_xlabel(f"{xlabel} (coordinate units)")
        ax.set_ylabel(f"{ylabel} (coordinate units)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(False)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.text(
            -0.08, 1.02, "A" if panel_i == 0 else "B", transform=ax.transAxes,
            va="bottom", ha="left", fontsize=14, weight="bold", clip_on=False,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.47, -0.015),
        frameon=False, fontsize=8, ncol=4, markerscale=1.05,
    )
    cbar = fig.colorbar(lc, ax=axes, fraction=0.023, pad=0.012)
    cbar.set_label("Successful-path edge current (log scale)")
    save_figure(fig, "Fig_spatial_successful_path_current")


def build_network_selection(graph, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(graph.idx_to_body)
    incident = np.bincount(graph.pre_idx, weights=current, minlength=n)
    incident += np.bincount(graph.post_idx, weights=current, minlength=n)
    selected = set(map(int, top_indices(incident, 62)))
    selected.update(map(int, graph.target_idx))
    selected.update(graph.body_to_idx[x] for x in FEATURED if x in graph.body_to_idx)

    # Give every featured candidate a local context: its strongest current-carrying
    # incident edges and their partner nodes are added even when globally modest.
    for body in FEATURED:
        if body not in graph.body_to_idx:
            continue
        node = graph.body_to_idx[body]
        incident_edges = np.flatnonzero((graph.pre_idx == node) | (graph.post_idx == node))
        if len(incident_edges) == 0:
            continue
        local = incident_edges[top_indices(current[incident_edges], min(4, len(incident_edges)))]
        selected.update(map(int, graph.pre_idx[local]))
        selected.update(map(int, graph.post_idx[local]))

    node_idx = np.array(sorted(selected), dtype=np.int64)
    mask = np.isin(graph.pre_idx, node_idx) & np.isin(graph.post_idx, node_idx) & (current > 0)
    candidates = np.flatnonzero(mask)
    edge_idx = candidates[top_indices(current[candidates], min(320, len(candidates)))]
    return node_idx, edge_idx


def plot_topology(graph, current: np.ndarray, evidence: pd.DataFrame) -> None:
    node_idx, edge_idx = build_network_selection(graph, current)
    dg = nx.DiGraph()
    for node in node_idx:
        dg.add_node(int(node))
    vmax = max(float(current[edge_idx].max()), 1e-16)
    for edge in edge_idx:
        dg.add_edge(int(graph.pre_idx[edge]), int(graph.post_idx[edge]), current=float(current[edge]))

    pos = nx.spring_layout(dg, seed=37, weight="current", iterations=350, k=1.65 / np.sqrt(max(len(dg), 1)))
    evidence_idx = evidence.set_index(evidence["bodyId"].astype(int))
    target_set = set(map(int, graph.target_idx))
    featured_idx = {graph.body_to_idx[x]: x for x in FEATURED if x in graph.body_to_idx}

    fig, ax = plt.subplots(figsize=(11.4, 9.4), constrained_layout=True)
    edge_weights = np.array([d["current"] for _, _, d in dg.edges(data=True)])
    if len(edge_weights):
        edge_widths = 0.25 + 3.0 * np.sqrt(edge_weights / edge_weights.max())
        nx.draw_networkx_edges(
            dg, pos, ax=ax, width=edge_widths, edge_color=edge_weights,
            edge_cmap=plt.cm.magma_r, edge_vmin=max(float(edge_weights.min()), 1e-16),
            edge_vmax=vmax, alpha=0.40, arrows=True, arrowstyle="-|>", arrowsize=7,
            node_size=40, connectionstyle="arc3,rad=0.035",
        )

    generic = [node for node in dg if node not in target_set and node not in featured_idx]
    nx.draw_networkx_nodes(
        dg, pos, nodelist=generic, node_size=30, node_color="#BCC2C9",
        edgecolors="white", linewidths=0.35, ax=ax, label="High-current context",
    )
    nx.draw_networkx_nodes(
        dg, pos, nodelist=[x for x in dg if x in target_set], node_size=66,
        node_color="#C92A3A", node_shape="D", edgecolors="white", linewidths=0.6,
        ax=ax, label="DN targets",
    )

    marker_for_class = {
        "dn_enriched_and_persists_under_rerouting": "o",
        "dn_enriched_output_block_only": "^",
        "nonspecific_but_persists_under_rerouting": "*",
    }
    for class_name in marker_for_class:
        nodes = []
        sizes = []
        for idx, body in featured_idx.items():
            if idx not in dg or body not in evidence_idx.index:
                continue
            row = evidence_idx.loc[body]
            if row["integrated_class"] == class_name:
                nodes.append(idx)
                sizes.append(145 + 1700 * float(row["actual_dn_target_effect"]))
        if nodes:
            nx.draw_networkx_nodes(
                dg, pos, nodelist=nodes, node_size=sizes,
                node_color=CLASS_COLORS[class_name], node_shape=marker_for_class[class_name],
                edgecolors="white", linewidths=1.0, ax=ax, label=CLASS_LABELS[class_name],
            )

    ax.legend(
        loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0,
        frameon=False, fontsize=8.5,
    )
    ax.axis("off")
    save_figure(fig, "Fig_control_candidate_topology")


def edge_trace_3d(graph, edge_idx: np.ndarray, name: str, color: str, width: float, opacity: float) -> go.Scatter3d:
    coords = graph.meta[["x", "y", "z"]].to_numpy(dtype=float)
    x: list[float | None] = []
    y: list[float | None] = []
    z: list[float | None] = []
    for edge in edge_idx:
        p = coords[graph.pre_idx[edge]]
        q = coords[graph.post_idx[edge]]
        x.extend([p[0], q[0], None])
        y.extend([p[1], q[1], None])
        z.extend([p[2], q[2], None])
    return go.Scatter3d(
        x=x, y=y, z=z, mode="lines", name=name, hoverinfo="skip",
        line=dict(color=color, width=width), opacity=opacity, showlegend=True,
    )


def make_interactive(graph, current: np.ndarray, evidence: pd.DataFrame) -> None:
    fig = go.Figure()
    meta = graph.meta.copy()
    comp = meta["compartment"].replace("", "unknown")
    for name in ["medulla", "lobula", "lobula_plate", "unknown"]:
        mask = comp.eq(name)
        rows = meta[mask]
        hover = (
            "bodyId=" + rows["bodyId"].astype(str)
            + "<br>type=" + rows["cell_type"].replace("", "untyped").astype(str)
            + "<br>compartment=" + name.replace("_", " ")
        )
        fig.add_trace(go.Scatter3d(
            x=rows["x"], y=rows["y"], z=rows["z"], mode="markers",
            name=name.replace("_", " "), text=hover, hovertemplate="%{text}<extra></extra>",
            marker=dict(size=1.7, color=COMPARTMENT_COLORS[name], opacity=0.18),
        ))

    edge_idx = top_indices(current, 2600)
    values = current[edge_idx]
    q1, q2 = np.quantile(values, [0.60, 0.90])
    groups = [
        (edge_idx[values < q1], "Current: top 2,600", "rgba(110,72,160,0.34)", 1.2, 0.35),
        (edge_idx[(values >= q1) & (values < q2)], "Current: upper 40%", "rgba(211,95,103,0.54)", 2.0, 0.55),
        (edge_idx[values >= q2], "Current: upper 10%", "rgba(248,196,79,0.85)", 3.2, 0.85),
    ]
    for idx, name, color, width, opacity in groups:
        fig.add_trace(edge_trace_3d(graph, idx, name, color, width, opacity))

    target = meta.iloc[graph.target_idx]
    fig.add_trace(go.Scatter3d(
        x=target["x"], y=target["y"], z=target["z"], mode="markers",
        name="DN targets", text="bodyId=" + target["bodyId"].astype(str),
        hovertemplate="DN target<br>%{text}<extra></extra>",
        marker=dict(size=6, color="#C92A3A", symbol="diamond", line=dict(color="white", width=1)),
    ))

    featured = evidence[evidence["bodyId"].astype(int).isin(FEATURED)].copy()
    for class_name, group in featured.groupby("integrated_class"):
        hover = [
            (
                f"<b>{row.display_name}</b> · bodyId {int(row.bodyId)}"
                f"<br>output-block drop: {100 * row.actual_dn_target_effect:.2f}%"
                f"<br>DN enrichment ratio: {row.target_enrichment_ratio_vs_random_median:.2f}"
                f"<br>BH q: {row.bh_q_random_effect_ge_actual:.4f}"
                f"<br>rerouting drop: {100 * row.structural_avoidance_relative_drop:.2f}%"
                f"<br>{CLASS_LABELS[class_name]}"
            )
            for row in group.itertuples()
        ]
        symbol = "circle" if class_name.endswith("rerouting") else "diamond"
        if class_name == "nonspecific_but_persists_under_rerouting":
            symbol = "x"
        fig.add_trace(go.Scatter3d(
            x=group["x"], y=group["y"], z=group["z"], mode="markers",
            name=CLASS_LABELS[class_name],
            customdata=hover, hovertemplate="%{customdata}<extra></extra>",
            marker=dict(size=8, color=CLASS_COLORS[class_name], symbol=symbol, line=dict(color="white", width=1.2)),
        ))

    fig.update_layout(
        title=None,
        template="plotly_white",
        legend=dict(x=0.84, y=1.0, xanchor="left", bgcolor="rgba(255,255,255,0)", borderwidth=0),
        margin=dict(l=0, r=0, b=0, t=10),
        scene=dict(
            xaxis_title="Canonical x", yaxis_title="Canonical y", zaxis_title="Canonical z",
            domain=dict(x=[0.0, 0.82], y=[0.0, 1.0]),
            aspectmode="data",
            camera=dict(eye=dict(x=0.90, y=1.00, z=0.60)),
        ),
    )
    fig.write_html(
        OUT_DIR / "interactive_connectome_control_map.html",
        include_plotlyjs=True, full_html=True,
        config={"displaylogo": False, "scrollZoom": True, "toImageButtonOptions": {"format": "png", "scale": 2}},
    )


def make_reagent_montage() -> pd.DataFrame:
    reagent = pd.read_csv(REAGENT_PATH)
    rows = reagent[reagent["janelia_mip_file"].fillna("").ne("")].copy()
    rows["local_path"] = rows["janelia_mip_file"].map(lambda p: STUDY / str(p))
    rows = rows[rows["local_path"].map(Path.exists)].reset_index(drop=True)

    fig = plt.figure(figsize=(13.5, 8.2), facecolor="white", constrained_layout=True)
    grid = fig.add_gridspec(2, 6)
    axes = [
        fig.add_subplot(grid[0, 0:2]),
        fig.add_subplot(grid[0, 2:4]),
        fig.add_subplot(grid[0, 4:6]),
        fig.add_subplot(grid[1, 1:3]),
        fig.add_subplot(grid[1, 3:5]),
    ]
    for ax in axes:
        ax.set_facecolor("black")
        ax.axis("off")
    for i, row in rows.iterrows():
        image = Image.open(row["local_path"]).convert("RGB")
        axes[i].imshow(image)
        stock = "" if pd.isna(row["bdsc_stock"]) else f" · BDSC {int(row['bdsc_stock'])}"
        annotation = str(row["janelia_annotation"]).split(";")[0]
        if "no clear cell-type name" in str(row["janelia_annotation"]):
            annotation = "unresolved in extracted metadata"
        axes[i].set_title(
            f"{chr(65 + i)}  {row['line_name']}{stock}\nSource: {annotation}",
            color="#20242A", fontsize=9.2, loc="left", pad=5,
        )
    for suffix in ["png", "pdf"]:
        fig.savefig(OUT_DIR / f"FigS_reagent_proxy_image_audit.{suffix}", dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    audit = pd.DataFrame({
        "candidate_query": rows["candidate"],
        "line_name": rows["line_name"],
        "bdsc_stock": rows["bdsc_stock"],
        "source_provider": "HHMI Janelia FlyLight / NeuronBridge",
        "license": "CC BY 4.0",
        "source_url": rows["janelia_mip_url"],
        "local_file": rows["janelia_mip_file"],
        "source_annotation": rows["janelia_annotation"],
        "biological_match_assessment": rows["biological_match_to_candidate"],
        "reuse_decision": "reagent_audit_only",
        "scientific_limitation": "Proxy or mismatch; must not be presented as anatomical validation of the candidate.",
        "required_attribution": "FlyLight Project Team, HHMI Janelia; CC BY 4.0; source URL; note resizing/cropping.",
    })
    return audit


def write_reuse_report(audit: pd.DataFrame) -> None:
    audit.to_csv(TABLE_DIR / "imported_image_reuse_audit.csv", index=False)
    text = """# Figure and imported-image reuse audit

## Computational figures

The spatial current map, candidate-topology panel, and standalone interactive HTML are generated directly from the canonical graph and the audited 17-target, 50-step successful-path-current model.

## Imported Janelia images

The five locally archived MIPs are reusable under CC BY 4.0 with source-level attribution to the FlyLight Project Team at HHMI Janelia, the source URL, and disclosure of resizing/cropping. They are scientifically suitable only for a **reagent feasibility audit**:

- the three LT83 searches are annotated as LC11, LoVC16, and LC18 proxies;
- Li39/SS04920 is annotated LT78/LT77 and is a mismatch;
- Li39/OL0037B lacks a sufficiently specific extracted annotation and remains unresolved.

Therefore, none should be captioned as a Li39 or LT83 expression pattern, validation image, or causal-anatomy result. A visually appealing mismatch is still a mismatch.

Official reuse basis: [Janelia's FlyLight Split-GAL4 collection page](https://www.janelia.org/open-science/fly-light-split-gal4-driver-collection) explicitly permits image reuse under CC BY 4.0, requests acknowledgment of the FlyLight Project Team, and asks users to cite the appropriate release paper. The final caption/reference list must identify the release-specific paper for each MIP rather than citing Janelia generically.

## FlyBase

No locally imported FlyBase image was identified in the study directory. FlyBase does not grant blanket reuse rights for images originating from other sources; any future FlyBase image must be traced to its original rights holder and licensed independently. A FlyBase page citation is not image permission.

Official policy: [FlyBase's Image Report guidance](https://wiki.flybase.org/wiki/FlyBase%3AImage_Report) directs permission requests for copyrighted images to the copyright holder of the original image, not to FlyBase.

## Figure limitations

- The spatial projections use neuron centroid coordinates, not neuropil meshes or reconstructed morphologies.
- The force-directed network panel is explicitly non-anatomical.
- Only the strongest 3,500/2,600 edge currents are rendered for legibility; calculations use the full graph.
- The interactive HTML is an exploratory companion and should not replace a fixed, citable main figure.
"""
    (REPORT_DIR / "figure_and_image_reuse_audit.md").write_text(text)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading canonical graph...")
    graph = load_graph()
    targets = target_definitions(graph)["audited17_finalpush_transport"]["transport_ids"]
    graph_t = graph_with_targets(graph, targets)
    print("Computing exact successful-path edge current...")
    sources = np.arange(len(graph.idx_to_body), dtype=np.int32)
    current = successful_path_edge_current(graph_t, graph_t.target_idx, 50, sources)
    evidence = load_evidence(graph_t)

    print("Rendering spatial projections...")
    plot_spatial_map(graph_t, current, evidence)
    print("Rendering abstract topology...")
    plot_topology(graph_t, current, evidence)
    print("Writing offline interactive 3D explorer...")
    make_interactive(graph_t, current, evidence)
    print("Rendering Janelia reagent proxy audit...")
    audit = make_reagent_montage()
    write_reuse_report(audit)
    print(f"Done. Outputs: {OUT_DIR}")


if __name__ == "__main__":
    main()
