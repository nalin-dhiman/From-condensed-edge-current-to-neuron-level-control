#!/usr/bin/env python3
"""Follow-up analysis: map high-flux edges to neurons and prioritize ablations.

This script uses the repository's canonical graph and annotation tables to
identify top current-carrying edges, aggregate them to neuron-level candidates,
and run static transport-ablation tests.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT

NODES_PATH = ROOT / "data/canonical/nodes.parquet"
EDGES_PATH = ROOT / "data/canonical/edges.parquet"
TARGET_PATH = ROOT / "data/annotations/descending_neurons.csv"
COMPARTMENT_PATH = ROOT / "data/annotations/neuron_compartment_membership.csv"
TYPE_GROUP_PATH = ROOT / "data/annotations/neuron_type_groups.csv"

TABLE_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"
REPORT_DIR = ROOT / "results/audits"


@dataclass(frozen=True)
class GraphData:
    nodes: pd.DataFrame
    edges: pd.DataFrame
    meta: pd.DataFrame
    body_to_idx: dict[int, int]
    idx_to_body: np.ndarray
    pre_idx: np.ndarray
    post_idx: np.ndarray
    weights: np.ndarray
    distances: np.ndarray
    out_strength: np.ndarray
    transition: sparse.csr_matrix
    edge_prob: np.ndarray
    target_body_ids: np.ndarray
    target_idx: np.ndarray


def clean_text_series(series: pd.Series) -> pd.Series:
    out = series.astype("string").fillna("")
    out = out.replace({"<NA>": "", "nan": "", "None": ""})
    return out.astype(str)


def optional_col(frame: pd.DataFrame, name: str) -> pd.Series:
    if name in frame.columns:
        return clean_text_series(frame[name])
    return pd.Series([""] * len(frame), index=frame.index, dtype=object)


def map_optional_csv(path: Path, key: str, value: str) -> dict[int, str]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    if key not in frame.columns or value not in frame.columns:
        return {}
    tmp = frame[[key, value]].dropna(subset=[key]).drop_duplicates(subset=[key])
    return dict(zip(tmp[key].astype(np.uint64), clean_text_series(tmp[value])))


def build_metadata(nodes: pd.DataFrame) -> pd.DataFrame:
    meta = pd.DataFrame(
        {
            "bodyId": nodes["bodyId"].astype(np.uint64),
            "cell_type": optional_col(nodes, "type"),
            "flywire_type": optional_col(nodes, "flywireType:string"),
            "instance": optional_col(nodes, "instance:string"),
            "hemilineage": optional_col(nodes, "hemilineage:string"),
            "predicted_nt": optional_col(nodes, "predictedNt:string"),
            "consensus_nt": optional_col(nodes, "consensusNt:string"),
            "x": nodes["x"] if "x" in nodes.columns else np.nan,
            "y": nodes["y"] if "y" in nodes.columns else np.nan,
            "z": nodes["z"] if "z" in nodes.columns else np.nan,
            "in_degree": nodes["in_degree"] if "in_degree" in nodes.columns else np.nan,
            "out_degree": nodes["out_degree"] if "out_degree" in nodes.columns else np.nan,
            "in_strength": nodes["in_strength"] if "in_strength" in nodes.columns else np.nan,
            "out_strength": nodes["out_strength"] if "out_strength" in nodes.columns else np.nan,
        }
    )

    compartment = map_optional_csv(COMPARTMENT_PATH, "bodyId", "compartment")
    type_group = map_optional_csv(TYPE_GROUP_PATH, "bodyId", "Type_Group")
    type_from_group = map_optional_csv(TYPE_GROUP_PATH, "bodyId", "type")
    compartment_from_group = map_optional_csv(TYPE_GROUP_PATH, "bodyId", "compartment")

    meta["compartment"] = meta["bodyId"].map(compartment).fillna("")
    group_comp = meta["bodyId"].map(compartment_from_group).fillna("")
    meta.loc[meta["compartment"].eq(""), "compartment"] = group_comp[meta["compartment"].eq("")]
    meta["type_group"] = meta["bodyId"].map(type_group).fillna("")
    group_type = meta["bodyId"].map(type_from_group).fillna("")
    meta.loc[meta["cell_type"].eq(""), "cell_type"] = group_type[meta["cell_type"].eq("")]

    for col in ["cell_type", "flywire_type", "instance", "hemilineage", "predicted_nt", "consensus_nt", "compartment", "type_group"]:
        meta[col] = clean_text_series(meta[col])
    return meta


def load_graph() -> GraphData:
    nodes = pd.read_parquet(NODES_PATH)
    edges = pd.read_parquet(EDGES_PATH)
    meta = build_metadata(nodes)

    idx_to_body = nodes["bodyId"].astype(np.uint64).to_numpy()
    body_to_idx = {int(body): i for i, body in enumerate(idx_to_body)}

    pre_body = edges["pre"].astype(np.uint64).to_numpy()
    post_body = edges["post"].astype(np.uint64).to_numpy()
    pre_idx = np.fromiter((body_to_idx[int(x)] for x in pre_body), dtype=np.int64, count=len(pre_body))
    post_idx = np.fromiter((body_to_idx[int(x)] for x in post_body), dtype=np.int64, count=len(post_body))
    weights = edges["s_ij"].to_numpy(dtype=float)
    # Edge length is exactly recoverable from the canonical node centroids, so
    # it is derived here instead of duplicated for all 6.1 million edges in
    # the distribution file.
    coordinates = nodes[["x", "y", "z"]].to_numpy(dtype=float)
    distances = np.square(coordinates[pre_idx, 0] - coordinates[post_idx, 0])
    for dimension in (1, 2):
        delta = coordinates[pre_idx, dimension] - coordinates[post_idx, dimension]
        distances += np.square(delta)
    np.sqrt(distances, out=distances)

    n = len(nodes)
    out_strength = np.bincount(pre_idx, weights=weights, minlength=n)
    edge_prob = np.divide(weights, out_strength[pre_idx], out=np.zeros_like(weights, dtype=float), where=out_strength[pre_idx] > 0)
    transition = sparse.csr_matrix((edge_prob, (post_idx, pre_idx)), shape=(n, n))

    targets = pd.read_csv(TARGET_PATH)["bodyId"].astype(np.uint64).to_numpy()
    target_idx = np.array([body_to_idx[int(x)] for x in targets if int(x) in body_to_idx], dtype=np.int64)

    return GraphData(
        nodes=nodes,
        edges=edges,
        meta=meta,
        body_to_idx=body_to_idx,
        idx_to_body=idx_to_body,
        pre_idx=pre_idx,
        post_idx=post_idx,
        weights=weights,
        distances=distances,
        out_strength=out_strength,
        transition=transition,
        edge_prob=edge_prob,
        target_body_ids=targets,
        target_idx=target_idx,
    )


def pagerank_to_targets(transition: sparse.csr_matrix, target_idx: np.ndarray, alpha: float, tol: float = 1e-12, max_iter: int = 10000) -> np.ndarray:
    n = transition.shape[0]
    restart = np.zeros(n, dtype=float)
    restart[target_idx] = 1.0 / len(target_idx)
    pi = restart.copy()
    for _ in range(max_iter):
        new_pi = (1.0 - alpha) * (transition @ pi) + alpha * restart
        total = new_pi.sum()
        if total > 0:
            new_pi /= total
        if np.linalg.norm(new_pi - pi, 1) < tol:
            return new_pi
        pi = new_pi
    return pi / pi.sum()


def finite_hit_probability(transition: sparse.csr_matrix, target_idx: np.ndarray, horizon: int) -> float:
    n = transition.shape[0]
    is_target = np.zeros(n, dtype=bool)
    is_target[target_idx] = True
    mass = np.ones(n, dtype=float) / n
    hit = 0.0
    for _ in range(horizon):
        hit += float(mass[is_target].sum())
        mass[is_target] = 0.0
        mass = transition @ mass
    hit += float(mass[is_target].sum())
    return hit


def build_removed_transition(graph: GraphData, remove_edges: np.ndarray) -> sparse.csr_matrix:
    m = len(graph.weights)
    if len(remove_edges) == 0:
        return graph.transition
    keep = np.ones(m, dtype=bool)
    keep[remove_edges] = False
    kept_pre = graph.pre_idx[keep]
    kept_post = graph.post_idx[keep]
    kept_weights = graph.weights[keep]
    new_out = np.bincount(kept_pre, weights=kept_weights, minlength=len(graph.idx_to_body))
    data = np.divide(kept_weights, new_out[kept_pre], out=np.zeros_like(kept_weights), where=new_out[kept_pre] > 0)
    nonzero = data > 0
    return sparse.csr_matrix((data[nonzero], (kept_post[nonzero], kept_pre[nonzero])), shape=graph.transition.shape)


def add_prefixed_metadata(frame: pd.DataFrame, meta: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    meta_cols = ["bodyId", "cell_type", "flywire_type", "instance", "compartment", "type_group", "hemilineage", "predicted_nt", "consensus_nt"]
    right = meta[meta_cols].rename(columns={c: f"{prefix}_{c}" for c in meta_cols})
    right = right.rename(columns={f"{prefix}_bodyId": f"{prefix}_meta_bodyId"})
    return frame.merge(right, left_on=key, right_on=f"{prefix}_meta_bodyId", how="left").drop(columns=[f"{prefix}_meta_bodyId"])


def top_flux_edges(graph: GraphData, flux: np.ndarray, top_fraction: float) -> tuple[pd.DataFrame, np.ndarray]:
    m = len(flux)
    k = max(1, int(np.floor(top_fraction * m)))
    top_unsorted = np.argpartition(flux, -k)[-k:]
    top_idx = top_unsorted[np.argsort(flux[top_unsorted])[::-1]]
    total_flux = float(flux.sum())
    cumulative = np.cumsum(flux[top_idx]) / total_flux

    table = pd.DataFrame(
        {
            "rank": np.arange(1, k + 1),
            "edge_index": top_idx,
            "pre_bodyId": graph.edges["pre"].to_numpy(dtype=np.uint64)[top_idx],
            "post_bodyId": graph.edges["post"].to_numpy(dtype=np.uint64)[top_idx],
            "synapse_weight": graph.weights[top_idx],
            "distance": graph.distances[top_idx],
            "transition_probability": graph.edge_prob[top_idx],
            "flux": flux[top_idx],
            "flux_share": flux[top_idx] / total_flux,
            "cumulative_flux_share": cumulative,
            "post_is_target": np.isin(graph.post_idx[top_idx], graph.target_idx),
            "pre_is_target": np.isin(graph.pre_idx[top_idx], graph.target_idx),
        }
    )
    table = add_prefixed_metadata(table, graph.meta, "pre_bodyId", "pre")
    table = add_prefixed_metadata(table, graph.meta, "post_bodyId", "post")
    return table, top_idx


def aggregate_neurons(graph: GraphData, edge_table: pd.DataFrame, total_flux: float) -> pd.DataFrame:
    out = edge_table.groupby("pre_bodyId").agg(
        top1_out_edges=("edge_index", "count"),
        top1_out_flux=("flux", "sum"),
        top1_out_synapse_weight=("synapse_weight", "sum"),
        top1_out_partners=("post_bodyId", "nunique"),
    )
    inc = edge_table.groupby("post_bodyId").agg(
        top1_in_edges=("edge_index", "count"),
        top1_in_flux=("flux", "sum"),
        top1_in_synapse_weight=("synapse_weight", "sum"),
        top1_in_partners=("pre_bodyId", "nunique"),
    )
    bodies = np.array(sorted(set(out.index.astype(np.uint64)).union(set(inc.index.astype(np.uint64)))), dtype=np.uint64)
    cand = graph.meta[graph.meta["bodyId"].isin(bodies)].copy()
    cand = cand.merge(out, left_on="bodyId", right_index=True, how="left")
    cand = cand.merge(inc, left_on="bodyId", right_index=True, how="left")
    fill_cols = [
        "top1_out_edges",
        "top1_out_flux",
        "top1_out_synapse_weight",
        "top1_out_partners",
        "top1_in_edges",
        "top1_in_flux",
        "top1_in_synapse_weight",
        "top1_in_partners",
    ]
    cand[fill_cols] = cand[fill_cols].fillna(0)
    count_cols = [c for c in fill_cols if c.endswith("edges") or c.endswith("partners")]
    cand[count_cols] = cand[count_cols].astype(int)
    cand["top1_incident_edges"] = cand["top1_out_edges"] + cand["top1_in_edges"]
    cand["top1_incident_flux"] = cand["top1_out_flux"] + cand["top1_in_flux"]
    cand["top1_net_flux_out_minus_in"] = cand["top1_out_flux"] - cand["top1_in_flux"]
    cand["top1_out_flux_share_of_total"] = cand["top1_out_flux"] / total_flux
    cand["top1_incident_flux_share_of_total"] = cand["top1_incident_flux"] / total_flux
    cand["is_target"] = cand["bodyId"].isin(graph.target_body_ids)
    cand["annotation_quality_0to3"] = (
        cand["cell_type"].ne("").astype(int)
        + cand["type_group"].ne("").astype(int)
        + cand["compartment"].ne("").astype(int)
    )
    cand["candidate_role"] = "unclassified"
    cand.loc[cand["top1_out_flux"].gt(0) & cand["top1_in_flux"].eq(0), "candidate_role"] = "source_like"
    cand.loc[cand["top1_out_flux"].eq(0) & cand["top1_in_flux"].gt(0), "candidate_role"] = "sink_like"
    cand.loc[cand["top1_out_flux"].gt(0) & cand["top1_in_flux"].gt(0), "candidate_role"] = "relay_like"
    cand.loc[cand["is_target"], "candidate_role"] = "target"
    cand = cand.sort_values(["top1_incident_flux", "top1_out_flux"], ascending=False)
    return cand


def edge_indices_by_pre(pre_idx: np.ndarray, candidate_indices: np.ndarray, top_idx: np.ndarray | None = None) -> dict[int, np.ndarray]:
    source_edges = np.arange(len(pre_idx)) if top_idx is None else top_idx
    source_pre = pre_idx if top_idx is None else pre_idx[top_idx]
    return {int(idx): source_edges[source_pre == idx] for idx in candidate_indices}


def minmax(values: pd.Series) -> pd.Series:
    values = values.astype(float).fillna(0.0)
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - lo) / (hi - lo)


def run_single_neuron_ablation(
    graph: GraphData,
    candidates: pd.DataFrame,
    top_idx: np.ndarray,
    baseline_hit: float,
    horizon: int,
    n_candidates: int,
) -> pd.DataFrame:
    eligible = candidates[(~candidates["is_target"]) & (candidates["out_strength"].fillna(0).gt(0))].copy()
    eligible = eligible.sort_values(["top1_incident_flux", "top1_out_flux"], ascending=False).head(n_candidates)
    body_ids = eligible["bodyId"].astype(np.uint64).to_numpy()
    idxs = np.array([graph.body_to_idx[int(x)] for x in body_ids], dtype=np.int64)

    all_out_edges = edge_indices_by_pre(graph.pre_idx, idxs, None)
    top_out_edges = edge_indices_by_pre(graph.pre_idx, idxs, top_idx)

    rows = []
    for body, idx in zip(body_ids, idxs):
        body_int = int(body)
        remove_all = all_out_edges[int(idx)]
        t_all = build_removed_transition(graph, remove_all)
        hit_all = finite_hit_probability(t_all, graph.target_idx, horizon)

        remove_top = top_out_edges[int(idx)]
        if len(remove_top):
            t_top = build_removed_transition(graph, remove_top)
            hit_top = finite_hit_probability(t_top, graph.target_idx, horizon)
        else:
            hit_top = baseline_hit

        rows.append(
            {
                "bodyId": body_int,
                "removed_all_outgoing_edges": int(len(remove_all)),
                "removed_top1_outgoing_edges": int(len(remove_top)),
                "hit_after_all_outgoing_ablation": hit_all,
                "relative_drop_all_outgoing": (baseline_hit - hit_all) / baseline_hit if baseline_hit else np.nan,
                "hit_after_top1_outgoing_ablation": hit_top,
                "relative_drop_top1_outgoing": (baseline_hit - hit_top) / baseline_hit if baseline_hit else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_small_set_ablation(
    graph: GraphData,
    prioritized: pd.DataFrame,
    candidate_pool: pd.DataFrame,
    baseline_hit: float,
    horizon: int,
    reps: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    k_values = [1, 2, 5, 10, 20]
    k_values = [k for k in k_values if k <= len(prioritized)]
    pool = candidate_pool[(~candidate_pool["is_target"]) & (candidate_pool["out_strength"].fillna(0).gt(0))]
    pool_body = pool["bodyId"].astype(np.uint64).to_numpy()
    pool_idx = np.array([graph.body_to_idx[int(x)] for x in pool_body], dtype=np.int64)
    pre_to_edges = edge_indices_by_pre(graph.pre_idx, np.unique(pool_idx), None)

    def transition_for_bodies(body_ids: np.ndarray) -> tuple[float, int]:
        idxs = [graph.body_to_idx[int(x)] for x in body_ids]
        remove = np.concatenate([pre_to_edges[int(idx)] for idx in idxs if int(idx) in pre_to_edges])
        if len(remove) == 0:
            return baseline_hit, 0
        hit = finite_hit_probability(build_removed_transition(graph, remove), graph.target_idx, horizon)
        return hit, int(len(remove))

    rows = []
    ranked_body = prioritized["bodyId"].astype(np.uint64).to_numpy()
    for k in k_values:
        hit, removed = transition_for_bodies(ranked_body[:k])
        rows.append(
            {
                "selection": "priority_ranked",
                "k_neurons": k,
                "replicate": 0,
                "removed_outgoing_edges": removed,
                "hit_probability": hit,
                "relative_drop": (baseline_hit - hit) / baseline_hit if baseline_hit else np.nan,
                "bodyIds": ";".join(map(str, ranked_body[:k])),
            }
        )
        for rep in range(1, reps + 1):
            sampled = rng.choice(pool_body, size=k, replace=False)
            hit_r, removed_r = transition_for_bodies(sampled)
            rows.append(
                {
                    "selection": "random_from_backbone_candidate_pool",
                    "k_neurons": k,
                    "replicate": rep,
                    "removed_outgoing_edges": removed_r,
                    "hit_probability": hit_r,
                    "relative_drop": (baseline_hit - hit_r) / baseline_hit if baseline_hit else np.nan,
                    "bodyIds": ";".join(map(str, sampled)),
                }
            )
    return pd.DataFrame(rows)


def make_figures(edge_flux: np.ndarray, edge_table: pd.DataFrame, prioritized: pd.DataFrame, small_sets: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sorted_flux = np.sort(edge_flux)[::-1]
    cum = np.cumsum(sorted_flux) / sorted_flux.sum()
    x = np.arange(1, len(cum) + 1) / len(cum)

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot(x * 100, cum * 100, lw=2)
    ax.axvline(1, color="tab:red", ls="--", lw=1)
    ax.axhline(edge_table["flux_share"].sum() * 100, color="tab:red", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Directed edges included, ranked by flux (%)")
    ax.set_ylabel("Cumulative stationary edge flux (%)")
    ax.set_title("Target-conditioned flux concentration")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "flux_concentration_curve.png", dpi=300)
    fig.savefig(FIG_DIR / "flux_concentration_curve.pdf")
    plt.close(fig)

    top = prioritized.head(20).iloc[::-1].copy()
    labels = top.apply(
        lambda r: f"{int(r.bodyId)}  {str(r.cell_type)[:16] or str(r.type_group)[:16]}",
        axis=1,
    )
    fig, ax = plt.subplots(figsize=(8.8, 7.4))
    ax.barh(labels, top["priority_score"], color="#4477AA")
    ax.set_xlabel("Prioritization score")
    ax.set_title("Top model-prioritized neuron candidates")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "top_neuron_candidate_scores.png", dpi=300)
    fig.savefig(FIG_DIR / "top_neuron_candidate_scores.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    priority = small_sets[small_sets["selection"].eq("priority_ranked")]
    random = small_sets[small_sets["selection"].ne("priority_ranked")]
    random_summary = random.groupby("k_neurons")["relative_drop"].agg(["median", "quantile"])
    q25 = random.groupby("k_neurons")["relative_drop"].quantile(0.25)
    q75 = random.groupby("k_neurons")["relative_drop"].quantile(0.75)
    xs = sorted(random["k_neurons"].unique())
    ax.fill_between(xs, q25.reindex(xs).to_numpy() * 100, q75.reindex(xs).to_numpy() * 100, color="#BBBBBB", alpha=0.45, label="random IQR")
    ax.plot(xs, random.groupby("k_neurons")["relative_drop"].median().reindex(xs).to_numpy() * 100, color="#777777", marker="o", label="random median")
    ax.plot(priority["k_neurons"], priority["relative_drop"] * 100, color="#CC6677", marker="o", lw=2, label="priority ranked")
    ax.set_xlabel("Number of neurons ablated")
    ax.set_ylabel("Relative drop in finite-horizon target access (%)")
    ax.set_title("Small-set static ablation test")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "small_set_ablation.png", dpi=300)
    fig.savefig(FIG_DIR / "small_set_ablation.pdf")
    plt.close(fig)


def write_summary(
    args: argparse.Namespace,
    graph: GraphData,
    edge_table: pd.DataFrame,
    candidates: pd.DataFrame,
    prioritized: pd.DataFrame,
    small_sets: pd.DataFrame,
    baseline_hit: float,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    top1_share = 100.0 * edge_table["flux_share"].sum()
    unique_pre = edge_table["pre_bodyId"].nunique()
    unique_post = edge_table["post_bodyId"].nunique()
    unique_all = len(set(edge_table["pre_bodyId"]).union(set(edge_table["post_bodyId"])))
    best = prioritized.head(15)[
        [
            "bodyId",
            "cell_type",
            "instance",
            "compartment",
            "type_group",
            "top1_incident_flux_share_of_total",
            "relative_drop_all_outgoing",
            "relative_drop_top1_outgoing",
            "priority_score",
        ]
    ].copy()

    priority_sets = small_sets[small_sets["selection"].eq("priority_ranked")][["k_neurons", "relative_drop", "removed_outgoing_edges"]]
    lines = [
        "# Follow-up flux-backbone neuron candidate study",
        "",
        "## Headline results",
        "",
        f"- Canonical graph: {len(graph.nodes):,} neurons and {len(graph.edges):,} directed weighted edges.",
        f"- Target set used for the restart process: {len(graph.target_idx)} descending neurons loaded from `{TARGET_PATH.relative_to(ROOT)}`.",
        f"- Top {args.top_fraction:.2%} of edges contains {len(edge_table):,} edges and carries {top1_share:.2f}% of stationary target-conditioned flux.",
        f"- These high-flux edges touch {unique_all:,} unique neurons ({unique_pre:,} presynaptic, {unique_post:,} postsynaptic).",
        f"- Baseline finite-horizon target-hitting probability at horizon {args.horizon}: {baseline_hit:.6g}.",
        "",
        "## Top prioritized candidates",
        "",
        best.to_markdown(index=False),
        "",
        "## Small-set ablation summary",
        "",
        priority_sets.to_markdown(index=False),
        "",
        "## Critical interpretation",
        "",
        "- The primary target set is `audited17_finalpush_transport`: 17 in-graph descending-neuron targets from the final target file. Run `scripts/run_target_set_audit.py` to reproduce the 17-vs-11 provenance check.",
        "- These are model-prioritized candidates, not direct biological proof of vulnerability.",
        "- The ablation model is static: after edge or neuron removal, remaining outgoing probabilities are renormalized, but no plasticity, homeostatic compensation, growth, or activity-dependent rerouting is simulated.",
        "- Single-neuron ablation removes outgoing synaptic influence from a neuron. This is closer to a silencing or output-blocking model than a physical lesion of all incident synapses.",
        "- Targets themselves are excluded from prioritization because removing a target neuron would trivially affect target access.",
        "- Experimental follow-up should first check annotation confidence, genetic accessibility, cell-type reproducibility across individuals, and whether the candidate is anatomically feasible to perturb without broad off-target effects.",
        "",
    ]
    (REPORT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.15, help="Restart probability for target-conditioned diffusion.")
    parser.add_argument("--horizon", type=int, default=50, help="Finite-horizon hitting window.")
    parser.add_argument("--top-fraction", type=float, default=0.01, help="Fraction of directed edges defining the flux backbone.")
    parser.add_argument("--n-candidates", type=int, default=75, help="Number of non-target high-flux neurons to test by single-neuron ablation.")
    parser.add_argument("--random-reps", type=int, default=20, help="Random controls per small-set size.")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    graph = load_graph()
    pi = pagerank_to_targets(graph.transition, graph.target_idx, args.alpha)
    edge_flux = pi[graph.pre_idx] * graph.edge_prob
    total_flux = float(edge_flux.sum())

    edge_table, top_idx = top_flux_edges(graph, edge_flux, args.top_fraction)
    edge_table.to_csv(TABLE_DIR / "top_flux_edges_top1pct.csv", index=False)

    candidates = aggregate_neurons(graph, edge_table, total_flux)
    candidates.to_csv(TABLE_DIR / "backbone_neuron_candidates_all.csv", index=False)

    baseline_hit = finite_hit_probability(graph.transition, graph.target_idx, args.horizon)
    ablation = run_single_neuron_ablation(graph, candidates, top_idx, baseline_hit, args.horizon, args.n_candidates)
    ablation.to_csv(TABLE_DIR / f"single_neuron_ablation_top{args.n_candidates}.csv", index=False)

    enriched = candidates.merge(ablation, on="bodyId", how="left")
    enriched["priority_score"] = (
        0.45 * minmax(enriched["relative_drop_all_outgoing"])
        + 0.25 * minmax(enriched["top1_incident_flux_share_of_total"])
        + 0.15 * minmax(enriched["top1_out_flux_share_of_total"])
        + 0.15 * (enriched["annotation_quality_0to3"].fillna(0) / 3.0)
    )
    prioritized = enriched[(~enriched["is_target"]) & enriched["relative_drop_all_outgoing"].notna()].copy()
    prioritized = prioritized.sort_values(["priority_score", "relative_drop_all_outgoing", "top1_incident_flux"], ascending=False)
    prioritized.to_csv(TABLE_DIR / "prioritized_experimental_candidates.csv", index=False)

    small_sets = run_small_set_ablation(graph, prioritized, candidates, baseline_hit, args.horizon, args.random_reps, args.seed)
    small_sets.to_csv(TABLE_DIR / "small_set_ablation_results.csv", index=False)

    make_figures(edge_flux, edge_table, prioritized, small_sets)
    write_summary(args, graph, edge_table, candidates, prioritized, small_sets, baseline_hit)

    manifest = pd.DataFrame(
        {
            "path": [
                "tables/top_flux_edges_top1pct.csv",
                "tables/backbone_neuron_candidates_all.csv",
                f"tables/single_neuron_ablation_top{args.n_candidates}.csv",
                "tables/prioritized_experimental_candidates.csv",
                "tables/small_set_ablation_results.csv",
                "figures/flux_concentration_curve.png",
                "figures/top_neuron_candidate_scores.png",
                "figures/small_set_ablation.png",
                "reports/summary.md",
                "tables/target_set_summary.csv",
                "tables/target_set_provenance_audit.csv",
                "tables/target_set_metric_sensitivity.csv",
                "tables/target_set_top25_flux_candidates.csv",
                "figures/target_set_sensitivity.png",
                "reports/target_set_audit.md",
            ],
            "description": [
                "Ranked top 1% target-conditioned edge-flux backbone with pre/post annotations.",
                "All neurons touched by the top-flux backbone, aggregated by incoming/outgoing flux.",
                "Static single-neuron outgoing-ablation simulation for the top non-target candidates.",
                "Prioritized experimental candidate list combining modeled effect, flux, and annotation quality.",
                "Small-set ablation tests for priority-ranked neuron sets with random backbone-pool controls.",
                "Cumulative edge-flux concentration curve.",
                "Bar plot of top candidate scores.",
                "Priority-ranked versus random small-set ablation plot.",
                "Human-readable study summary and caveats.",
                "Target definition summary for the primary 17-target set and stricter 11-target sensitivity.",
                "Body-level provenance table across local descending-neuron target definitions.",
                "Flux and top-1% deletion sensitivity across target definitions.",
                "Top flux candidates under each target definition.",
                "Target-set sensitivity bar plot.",
                "Human-readable target provenance and decision note.",
            ],
        }
    )
    manifest.to_csv(STUDY / "MANIFEST.csv", index=False)
    print(f"Done. Outputs written under {STUDY}")


if __name__ == "__main__":
    main()
