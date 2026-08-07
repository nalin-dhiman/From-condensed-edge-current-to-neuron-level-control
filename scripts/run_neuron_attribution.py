#!/usr/bin/env python3
"""Neuron-level transport attribution and robustness analysis.

This analysis addresses four limitations of the initial candidate screen:

1. every eligible non-target neuron is screened by a common Monte Carlo
   all-outgoing-silencing estimator rather than only the top 75 flux carriers;
2. forward target-seeded PPR is compared with reverse-target PPR and an exact
   finite-horizon successful-path (committor-weighted) edge current;
3. neuron effects are tested under two target definitions, three horizons, and
   uniform versus explicitly defined optic-input-proxy sources;
4. the strongest neurons are compared with hundreds of compartment-, degree-,
   and strength-matched controls.

The Monte Carlo all-neuron estimator is exact in its estimand.  Silencing all
outgoing edges of a non-target neuron turns that neuron into a failure state.
Consequently, the relative loss of target-hit probability equals the fraction
of successful baseline walks that visited that neuron before reaching a target.
This lets one baseline simulation estimate the ablation effect of every neuron.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit
from scipy import sparse


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from run_candidate_analysis import (  # noqa: E402
    STUDY,
    finite_hit_probability,
    load_graph,
    pagerank_to_targets,
)
from run_target_set_audit import target_definitions  # noqa: E402


RESULTS_DIR = STUDY / "results"
TABLE_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"
REPORT_DIR = RESULTS_DIR / "audits"
INITIAL_TABLE_DIR = TABLE_DIR

TARGET_KEYS = ["audited17_finalpush_transport", "strict11_v2_7_final_inclusion"]
SOURCE_KEYS = ["uniform_all_nodes", "optic_input_proxy_R1toR8_L1toL5"]


def wilson_interval(successes: np.ndarray, totals: int, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Wilson interval for a vector of binomial proportions."""
    successes = np.asarray(successes, dtype=float)
    if totals <= 0:
        nan = np.full_like(successes, np.nan, dtype=float)
        return nan, nan
    p = successes / totals
    denom = 1.0 + z * z / totals
    center = (p + z * z / (2.0 * totals)) / denom
    radius = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * totals)) / totals) / denom
    return np.maximum(0.0, center - radius), np.minimum(1.0, center + radius)


def make_row_walk_csr(graph) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return CSR arrays and per-row cumulative probabilities for pre->post walks."""
    n = len(graph.idx_to_body)
    walk = sparse.csr_matrix((graph.weights, (graph.pre_idx, graph.post_idx)), shape=(n, n))
    row_sum = np.asarray(walk.sum(axis=1)).ravel()
    counts = np.diff(walk.indptr)
    denom = np.repeat(row_sum, counts)
    probs = np.divide(walk.data, denom, out=np.zeros_like(walk.data, dtype=float), where=denom > 0)
    cdf = probs.copy()
    for row in range(n):
        start, end = walk.indptr[row], walk.indptr[row + 1]
        if end > start:
            np.cumsum(cdf[start:end], out=cdf[start:end])
            cdf[end - 1] = 1.0
    return walk.indptr.astype(np.int64), walk.indices.astype(np.int32), cdf


@njit(cache=True)
def _sample_next(indptr: np.ndarray, indices: np.ndarray, cdf: np.ndarray, node: int) -> int:
    start = indptr[node]
    end = indptr[node + 1]
    if end <= start:
        return -1
    r = np.random.random()
    lo = start
    hi = end - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if r <= cdf[mid]:
            hi = mid
        else:
            lo = mid + 1
    return int(indices[lo])


@njit(cache=True)
def simulate_successful_path_visits(
    indptr: np.ndarray,
    indices: np.ndarray,
    cdf: np.ndarray,
    target_mask: np.ndarray,
    source_nodes: np.ndarray,
    use_uniform_sources: bool,
    type_code: np.ndarray,
    n_types: int,
    horizons: np.ndarray,
    n_walks: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate every node/type silencing effect from successful baseline paths."""
    np.random.seed(seed)
    n = len(target_mask)
    n_h = len(horizons)
    max_h = int(horizons[-1])
    hit_counts = np.zeros(n_h, dtype=np.int64)
    node_counts = np.zeros((n_h, n), dtype=np.int64)
    type_counts = np.zeros((n_h, n_types), dtype=np.int64)
    path = np.empty(max_h + 1, dtype=np.int32)

    for _ in range(n_walks):
        if use_uniform_sources:
            current = np.random.randint(0, n)
        else:
            current = int(source_nodes[np.random.randint(0, len(source_nodes))])
        path[0] = current
        path_len = 1
        hit_step = -1
        if target_mask[current]:
            hit_step = 0
        else:
            for step in range(1, max_h + 1):
                nxt = _sample_next(indptr, indices, cdf, current)
                if nxt < 0:
                    break
                current = nxt
                path[path_len] = current
                path_len += 1
                if target_mask[current]:
                    hit_step = step
                    break

        if hit_step < 0:
            continue

        for h_idx in range(n_h):
            if hit_step > horizons[h_idx]:
                continue
            hit_counts[h_idx] += 1

            # A successful trajectory is destroyed by silencing any distinct
            # non-target neuron it visits before target absorption.
            for pos in range(path_len):
                node = int(path[pos])
                if target_mask[node]:
                    continue
                duplicate = False
                for earlier in range(pos):
                    if path[earlier] == node:
                        duplicate = True
                        break
                if not duplicate:
                    node_counts[h_idx, node] += 1

            # Type-level output silencing is the union over all neurons of a
            # cell type; count a type at most once per successful trajectory.
            for pos in range(path_len):
                node = int(path[pos])
                if target_mask[node]:
                    continue
                code = int(type_code[node])
                if code < 0:
                    continue
                duplicate_type = False
                for earlier in range(pos):
                    earlier_node = int(path[earlier])
                    if not target_mask[earlier_node] and type_code[earlier_node] == code:
                        duplicate_type = True
                        break
                if not duplicate_type:
                    type_counts[h_idx, code] += 1

    return hit_counts, node_counts, type_counts


def source_definitions(graph) -> dict[str, np.ndarray]:
    """Define the original uniform source and a transparent optic-input proxy."""
    n = len(graph.idx_to_body)
    cell_type = graph.meta["cell_type"].fillna("").astype(str)
    # The canonical graph contains only a few explicitly typed photoreceptors.
    # Add lamina monopolar L1-L5 neurons to form a usable early-visual source
    # proxy.  The name deliberately says proxy rather than retinal population.
    optic = cell_type.str.match(r"^(?:R1-6|R7|R8|L[1-5])(?:$|[_-])", case=False, na=False)
    optic_idx = np.flatnonzero(optic.to_numpy()).astype(np.int32)
    return {
        "uniform_all_nodes": np.arange(n, dtype=np.int32),
        "optic_input_proxy_R1toR8_L1toL5": optic_idx,
    }


def type_encoding(graph) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = graph.meta["cell_type"].fillna("").astype(str)
    nonempty = sorted(x for x in labels.unique() if x)
    label_to_code = {label: i for i, label in enumerate(nonempty)}
    codes = labels.map(label_to_code).fillna(-1).astype(np.int32).to_numpy()
    counts = np.bincount(codes[codes >= 0], minlength=len(nonempty)).astype(int)
    return codes, np.asarray(nonempty, dtype=object), counts


def graph_with_targets(graph, body_ids: np.ndarray):
    idx = np.array([graph.body_to_idx[int(x)] for x in body_ids if int(x) in graph.body_to_idx], dtype=np.int64)
    return replace(graph, target_body_ids=np.asarray(body_ids, dtype=np.uint64), target_idx=idx)


def hit_probability_from_sources(transition: sparse.csr_matrix, target_idx: np.ndarray, horizon: int, sources: np.ndarray) -> float:
    n = transition.shape[0]
    target = np.zeros(n, dtype=bool)
    target[target_idx] = True
    mass = np.zeros(n, dtype=float)
    mass[sources] = 1.0 / len(sources)
    hit = 0.0
    for _ in range(horizon):
        hit += float(mass[target].sum())
        mass[target] = 0.0
        mass = transition @ mass
    hit += float(mass[target].sum())
    return hit


def run_all_neuron_robustness(
    graph,
    definitions: dict[str, dict[str, object]],
    sources: dict[str, np.ndarray],
    horizons: np.ndarray,
    replicates: int,
    walks_per_replicate: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    indptr, indices, cdf = make_row_walk_csr(graph)
    type_code, type_labels, type_sizes = type_encoding(graph)
    node_frames: list[pd.DataFrame] = []
    type_frames: list[pd.DataFrame] = []
    baseline_rows: list[dict[str, object]] = []

    for target_offset, target_key in enumerate(TARGET_KEYS):
        graph_t = graph_with_targets(graph, definitions[target_key]["transport_ids"])
        target_mask = np.zeros(len(graph.idx_to_body), dtype=np.bool_)
        target_mask[graph_t.target_idx] = True
        for source_offset, source_key in enumerate(SOURCE_KEYS):
            source_idx = sources[source_key]
            use_uniform = source_key == "uniform_all_nodes"
            rep_hits = np.zeros((replicates, len(horizons)), dtype=np.int64)
            rep_nodes = np.zeros((replicates, len(horizons), len(graph.idx_to_body)), dtype=np.int64)
            rep_types = np.zeros((replicates, len(horizons), len(type_labels)), dtype=np.int64)

            for rep in range(replicates):
                run_seed = seed + target_offset * 100_000 + source_offset * 10_000 + rep
                hits, nodes, types = simulate_successful_path_visits(
                    indptr,
                    indices,
                    cdf,
                    target_mask,
                    source_idx,
                    use_uniform,
                    type_code,
                    len(type_labels),
                    horizons,
                    walks_per_replicate,
                    run_seed,
                )
                rep_hits[rep] = hits
                rep_nodes[rep] = nodes
                rep_types[rep] = types

            total_walks = replicates * walks_per_replicate
            for h_idx, horizon in enumerate(horizons):
                total_hits = int(rep_hits[:, h_idx].sum())
                exact = hit_probability_from_sources(graph_t.transition, graph_t.target_idx, int(horizon), source_idx)
                mc = total_hits / total_walks
                baseline_rows.append(
                    {
                        "target_definition": target_key,
                        "target_count": len(graph_t.target_idx),
                        "source_definition": source_key,
                        "source_count": len(source_idx),
                        "horizon": int(horizon),
                        "replicates": replicates,
                        "walks_per_replicate": walks_per_replicate,
                        "total_walks": total_walks,
                        "successful_walks": total_hits,
                        "hit_probability_mc": mc,
                        "hit_probability_exact": exact,
                        "mc_minus_exact": mc - exact,
                    }
                )

                counts = rep_nodes[:, h_idx].sum(axis=0)
                effect = np.divide(counts, total_hits, out=np.zeros(len(counts), dtype=float), where=total_hits > 0)
                low, high = wilson_interval(counts, total_hits)
                rep_effect = np.divide(
                    rep_nodes[:, h_idx],
                    rep_hits[:, h_idx, None],
                    out=np.zeros_like(rep_nodes[:, h_idx], dtype=float),
                    where=rep_hits[:, h_idx, None] > 0,
                )
                node_frame = graph.meta.copy()
                node_frame.insert(0, "node_index", np.arange(len(node_frame)))
                node_frame.insert(0, "horizon", int(horizon))
                node_frame.insert(0, "source_definition", source_key)
                node_frame.insert(0, "target_definition", target_key)
                node_frame["successful_walks"] = total_hits
                node_frame["successful_walks_visiting_node"] = counts
                node_frame["relative_drop_all_outgoing_mc"] = effect
                node_frame["relative_drop_ci95_low"] = low
                node_frame["relative_drop_ci95_high"] = high
                node_frame["relative_drop_replicate_mean"] = rep_effect.mean(axis=0)
                node_frame["relative_drop_replicate_sd"] = rep_effect.std(axis=0, ddof=1) if replicates > 1 else 0.0
                node_frame["is_target"] = target_mask
                eligible = (~target_mask) & node_frame["out_strength"].fillna(0).gt(0).to_numpy()
                rank = np.full(len(node_frame), np.nan)
                eligible_idx = np.flatnonzero(eligible)
                order = eligible_idx[np.argsort(-effect[eligible_idx], kind="stable")]
                rank[order] = np.arange(1, len(order) + 1)
                node_frame["ablation_rank"] = rank
                node_frames.append(node_frame)

                t_counts = rep_types[:, h_idx].sum(axis=0)
                t_effect = np.divide(t_counts, total_hits, out=np.zeros(len(t_counts), dtype=float), where=total_hits > 0)
                t_low, t_high = wilson_interval(t_counts, total_hits)
                rep_t_effect = np.divide(
                    rep_types[:, h_idx],
                    rep_hits[:, h_idx, None],
                    out=np.zeros_like(rep_types[:, h_idx], dtype=float),
                    where=rep_hits[:, h_idx, None] > 0,
                )
                type_frame = pd.DataFrame(
                    {
                        "target_definition": target_key,
                        "source_definition": source_key,
                        "horizon": int(horizon),
                        "cell_type": type_labels,
                        "neurons_in_type": type_sizes,
                        "successful_walks": total_hits,
                        "successful_walks_visiting_type": t_counts,
                        "relative_drop_type_output_mc": t_effect,
                        "relative_drop_ci95_low": t_low,
                        "relative_drop_ci95_high": t_high,
                        "relative_drop_replicate_mean": rep_t_effect.mean(axis=0),
                        "relative_drop_replicate_sd": rep_t_effect.std(axis=0, ddof=1) if replicates > 1 else 0.0,
                    }
                )
                type_frame["type_ablation_rank"] = type_frame["relative_drop_type_output_mc"].rank(method="first", ascending=False)
                type_frame["relative_drop_per_neuron"] = np.divide(
                    type_frame["relative_drop_type_output_mc"],
                    type_frame["neurons_in_type"],
                    out=np.zeros(len(type_frame), dtype=float),
                    where=type_frame["neurons_in_type"].to_numpy() > 0,
                )
                type_frame["per_neuron_rank"] = type_frame["relative_drop_per_neuron"].rank(method="first", ascending=False)
                type_frames.append(type_frame)

    return pd.concat(node_frames, ignore_index=True), pd.concat(type_frames, ignore_index=True), pd.DataFrame(baseline_rows)


def reverse_target_edge_flux(graph, target_idx: np.ndarray, alpha: float) -> np.ndarray:
    """Target-seeded walk on the edge-reversed graph, mapped to original edges."""
    n = len(graph.idx_to_body)
    in_strength = np.bincount(graph.post_idx, weights=graph.weights, minlength=n)
    reverse_prob = np.divide(
        graph.weights,
        in_strength[graph.post_idx],
        out=np.zeros_like(graph.weights, dtype=float),
        where=in_strength[graph.post_idx] > 0,
    )
    reverse_transition = sparse.csr_matrix((reverse_prob, (graph.pre_idx, graph.post_idx)), shape=(n, n))
    pi_reverse = pagerank_to_targets(reverse_transition, target_idx, alpha)
    return pi_reverse[graph.post_idx] * reverse_prob


def successful_path_edge_current(graph, target_idx: np.ndarray, horizon: int, sources: np.ndarray) -> np.ndarray:
    """Exact expected edge traversals on paths that hit a target within horizon."""
    n = len(graph.idx_to_body)
    target = np.zeros(n, dtype=bool)
    target[target_idx] = True

    # hit[r, i] = probability of hitting a target within r steps from i.
    hit = np.zeros((horizon + 1, n), dtype=float)
    hit[0, target] = 1.0
    for r in range(1, horizon + 1):
        hit[r] = graph.transition.T @ hit[r - 1]
        hit[r, target] = 1.0

    mass = np.zeros(n, dtype=float)
    mass[sources] = 1.0 / len(sources)
    current = np.zeros(len(graph.weights), dtype=float)
    for t in range(horizon):
        mass[target] = 0.0
        remaining = horizon - t - 1
        current += mass[graph.pre_idx] * graph.edge_prob * hit[remaining, graph.post_idx]
        mass = graph.transition @ mass
    return current


def aggregate_flow_definition(graph, edge_score: np.ndarray, label: str, top_fraction: float) -> pd.DataFrame:
    n = len(graph.idx_to_body)
    k = max(1, int(math.floor(top_fraction * len(edge_score))))
    top = np.argpartition(edge_score, -k)[-k:]
    total = float(edge_score.sum())
    out_flux = np.bincount(graph.pre_idx[top], weights=edge_score[top], minlength=n)
    in_flux = np.bincount(graph.post_idx[top], weights=edge_score[top], minlength=n)
    incident = out_flux + in_flux
    order = np.argsort(-incident, kind="stable")
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(1, n + 1)
    out = graph.meta.copy()
    out.insert(0, "flow_definition", label)
    out["top_fraction"] = top_fraction
    out["top_edge_count"] = k
    out["top_edge_score_share"] = float(edge_score[top].sum() / total) if total > 0 else np.nan
    out["top_out_score"] = out_flux
    out["top_in_score"] = in_flux
    out["top_incident_score"] = incident
    out["top_out_score_share_total"] = out_flux / total if total > 0 else 0.0
    out["top_incident_score_share_total"] = incident / total if total > 0 else 0.0
    out["incident_rank"] = rank
    return out


def flow_definition_comparison(graph, graph_t, alpha: float, horizon: int, top_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    forward_pi = pagerank_to_targets(graph_t.transition, graph_t.target_idx, alpha)
    forward = forward_pi[graph_t.pre_idx] * graph_t.edge_prob
    reverse = reverse_target_edge_flux(graph_t, graph_t.target_idx, alpha)
    uniform_sources = np.arange(len(graph.idx_to_body), dtype=np.int32)
    successful = successful_path_edge_current(graph_t, graph_t.target_idx, horizon, uniform_sources)

    definitions = [
        ("forward_target_seeded_ppr", forward),
        ("reverse_target_seeded_ppr", reverse),
        ("finite_horizon_successful_path_current", successful),
    ]
    frames = [aggregate_flow_definition(graph_t, score, label, top_fraction) for label, score in definitions]
    summary = pd.DataFrame(
        [
            {
                "flow_definition": frame["flow_definition"].iloc[0],
                "top_fraction": top_fraction,
                "top_edge_count": int(frame["top_edge_count"].iloc[0]),
                "top_edge_score_share": float(frame["top_edge_score_share"].iloc[0]),
            }
            for frame in frames
        ]
    )
    return pd.concat(frames, ignore_index=True), summary


def matched_control_analysis(
    primary: pd.DataFrame,
    n_candidates: int,
    n_controls: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = primary[(~primary["is_target"]) & primary["out_strength"].fillna(0).gt(0)].copy()
    eligible = eligible.sort_values("relative_drop_all_outgoing_mc", ascending=False)
    candidates = eligible.head(n_candidates).copy()
    candidate_ids = set(candidates["bodyId"].astype(int))
    feature_cols = ["in_degree", "out_degree", "in_strength", "out_strength"]

    raw_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for _, candidate in candidates.iterrows():
        # Do not exclude the other high-ranked candidates.  Excluding all top-N
        # candidates would guarantee favorable empirical p-values by design.
        # Each candidate is compared with the full eligible population except
        # itself, then matched on compartment, degree, and strength.
        pool = eligible[eligible["bodyId"].astype(int).ne(int(candidate["bodyId"]))].copy()
        for col in feature_cols:
            pool[f"log_{col}"] = np.log1p(pool[col].astype(float).fillna(0))
        same = pool[pool["compartment"].eq(candidate["compartment"])].copy()
        if len(same) < n_controls:
            same = pool.copy()
        x_cols = [f"log_{c}" for c in feature_cols]
        values = same[x_cols].to_numpy(dtype=float)
        center = np.log1p(candidate[feature_cols].to_numpy(dtype=float))
        scale = np.nanstd(values, axis=0)
        scale[scale == 0] = 1.0
        same["match_distance"] = np.sqrt((((values - center) / scale) ** 2).sum(axis=1))
        controls = same.nsmallest(n_controls, "match_distance")
        cand_effect = float(candidate["relative_drop_all_outgoing_mc"])
        control_effect = controls["relative_drop_all_outgoing_mc"].to_numpy(dtype=float)
        median = float(np.median(control_effect))
        p = float((1 + np.sum(control_effect >= cand_effect)) / (1 + len(control_effect)))
        summary_rows.append(
            {
                "bodyId": int(candidate["bodyId"]),
                "cell_type": candidate["cell_type"],
                "compartment": candidate["compartment"],
                "candidate_rank": int(candidate["ablation_rank"]),
                "candidate_relative_drop": cand_effect,
                "candidate_ci95_low": float(candidate["relative_drop_ci95_low"]),
                "candidate_ci95_high": float(candidate["relative_drop_ci95_high"]),
                "matched_control_n": len(controls),
                "control_median_drop": median,
                "control_q95_drop": float(np.quantile(control_effect, 0.95)),
                "control_max_drop": float(np.max(control_effect)),
                "empirical_p_control_ge_candidate": p,
                "candidate_vs_control_median_ratio": cand_effect / median if median > 0 else np.inf,
            }
        )
        for _, control in controls.iterrows():
            raw_rows.append(
                {
                    "candidate_bodyId": int(candidate["bodyId"]),
                    "candidate_cell_type": candidate["cell_type"],
                    "candidate_relative_drop": cand_effect,
                    "control_bodyId": int(control["bodyId"]),
                    "control_cell_type": control["cell_type"],
                    "control_is_other_top_candidate": int(control["bodyId"]) in candidate_ids,
                    "control_relative_drop": float(control["relative_drop_all_outgoing_mc"]),
                    "match_distance": float(control["match_distance"]),
                    "control_in_degree": control["in_degree"],
                    "control_out_degree": control["out_degree"],
                    "control_in_strength": control["in_strength"],
                    "control_out_strength": control["out_strength"],
                }
            )
    return pd.DataFrame(raw_rows), pd.DataFrame(summary_rows).sort_values("candidate_rank")


def validate_mc_against_initial_exact(primary: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compare the exhaustive estimator with the prior exact top-75 ablations."""
    path = INITIAL_TABLE_DIR / "single_neuron_ablation_top75.csv"
    if not path.exists():
        return pd.DataFrame(), {}
    exact = pd.read_csv(path)
    compare = exact.merge(
        primary[
            [
                "bodyId",
                "ablation_rank",
                "relative_drop_all_outgoing_mc",
                "relative_drop_ci95_low",
                "relative_drop_ci95_high",
            ]
        ],
        on="bodyId",
        how="inner",
    )
    compare["mc_minus_exact"] = compare["relative_drop_all_outgoing_mc"] - compare["relative_drop_all_outgoing"]
    covered = compare["relative_drop_all_outgoing"].between(compare["relative_drop_ci95_low"], compare["relative_drop_ci95_high"])
    metrics = {
        "n_compared": float(len(compare)),
        "pearson_correlation": float(compare[["relative_drop_all_outgoing", "relative_drop_all_outgoing_mc"]].corr().iloc[0, 1]),
        "mean_absolute_error": float(compare["mc_minus_exact"].abs().mean()),
        "root_mean_squared_error": float(np.sqrt(np.mean(compare["mc_minus_exact"] ** 2))),
        "ci95_coverage": float(covered.mean()),
    }
    return compare.sort_values("ablation_rank"), metrics


def primary_and_robustness_tables(all_nodes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    primary_mask = (
        all_nodes["target_definition"].eq("audited17_finalpush_transport")
        & all_nodes["source_definition"].eq("uniform_all_nodes")
        & all_nodes["horizon"].eq(50)
    )
    primary = all_nodes[primary_mask].copy().sort_values("ablation_rank")

    selected_ids = primary.loc[(~primary["is_target"]) & primary["ablation_rank"].le(100), "bodyId"].astype(int)
    robust = all_nodes[all_nodes["bodyId"].astype(int).isin(set(selected_ids))].copy()
    summary = robust.groupby(["bodyId", "cell_type", "instance"], as_index=False).agg(
        configurations_tested=("ablation_rank", "count"),
        median_ablation_rank=("ablation_rank", "median"),
        worst_ablation_rank=("ablation_rank", "max"),
        best_ablation_rank=("ablation_rank", "min"),
        median_relative_drop=("relative_drop_all_outgoing_mc", "median"),
        min_relative_drop=("relative_drop_all_outgoing_mc", "min"),
        max_relative_drop=("relative_drop_all_outgoing_mc", "max"),
        top25_configuration_count=("ablation_rank", lambda x: int((x <= 25).sum())),
        top100_configuration_count=("ablation_rank", lambda x: int((x <= 100).sum())),
    )
    return primary, summary.sort_values(["top25_configuration_count", "median_ablation_rank"], ascending=[False, True])


def make_figures(
    primary: pd.DataFrame,
    all_nodes: pd.DataFrame,
    flow_ranks: pd.DataFrame,
    matched: pd.DataFrame,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    eligible = primary[(~primary["is_target"]) & primary["ablation_rank"].notna()].copy()
    top = eligible.nsmallest(20, "ablation_rank").sort_values("relative_drop_all_outgoing_mc")

    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    labels = [f"{int(r.bodyId)} {r.cell_type}" for _, r in top.iterrows()]
    ax.barh(labels, top["relative_drop_all_outgoing_mc"] * 100, color="#4477AA")
    ax.errorbar(
        top["relative_drop_all_outgoing_mc"] * 100,
        np.arange(len(top)),
        xerr=np.vstack(
            [
                (top["relative_drop_all_outgoing_mc"] - top["relative_drop_ci95_low"]) * 100,
                (top["relative_drop_ci95_high"] - top["relative_drop_all_outgoing_mc"]) * 100,
            ]
        ),
        fmt="none",
        ecolor="black",
        capsize=2,
        lw=0.8,
    )
    ax.set_xlabel("Estimated relative loss of target access (%)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exhaustive_all_neuron_ablation_top20.png", dpi=300)
    fig.savefig(FIG_DIR / "exhaustive_all_neuron_ablation_top20.pdf")
    plt.close(fig)

    primary_flow = flow_ranks[flow_ranks["flow_definition"].eq("forward_target_seeded_ppr")][
        ["bodyId", "top_incident_score_share_total", "incident_rank"]
    ]
    scatter = eligible.merge(primary_flow, on="bodyId", how="left")
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    x = scatter["top_incident_score_share_total"].clip(lower=1e-12)
    ax.scatter(x, scatter["relative_drop_all_outgoing_mc"] * 100, s=10, alpha=0.28, color="#4477AA")
    for body in [10051, 10915, 10387, 10771, 10266]:
        row = scatter[scatter["bodyId"].astype(int).eq(body)]
        if len(row):
            r = row.iloc[0]
            ax.annotate(f"{int(r.bodyId)} {r.cell_type}", (max(r.top_incident_score_share_total, 1e-12), r.relative_drop_all_outgoing_mc * 100), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Forward-PPR top-1% incident score share")
    ax.set_ylabel("Relative loss after output silencing (%)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "flux_carriage_vs_ablation_effect.png", dpi=300)
    fig.savefig(FIG_DIR / "flux_carriage_vs_ablation_effect.pdf")
    plt.close(fig)

    top_ids = eligible.nsmallest(20, "ablation_rank")["bodyId"].astype(int).to_list()
    robust = all_nodes[all_nodes["bodyId"].astype(int).isin(top_ids)].copy()
    robust["configuration"] = robust.apply(
        lambda r: f"{'T17' if r.target_definition.startswith('audited17') else 'T11'}|{'U' if r.source_definition == 'uniform_all_nodes' else 'O'}|H{int(r.horizon)}",
        axis=1,
    )
    configs = robust["configuration"].drop_duplicates().to_list()
    matrix = np.full((len(top_ids), len(configs)), np.nan)
    label_by_id = eligible.set_index("bodyId")["cell_type"].to_dict()
    for i, body in enumerate(top_ids):
        rows = robust[robust["bodyId"].astype(int).eq(body)].set_index("configuration")
        for j, config in enumerate(configs):
            if config in rows.index:
                matrix[i, j] = float(rows.loc[config, "ablation_rank"])
    fig, ax = plt.subplots(figsize=(10.5, 7.0))
    clipped = np.minimum(matrix, 200)
    im = ax.imshow(clipped, aspect="auto", cmap="viridis_r", vmin=1, vmax=200)
    ax.set_yticks(np.arange(len(top_ids)))
    ax.set_yticklabels([f"{body} {label_by_id.get(body, '')}" for body in top_ids], fontsize=8)
    ax.set_xticks(np.arange(len(configs)))
    ax.set_xticklabels(configs, rotation=60, ha="right", fontsize=8)
    fig.colorbar(im, ax=ax, label="Ablation rank")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "all_neuron_ablation_robustness_heatmap.png", dpi=300)
    fig.savefig(FIG_DIR / "all_neuron_ablation_robustness_heatmap.pdf")
    plt.close(fig)

    if len(matched):
        plot = matched.head(15).sort_values("candidate_vs_control_median_ratio")
        fig, ax = plt.subplots(figsize=(8.0, 6.0))
        labels = [f"{int(r.bodyId)} {r.cell_type}" for _, r in plot.iterrows()]
        ax.barh(labels, plot["candidate_vs_control_median_ratio"], color="#CC6677")
        ax.axvline(1.0, color="black", ls="--", lw=1)
        ax.set_xlabel("Candidate effect / matched-control median")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "expanded_matched_control_comparison.png", dpi=300)
        fig.savefig(FIG_DIR / "expanded_matched_control_comparison.pdf")
        plt.close(fig)


def write_report(
    args: argparse.Namespace,
    sources: dict[str, np.ndarray],
    baselines: pd.DataFrame,
    primary: pd.DataFrame,
    stability: pd.DataFrame,
    flow_ranks: pd.DataFrame,
    flow_summary: pd.DataFrame,
    matched: pd.DataFrame,
    type_results: pd.DataFrame,
    validation_metrics: dict[str, float],
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    eligible = primary[(~primary["is_target"]) & primary["ablation_rank"].notna()].nsmallest(25, "ablation_rank")
    candidate_cols = [
        "ablation_rank",
        "bodyId",
        "cell_type",
        "instance",
        "compartment",
        "relative_drop_all_outgoing_mc",
        "relative_drop_ci95_low",
        "relative_drop_ci95_high",
        "relative_drop_replicate_sd",
        "out_degree",
        "out_strength",
    ]
    selected = {10051, 10915, 10387, 10771, 10266}
    direction = flow_ranks[flow_ranks["bodyId"].astype(int).isin(selected)].pivot_table(
        index=["bodyId", "cell_type"], columns="flow_definition", values="incident_rank", aggfunc="first"
    ).reset_index()
    type_primary = type_results[
        type_results["target_definition"].eq("audited17_finalpush_transport")
        & type_results["source_definition"].eq("uniform_all_nodes")
        & type_results["horizon"].eq(50)
    ].nsmallest(20, "type_ablation_rank")
    baseline_primary = baselines[
        baselines["target_definition"].eq("audited17_finalpush_transport")
        & baselines["source_definition"].eq("uniform_all_nodes")
        & baselines["horizon"].eq(50)
    ].iloc[0]
    li39 = primary[primary["bodyId"].astype(int).eq(10051)]
    li39_text = "Li39/10051 was not eligible or was never visited in successful paths."
    if len(li39):
        r = li39.iloc[0]
        li39_text = (
            f"Li39/10051 exhaustive rank: {int(r.ablation_rank)}; estimated relative drop "
            f"{100*r.relative_drop_all_outgoing_mc:.2f}% "
            f"(95% Wilson CI {100*r.relative_drop_ci95_low:.2f}–{100*r.relative_drop_ci95_high:.2f}%)."
        )

    lines = [
        "# Neuron-attribution analysis audit",
        "",
        "## Scope and estimand",
        "",
        f"This run screened every eligible non-target neuron using {args.replicates} independent replicates of {args.walks_per_replicate:,} weighted walks per target/source configuration.",
        "Silencing all outgoing edges makes a neuron a failure state. Its relative ablation effect is therefore the fraction of successful baseline trajectories that visited that neuron before target absorption.",
        "",
        f"The optic-input proxy contains {len(sources['optic_input_proxy_R1toR8_L1toL5']):,} neurons typed as R1–R8 or L1–L5. It is a sensitivity population, not a complete retinal source set.",
        "",
        "## Primary result: T17, uniform sources, H=50",
        "",
        f"Exact baseline target-hit probability: {baseline_primary.hit_probability_exact:.8f}; Monte Carlo estimate: {baseline_primary.hit_probability_mc:.8f}.",
        li39_text,
        "",
        eligible[candidate_cols].to_markdown(index=False),
        "",
        "## Estimator validation against prior exact ablations",
        "",
        (
            f"Across {int(validation_metrics.get('n_compared', 0))} previously tested neurons, the exhaustive Monte Carlo estimator had "
            f"Pearson correlation {validation_metrics.get('pearson_correlation', np.nan):.6f}, "
            f"mean absolute error {validation_metrics.get('mean_absolute_error', np.nan):.6g}, and "
            f"95% interval coverage {100*validation_metrics.get('ci95_coverage', np.nan):.1f}%."
        ),
        "",
        "## Direction-aware flow comparison",
        "",
        "Forward target-seeded PPR, reverse-target PPR, and finite-horizon successful-path current answer different directional questions. Candidate claims should be based on agreement or explicitly tied to one definition.",
        "",
        flow_summary.to_markdown(index=False),
        "",
        direction.to_markdown(index=False),
        "",
        "## Robustness of primary top candidates",
        "",
        stability.head(30).to_markdown(index=False),
        "",
        "## Expanded matched controls",
        "",
        matched.head(20).to_markdown(index=False),
        "",
        "Controls are selected from the complete eligible non-target population (including other top candidates) and matched within compartment on log in/out degree and log in/out strength. The empirical comparison is descriptive because candidates were selected from the same exhaustive screen; it is not a confirmatory p-value or experimental evidence.",
        "",
        "## Type-level output-silencing screen",
        "",
        type_primary[["type_ablation_rank", "cell_type", "neurons_in_type", "relative_drop_type_output_mc", "relative_drop_ci95_low", "relative_drop_ci95_high"]].to_markdown(index=False),
        "",
        "Type-level effects are union perturbations and naturally increase with the number of neurons in a type. They must be interpreted together with `neurons_in_type` and the size-normalized columns in the full table.",
        "",
        "## Independent-connectome replication status",
        "",
        "A local FlyWire female-brain edge table was audited, but it uses large FlyWire root IDs and no neuPrint-bodyId-to-FlyWire-rootId mapping is available in this project. The ranked cells therefore cannot be transferred without risking false identity matches. Independent-connectome replication remains future work and is not claimed here.",
        "",
        "## Interpretation rules",
        "",
        "- `forward_target_seeded_ppr` propagates from targets along synaptic direction and should not be described as literal flow toward targets.",
        "- `reverse_target_seeded_ppr` maps the upstream neighborhood by walking backward from targets.",
        "- `finite_horizon_successful_path_current` is the most direct edge-current measure for paths that actually reach a target under the stated source and horizon.",
        "- The exhaustive neuron screen removes the top-75 selection bias of the earlier package.",
        "- Monte Carlo confidence intervals quantify sampling error, not connectome reconstruction uncertainty or animal-to-animal variability.",
        "- All conclusions remain in silico and should use `predicted transport-control point` or `modeled vulnerability`, never `biologically necessary neuron`.",
        "",
        "## Interpretation decision gate",
        "",
        "A neuron should be called a robust model control point only if it ranks highly in the exhaustive screen, remains high across target/source/horizon settings, exceeds expanded matched controls, and is interpretable under reverse-target or successful-path current—not solely forward target-seeded PPR.",
        "",
        "The subsequent matched-random-target and alternative-intervention analysis materially refines this conclusion. Li39 remains the strongest general output-block vulnerability but is not enriched for the audited DN targets (matched-null BH q=0.911). Five candidates—LT1c/10764, LC31b/12236, LT1b/10231, LT60/16474, and LPT52/11169—are DN-target enriched after BH correction and retain a positive effect under structural avoidance/rerouting. The definitive interpretation is in `results/audits/specificity_and_silencing_tests.md`; simple output-block rank should no longer be used alone.",
    ]
    (REPORT_DIR / "neuron_attribution_audit.md").write_text("\n".join(lines) + "\n")

def write_readme(args: argparse.Namespace, sources: dict[str, np.ndarray]) -> None:
    text = f"""# Reproduction run summary

This directory contains the exhaustive, direction-aware extension of the initial
flux-backbone candidate study.

## Reproduce

From the repository root:

```bash
python scripts/run_neuron_attribution.py \\
  --replicates {args.replicates} \\
  --walks-per-replicate {args.walks_per_replicate}
```

Then run the matched-target and intervention-definition tests:

```bash
python scripts/run_specificity_and_rerouting.py \\
  --random-target-sets 200 \\
  --random-target-walks 100000 \\
  --target-match-neighborhood 3 \\
  --partial-replicates 4 \\
  --partial-walks-per-replicate 250000
```

The run uses two target definitions, horizons {', '.join(map(str, args.horizons))},
and two source definitions.  The optic-input proxy contains
{len(sources['optic_input_proxy_R1toR8_L1toL5']):,} R1–R8/L1–L5 typed neurons.

## Scope limitation

The local FlyWire female-brain files use a different root-ID namespace, and this
project does not contain a neuPrint-to-FlyWire neuron mapping. Independent-
connectome replication is therefore not included; all biological claims must
remain explicitly in silico and connectome-specific.

## Principal outputs

- `results/tables/exhaustive_all_neuron_ablation_primary.parquet`
- `results/tables/all_neuron_ablation_robustness.parquet`
- `results/tables/flow_definition_candidate_ranks.csv.gz`
- `results/tables/expanded_matched_control_summary.csv`
- `results/tables/cell_type_ablation_robustness.csv.gz`
- `results/audits/neuron_attribution_audit.md`
- `results/tables/matched_random_target_specificity_summary.csv`
- `results/tables/partial_output_failure_all_neurons.csv.gz`
- `results/tables/structural_avoidance_sensitivity.csv`
- `results/tables/integrated_candidate_evidence.csv`
- `results/audits/specificity_and_silencing_tests.md`
"""
    (RESULTS_DIR / "RUN_SUMMARY.md").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=4)
    parser.add_argument("--walks-per-replicate", type=int, default=250_000)
    parser.add_argument("--horizons", nargs="+", type=int, default=[20, 50, 100])
    parser.add_argument("--alpha", type=float, default=0.15)
    parser.add_argument("--top-fraction", type=float, default=0.01)
    parser.add_argument("--matched-controls", type=int, default=250)
    parser.add_argument("--matched-candidates", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20260807)
    args = parser.parse_args()
    args.horizons = sorted(set(args.horizons))
    if 50 not in args.horizons:
        raise ValueError("Horizon 50 is required for the primary comparison.")

    for directory in [RESULTS_DIR, TABLE_DIR, FIG_DIR, REPORT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    graph = load_graph()
    definitions = target_definitions(graph)
    sources = source_definitions(graph)
    if len(sources["optic_input_proxy_R1toR8_L1toL5"]) == 0:
        raise RuntimeError("Optic-input proxy source set is empty.")

    all_nodes, type_results, baselines = run_all_neuron_robustness(
        graph,
        definitions,
        sources,
        np.asarray(args.horizons, dtype=np.int64),
        args.replicates,
        args.walks_per_replicate,
        args.seed,
    )
    primary, stability = primary_and_robustness_tables(all_nodes)

    graph17 = graph_with_targets(graph, definitions["audited17_finalpush_transport"]["transport_ids"])
    flow_ranks, flow_summary = flow_definition_comparison(graph, graph17, args.alpha, 50, args.top_fraction)
    matched_raw, matched_summary = matched_control_analysis(primary, args.matched_candidates, args.matched_controls)
    exact_validation, validation_metrics = validate_mc_against_initial_exact(primary)

    primary.to_parquet(
        TABLE_DIR / "exhaustive_all_neuron_ablation_primary.parquet",
        index=False,
        compression="zstd",
    )
    # Node annotations are stored once in canonical/annotation tables. Keeping
    # them in every target/source/horizon row would duplicate the same metadata
    # twelve times and obscure the actual robustness measurements.
    robustness_columns = [
        "target_definition",
        "source_definition",
        "horizon",
        "bodyId",
        "successful_walks",
        "successful_walks_visiting_node",
        "relative_drop_all_outgoing_mc",
        "relative_drop_ci95_low",
        "relative_drop_ci95_high",
        "relative_drop_replicate_mean",
        "relative_drop_replicate_sd",
        "is_target",
        "ablation_rank",
    ]
    all_nodes[robustness_columns].to_parquet(
        TABLE_DIR / "all_neuron_ablation_robustness.parquet",
        index=False,
        compression="zstd",
    )
    stability.to_csv(TABLE_DIR / "all_neuron_ablation_rank_stability.csv", index=False)
    baselines.to_csv(TABLE_DIR / "source_target_horizon_baselines.csv", index=False)
    type_results.to_csv(TABLE_DIR / "cell_type_ablation_robustness.csv.gz", index=False, compression="gzip")
    flow_ranks.to_csv(TABLE_DIR / "flow_definition_candidate_ranks.csv.gz", index=False, compression="gzip")
    flow_summary.to_csv(TABLE_DIR / "flow_definition_summary.csv", index=False)
    matched_raw.to_csv(TABLE_DIR / "expanded_matched_control_raw.csv.gz", index=False, compression="gzip")
    matched_summary.to_csv(TABLE_DIR / "expanded_matched_control_summary.csv", index=False)
    exact_validation.to_csv(TABLE_DIR / "monte_carlo_vs_exact_validation.csv", index=False)
    pd.DataFrame([validation_metrics]).to_csv(TABLE_DIR / "monte_carlo_vs_exact_validation_summary.csv", index=False)

    make_figures(primary, all_nodes, flow_ranks, matched_summary)
    write_report(args, sources, baselines, primary, stability, flow_ranks, flow_summary, matched_summary, type_results, validation_metrics)
    write_readme(args, sources)
    print(f"Done. Analysis written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
