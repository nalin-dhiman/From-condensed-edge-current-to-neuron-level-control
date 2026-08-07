#!/usr/bin/env python3
"""Graph and target-set robustness analyses for neuron-level transport.

This script evaluates graph-uncertainty rank stability, cumulative top-k neuron
output failure, and balance diagnostics for the matched-target null.
"""

from __future__ import annotations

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
from scipy.stats import spearmanr


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from run_candidate_analysis import STUDY, load_graph  # noqa: E402
from run_neuron_attribution import (  # noqa: E402
    _sample_next,
    graph_with_targets,
    make_row_walk_csr,
    simulate_successful_path_visits,
    wilson_interval,
)
from run_target_set_audit import target_definitions  # noqa: E402


RESULTS_DIR = STUDY / "results"
TABLE_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"
REPORT_DIR = RESULTS_DIR / "audits"

PRIMARY_PATH = TABLE_DIR / "exhaustive_all_neuron_ablation_primary.parquet"
PAIR_PATH = TABLE_DIR / "matched_random_target_pairs.csv.gz"

FEATURED = {
    10051: "Li39",
    10764: "LT1c",
    12236: "LC31b",
    10231: "LT1b",
    16474: "LT60",
    11169: "LPT52",
}


def graph_variant(graph, weights: np.ndarray, keep: np.ndarray | None = None):
    """Return GraphData with a changed weighted edge set."""
    if keep is None:
        keep = np.ones(len(graph.weights), dtype=bool)
    keep = np.asarray(keep, dtype=bool)
    new_weights = np.asarray(weights, dtype=float)[keep]
    pre = graph.pre_idx[keep]
    post = graph.post_idx[keep]
    distances = graph.distances[keep]
    edges = graph.edges.loc[keep].reset_index(drop=True)
    n = len(graph.idx_to_body)
    out_strength = np.bincount(pre, weights=new_weights, minlength=n)
    edge_prob = np.divide(
        new_weights, out_strength[pre], out=np.zeros_like(new_weights),
        where=out_strength[pre] > 0,
    )
    transition = sparse.csr_matrix((edge_prob, (post, pre)), shape=(n, n))
    return replace(
        graph,
        edges=edges,
        pre_idx=pre,
        post_idx=post,
        weights=new_weights,
        distances=distances,
        out_strength=out_strength,
        edge_prob=edge_prob,
        transition=transition,
    )


def simulate_variant_effects(graph, n_walks: int, seed: int) -> tuple[np.ndarray, int]:
    indptr, indices, cdf = make_row_walk_csr(graph)
    target_mask = np.zeros(len(graph.idx_to_body), dtype=np.bool_)
    target_mask[graph.target_idx] = True
    type_code = np.full(len(graph.idx_to_body), -1, dtype=np.int32)
    hits, counts, _ = simulate_successful_path_visits(
        indptr,
        indices,
        cdf,
        target_mask,
        np.arange(len(graph.idx_to_body), dtype=np.int32),
        True,
        type_code,
        0,
        np.array([50], dtype=np.int32),
        n_walks,
        seed,
    )
    success = int(hits[0])
    effect = counts[0].astype(float) / success if success else np.zeros(len(graph.idx_to_body))
    return effect, success


def rank_array(effect: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    rank = np.full(len(effect), np.nan)
    idx = np.flatnonzero(eligible)
    order = idx[np.argsort(-effect[idx], kind="stable")]
    rank[order] = np.arange(1, len(order) + 1)
    return rank


def graph_uncertainty_analysis(graph, n_walks: int = 200_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    primary = pd.read_parquet(PRIMARY_PATH)
    n = len(graph.idx_to_body)
    primary_effect = np.full(n, np.nan)
    for row in primary.itertuples():
        if int(row.bodyId) in graph.body_to_idx:
            primary_effect[graph.body_to_idx[int(row.bodyId)]] = float(row.relative_drop_all_outgoing_mc)
    target_mask = np.zeros(n, dtype=bool)
    target_mask[graph.target_idx] = True
    primary_eligible = (~target_mask) & (graph.out_strength > 0) & np.isfinite(primary_effect)
    primary_rank = rank_array(primary_effect, primary_eligible)
    primary_top20 = set(np.flatnonzero(primary_rank <= 20))

    conditions: list[tuple[str, str, int, object]] = []
    for threshold in [2, 5, 10]:
        conditions.append(("edge_threshold", f"sij_ge_{threshold}", threshold, threshold))
    for sigma in [0.10, 0.25]:
        for replicate in range(5):
            conditions.append(("weight_noise", f"lognormal_sigma_{sigma:.2f}", replicate, sigma))
    for retain in [0.90, 0.75]:
        for replicate in range(5):
            conditions.append(("synapse_thinning", f"retain_{retain:.2f}", replicate, retain))

    summary_rows = []
    candidate_rows = []
    base_counts = np.rint(graph.weights).astype(np.int64)
    for condition_number, (family, label, replicate, parameter) in enumerate(conditions):
        rng = np.random.default_rng(71_000 + condition_number)
        if family == "edge_threshold":
            threshold = int(parameter)
            keep = graph.weights >= threshold
            variant = graph_variant(graph, graph.weights, keep)
        elif family == "weight_noise":
            sigma = float(parameter)
            multiplier = rng.lognormal(mean=-0.5 * sigma * sigma, sigma=sigma, size=len(graph.weights))
            variant = graph_variant(graph, graph.weights * multiplier)
            keep = np.ones(len(graph.weights), dtype=bool)
        else:
            retain = float(parameter)
            thinned = rng.binomial(base_counts, retain).astype(float)
            keep = thinned > 0
            variant = graph_variant(graph, thinned, keep)

        effect, successes = simulate_variant_effects(variant, n_walks, seed=91_000 + condition_number)
        eligible = (~target_mask) & (variant.out_strength > 0) & np.isfinite(primary_effect)
        rank = rank_array(effect, eligible)
        common = eligible & primary_eligible
        rho = float(spearmanr(effect[common], primary_effect[common]).statistic)
        top20 = set(np.flatnonzero(rank <= 20))
        summary_rows.append(
            {
                "condition_family": family,
                "condition": label,
                "replicate": replicate,
                "walks": n_walks,
                "successful_walks": successes,
                "retained_edges": len(variant.weights),
                "retained_edge_fraction": len(variant.weights) / len(graph.weights),
                "retained_weight_fraction": float(variant.weights.sum() / graph.weights.sum()),
                "spearman_effect_vs_primary": rho,
                "top20_overlap_count": len(primary_top20 & top20),
                "top20_jaccard": len(primary_top20 & top20) / len(primary_top20 | top20),
            }
        )
        for body, name in FEATURED.items():
            idx = graph.body_to_idx[body]
            candidate_rows.append(
                {
                    "condition_family": family,
                    "condition": label,
                    "replicate": replicate,
                    "bodyId": body,
                    "cell_type": name,
                    "relative_drop": effect[idx],
                    "rank": rank[idx],
                }
            )
        print(f"{condition_number + 1:02d}/{len(conditions)} {label} rep={replicate}: rho={rho:.4f}, successes={successes}")

    summary = pd.DataFrame(summary_rows)
    candidates = pd.DataFrame(candidate_rows)
    summary.to_csv(TABLE_DIR / "graph_uncertainty_rank_stability.csv", index=False)
    candidates.to_csv(TABLE_DIR / "graph_uncertainty_featured_candidates.csv", index=False)
    plot_graph_uncertainty(summary, candidates)
    return summary, candidates


def plot_graph_uncertainty(summary: pd.DataFrame, candidates: pd.DataFrame) -> None:
    family_order = ["edge_threshold", "weight_noise", "synapse_thinning"]
    family_labels = ["Edge threshold", "Weight noise", "Synapse thinning"]
    colors = ["#536878", "#8B5FBF", "#D77A30"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), constrained_layout=True)

    for x, (family, color) in enumerate(zip(family_order, colors), start=1):
        vals = summary.loc[summary["condition_family"].eq(family), "spearman_effect_vs_primary"].to_numpy()
        jitter = np.linspace(-0.10, 0.10, len(vals)) if len(vals) > 1 else np.array([0.0])
        axes[0].scatter(x + jitter, vals, s=28, color=color, edgecolor="white", linewidth=0.5, zorder=3)
        axes[0].plot([x - 0.18, x + 0.18], [np.median(vals)] * 2, color="black", lw=1.3)
    axes[0].set_xticks([1, 2, 3], family_labels)
    axes[0].set_ylabel("Spearman correlation with primary effects")
    axes[0].set_ylim(0, 1.02)
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[0].text(-0.12, 1.04, "A", transform=axes[0].transAxes, weight="bold", fontsize=12)

    featured_order = ["Li39", "LT1c", "LC31b", "LT1b", "LT60", "LPT52"]
    for i, name in enumerate(featured_order):
        vals = candidates.loc[candidates["cell_type"].eq(name), "rank"].dropna().to_numpy()
        axes[1].boxplot(
            vals, positions=[i + 1], widths=0.55, patch_artist=True, showfliers=False,
            boxprops=dict(facecolor="#DDE3E8", edgecolor="#536878"),
            medianprops=dict(color="#1F2A33", linewidth=1.2),
            whiskerprops=dict(color="#536878"), capprops=dict(color="#536878"),
        )
    axes[1].set_xticks(range(1, len(featured_order) + 1), featured_order, rotation=35, ha="right")
    axes[1].set_ylabel("Rank across graph perturbations")
    axes[1].invert_yaxis()
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].text(-0.12, 1.04, "B", transform=axes[1].transAxes, weight="bold", fontsize=12)

    for suffix in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"graph_uncertainty_rank_stability.{suffix}", dpi=320, bbox_inches="tight")
    plt.close(fig)


@njit(cache=True)
def cumulative_ranked_output_failure(
    indptr: np.ndarray,
    indices: np.ndarray,
    cdf: np.ndarray,
    target_mask: np.ndarray,
    node_rank: np.ndarray,
    k_values: np.ndarray,
    horizon: int,
    n_walks: int,
    seed: int,
) -> tuple[int, np.ndarray]:
    np.random.seed(seed)
    n = len(target_mask)
    destroyed = np.zeros(len(k_values), dtype=np.int64)
    path = np.empty(horizon + 1, dtype=np.int32)
    successes = 0
    for _ in range(n_walks):
        current = np.random.randint(0, n)
        path[0] = current
        path_len = 1
        hit = target_mask[current]
        if not hit:
            for _step in range(1, horizon + 1):
                nxt = _sample_next(indptr, indices, cdf, current)
                if nxt < 0:
                    break
                current = nxt
                path[path_len] = current
                path_len += 1
                if target_mask[current]:
                    hit = True
                    break
        if not hit:
            continue
        successes += 1
        minimum_rank = n + 1
        for pos in range(path_len):
            node = int(path[pos])
            if not target_mask[node] and node_rank[node] < minimum_rank:
                minimum_rank = int(node_rank[node])
        for k_idx in range(len(k_values)):
            if minimum_rank < k_values[k_idx]:
                destroyed[k_idx] += 1
    return successes, destroyed


def cumulative_topk_analysis(graph, n_walks: int = 1_000_000) -> pd.DataFrame:
    primary = pd.read_parquet(PRIMARY_PATH)
    primary = primary[(~primary["is_target"].astype(bool)) & primary["out_strength"].gt(0)].copy()
    primary = primary.sort_values("ablation_rank")
    n = len(graph.idx_to_body)
    node_rank = np.full(n, n + 1, dtype=np.int32)
    individual = []
    for zero_rank, row in enumerate(primary.itertuples()):
        if int(row.bodyId) in graph.body_to_idx:
            node_rank[graph.body_to_idx[int(row.bodyId)]] = zero_rank
            individual.append(float(row.relative_drop_all_outgoing_mc))
    individual = np.asarray(individual)
    k_values = np.array([1, 2, 5, 10, 20, 50, 100, 250, 500, 1000], dtype=np.int32)
    indptr, indices, cdf = make_row_walk_csr(graph)
    target_mask = np.zeros(n, dtype=np.bool_)
    target_mask[graph.target_idx] = True
    successes, destroyed = cumulative_ranked_output_failure(
        indptr, indices, cdf, target_mask, node_rank, k_values,
        50, n_walks, 240_711,
    )
    low, high = wilson_interval(destroyed, successes)
    rows = []
    for j, k in enumerate(k_values):
        effects = individual[:k]
        independent = 1.0 - float(np.prod(1.0 - effects))
        union = float(destroyed[j] / successes)
        rows.append(
            {
                "top_k_neurons": int(k),
                "walks": n_walks,
                "successful_walks": successes,
                "successful_walks_destroyed": int(destroyed[j]),
                "cumulative_relative_drop": union,
                "ci95_low": float(low[j]),
                "ci95_high": float(high[j]),
                "independent_visit_benchmark": independent,
                "sum_individual_effects": float(effects.sum()),
                "overlap_below_sum": float(effects.sum() - union),
                "departure_from_independence": union - independent,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "cumulative_topk_neuron_output_failure.csv", index=False)
    plot_cumulative_topk(out)
    return out


def plot_cumulative_topk(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.8), constrained_layout=True)
    x = table["top_k_neurons"].to_numpy()
    y = table["cumulative_relative_drop"].to_numpy()
    ax.fill_between(x, table["ci95_low"], table["ci95_high"], color="#3264A8", alpha=0.18, linewidth=0)
    ax.plot(x, y, "o-", color="#3264A8", lw=1.7, ms=4, label="Observed path-union effect")
    ax.plot(x, table["independent_visit_benchmark"], "--", color="#D77A30", lw=1.4, label="Independent-visit benchmark")
    ax.set_xscale("log")
    ax.set_xlabel("Number of top-ranked neurons blocked")
    ax.set_ylabel("Relative loss of target-reaching paths")
    ax.set_ylim(0, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8)
    for suffix in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"cumulative_topk_neuron_output_failure.{suffix}", dpi=320, bbox_inches="tight")
    plt.close(fig)


def target_match_balance_analysis() -> pd.DataFrame:
    pairs = pd.read_csv(PAIR_PATH)
    columns = [c for c in pairs.columns if c.startswith("standardized_difference_")]
    labels = [c.replace("standardized_difference_", "").replace("_", " ") for c in columns]
    rows = []
    for col, label in zip(columns, labels):
        values = pairs[col].to_numpy(dtype=float)
        rows.append(
            {
                "covariate": label,
                "mean_standardized_difference": float(np.mean(values)),
                "absolute_mean_standardized_difference": float(abs(np.mean(values))),
                "median_absolute_pair_difference": float(np.median(np.abs(values))),
                "q95_absolute_pair_difference": float(np.quantile(np.abs(values), 0.95)),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(TABLE_DIR / "target_match_balance_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), constrained_layout=True)
    axes[0].boxplot(
        [pairs[c].to_numpy() for c in columns], showfliers=False, patch_artist=True,
        boxprops=dict(facecolor="#DDE3E8", edgecolor="#536878"),
        medianprops=dict(color="#1F2A33"), whiskerprops=dict(color="#536878"),
        capprops=dict(color="#536878"),
    )
    axes[0].axhline(0, color="#6C737A", lw=0.8)
    axes[0].set_xticks(range(1, len(labels) + 1), labels, rotation=38, ha="right")
    axes[0].set_ylabel("Matched minus observed (standardized)")
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[0].text(-0.12, 1.04, "A", transform=axes[0].transAxes, weight="bold", fontsize=12)

    values = summary["absolute_mean_standardized_difference"].to_numpy()
    axes[1].barh(np.arange(len(labels)), values, color="#536878")
    axes[1].axvline(0.10, color="#C92A3A", linestyle="--", lw=1)
    axes[1].set_yticks(np.arange(len(labels)), labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Absolute mean standardized difference")
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].text(-0.12, 1.04, "B", transform=axes[1].transAxes, weight="bold", fontsize=12)

    for suffix in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"target_match_balance.{suffix}", dpi=320, bbox_inches="tight")
    plt.close(fig)
    return summary


def write_report(uncertainty: pd.DataFrame, candidates: pd.DataFrame, cumulative: pd.DataFrame, balance: pd.DataFrame) -> None:
    medians = uncertainty.groupby("condition_family")["spearman_effect_vs_primary"].median()
    minima = uncertainty.groupby("condition_family")["spearman_effect_vs_primary"].min()
    li39 = candidates[candidates["cell_type"].eq("Li39")]
    text = f"""# Submission robustness analyses

## Graph uncertainty

All-neuron output-block effects were re-estimated under three edge thresholds, ten multiplicative-weight-noise realizations, and ten synapse-thinning realizations. Each condition used 200,000 uniform-source walks with the audited 17-target set and a 50-step horizon.

- Median Spearman effect correlations with the primary screen: edge threshold {medians['edge_threshold']:.4f}, weight noise {medians['weight_noise']:.4f}, synapse thinning {medians['synapse_thinning']:.4f}.
- Minimum correlations: edge threshold {minima['edge_threshold']:.4f}, weight noise {minima['weight_noise']:.4f}, synapse thinning {minima['synapse_thinning']:.4f}.
- Li39 rank range across all perturbations: {int(li39['rank'].min())}--{int(li39['rank'].max())}.

These are reconstruction-perturbation diagnostics, not estimates of biological inter-animal variability.

## Cumulative top-k output failure

One million baseline walks were used to estimate the union of successful paths visiting any of the top-k neurons. The top neuron produced a {100*cumulative.iloc[0]['cumulative_relative_drop']:.2f}% relative loss; the top 10 produced {100*cumulative.loc[cumulative['top_k_neurons'].eq(10), 'cumulative_relative_drop'].iloc[0]:.2f}%; and the top 100 produced {100*cumulative.loc[cumulative['top_k_neurons'].eq(100), 'cumulative_relative_drop'].iloc[0]:.2f}%. The independence curve is a descriptive benchmark; departures reflect path co-occurrence among ranked neurons.

## Matched-target balance

Matching was exact on coarse compartment. Across 3,400 real--matched target pairs, the maximum absolute mean standardized difference was {balance['absolute_mean_standardized_difference'].max():.3f}. Residual imbalance is shown explicitly and is a limitation of the matched ensemble rather than hidden by a binary balance declaration.
"""
    (REPORT_DIR / "submission_robustness.md").write_text(text)


def main() -> None:
    for directory in [TABLE_DIR, FIG_DIR, REPORT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    print("Loading graph and audited target set...")
    graph = load_graph()
    targets = target_definitions(graph)["audited17_finalpush_transport"]["transport_ids"]
    graph = graph_with_targets(graph, targets)
    print("Running graph-uncertainty screens...")
    uncertainty, candidates = graph_uncertainty_analysis(graph)
    print("Running cumulative top-k output-failure analysis...")
    cumulative = cumulative_topk_analysis(graph)
    print("Creating matched-target balance diagnostics...")
    balance = target_match_balance_analysis()
    write_report(uncertainty, candidates, cumulative, balance)
    print("Submission robustness complete.")


if __name__ == "__main__":
    main()
