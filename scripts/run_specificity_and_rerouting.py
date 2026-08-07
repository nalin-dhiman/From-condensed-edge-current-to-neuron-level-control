#!/usr/bin/env python3
"""Target-specificity and silencing-model tests for neuron attribution.

This extension addresses two questions that hub matching alone cannot answer:

1. Are the strongest neuron effects unusually specific to the descending-neuron
   target set, compared with spatially and structurally matched random targets?
2. Do the candidate rankings survive changes in the modeled intervention, from
   partial output failure to instantaneous structural avoidance/rerouting?

The script consumes the exhaustive primary screen produced by
``run_neuron_attribution.py`` and writes additional result tables, figures,
and a critical audit into ``results``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from run_candidate_analysis import build_removed_transition, load_graph  # noqa: E402
from run_neuron_attribution import (  # noqa: E402
    make_row_walk_csr,
    simulate_successful_path_visits,
    graph_with_targets,
    hit_probability_from_sources,
)
from run_target_set_audit import target_definitions  # noqa: E402


STUDY = SCRIPT_DIR.parent
RESULTS_DIR = STUDY / "results"
TABLE_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"
REPORT_DIR = RESULTS_DIR / "audits"
PRIMARY_PATH = TABLE_DIR / "exhaustive_all_neuron_ablation_primary.parquet"


@njit(cache=True)
def simulate_partial_output_failure(
    indptr: np.ndarray,
    indices: np.ndarray,
    cdf: np.ndarray,
    target_mask: np.ndarray,
    failure_probabilities: np.ndarray,
    horizon: int,
    n_walks: int,
    seed: int,
) -> tuple[int, np.ndarray]:
    """Accumulate loss probabilities for partial output failure at every node.

    For a successful baseline trajectory visiting neuron i exactly k times,
    independent per-visit output failure f destroys that trajectory with
    probability 1-(1-f)^k.  At f=1 this reduces to the all-output-block estimand.
    """
    np.random.seed(seed)
    n = len(target_mask)
    contributions = np.zeros((len(failure_probabilities), n), dtype=np.float64)
    path = np.empty(horizon + 1, dtype=np.int32)
    successful = 0

    for _ in range(n_walks):
        current = np.random.randint(0, n)
        path[0] = current
        path_len = 1
        hit = target_mask[current]
        if not hit:
            for _step in range(1, horizon + 1):
                start = indptr[current]
                end = indptr[current + 1]
                if end <= start:
                    break
                r = np.random.random()
                lo = start
                hi = end - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if r <= cdf[mid]:
                        hi = mid
                    else:
                        lo = mid + 1
                current = int(indices[lo])
                path[path_len] = current
                path_len += 1
                if target_mask[current]:
                    hit = True
                    break
        if not hit:
            continue

        successful += 1
        for pos in range(path_len):
            node = int(path[pos])
            if target_mask[node]:
                continue
            first = True
            for earlier in range(pos):
                if path[earlier] == node:
                    first = False
                    break
            if not first:
                continue
            visits = 0
            for later in range(pos, path_len):
                if path[later] == node:
                    visits += 1
            for f_idx in range(len(failure_probabilities)):
                f = failure_probabilities[f_idx]
                contributions[f_idx, node] += 1.0 - (1.0 - f) ** visits

    return successful, contributions


def _standardized_match_features(graph) -> tuple[np.ndarray, list[str]]:
    columns = ["in_degree", "out_degree", "in_strength", "out_strength", "x", "y", "z"]
    frame = graph.meta[columns].astype(float).copy()
    for col in columns[:4]:
        frame[col] = np.log1p(frame[col].clip(lower=0))
    values = frame.to_numpy(dtype=float)
    med = np.nanmedian(values, axis=0)
    bad = ~np.isfinite(values)
    values[bad] = np.take(med, np.where(bad)[1])
    scale = np.nanstd(values, axis=0)
    scale[~np.isfinite(scale) | (scale == 0)] = 1.0
    return (values - np.nanmean(values, axis=0)) / scale, columns


def sample_matched_target_sets(
    graph,
    real_target_idx: np.ndarray,
    excluded_body_ids: set[int],
    n_sets: int,
    neighborhood: int,
    seed: int,
) -> tuple[list[np.ndarray], pd.DataFrame]:
    """Sample non-overlapping target sets matched to each real target.

    Matching is exact on coarse compartment and local on log degree/strength
    plus standardized soma coordinates.  Sampling within a nearest-neighbor
    neighborhood provides multiple plausible matched sets without pretending
    that any one match is uniquely correct.
    """
    rng = np.random.default_rng(seed)
    n = len(graph.idx_to_body)
    features, feature_names = _standardized_match_features(graph)
    compartments = graph.meta["compartment"].fillna("").astype(str).replace("", "unknown").to_numpy()
    real_mask = np.zeros(n, dtype=bool)
    real_mask[real_target_idx] = True
    excluded_idx = {
        graph.body_to_idx[int(body)] for body in excluded_body_ids if int(body) in graph.body_to_idx
    }

    sets: list[np.ndarray] = []
    pair_rows: list[dict[str, object]] = []
    for set_id in range(n_sets):
        unavailable = real_mask.copy()
        for idx in excluded_idx:
            unavailable[idx] = True
        chosen: list[int] = []
        # Match rare compartments first so later choices cannot exhaust them.
        order = sorted(real_target_idx.tolist(), key=lambda i: int(np.sum(compartments == compartments[i])))
        for target_idx in order:
            pool = np.flatnonzero((compartments == compartments[target_idx]) & (~unavailable))
            if len(pool) == 0:
                pool = np.flatnonzero(~unavailable)
            diff = features[pool] - features[target_idx]
            distance = np.sqrt(np.sum(diff * diff, axis=1))
            k = min(neighborhood, len(pool))
            nearest_local = np.argpartition(distance, k - 1)[:k] if k < len(pool) else np.arange(len(pool))
            nearest_distance = distance[nearest_local]
            temperature = float(np.median(nearest_distance[nearest_distance > 0])) if np.any(nearest_distance > 0) else 1.0
            weights = np.exp(-nearest_distance / max(temperature, 1e-9))
            weights = weights / weights.sum()
            selected_local = int(rng.choice(nearest_local, p=weights))
            selected = int(pool[selected_local])
            chosen.append(selected)
            unavailable[selected] = True
            row = {
                "random_target_set": set_id,
                "real_target_bodyId": int(graph.idx_to_body[target_idx]),
                "matched_target_bodyId": int(graph.idx_to_body[selected]),
                "real_compartment": compartments[target_idx],
                "matched_compartment": compartments[selected],
                "match_distance": float(distance[selected_local]),
            }
            for j, name in enumerate(feature_names):
                row[f"standardized_difference_{name}"] = float(features[selected, j] - features[target_idx, j])
            pair_rows.append(row)
        sets.append(np.asarray(chosen, dtype=np.int64))
    return sets, pd.DataFrame(pair_rows)


def random_target_specificity(
    graph,
    target_sets: list[np.ndarray],
    selected: pd.DataFrame,
    horizon: int,
    walks_per_set: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    indptr, indices, cdf = make_row_walk_csr(graph)
    n = len(graph.idx_to_body)
    no_types = np.full(n, -1, dtype=np.int32)
    horizons = np.asarray([horizon], dtype=np.int64)
    all_sources = np.arange(n, dtype=np.int32)
    candidate_indices = np.asarray([graph.body_to_idx[int(x)] for x in selected["bodyId"]], dtype=np.int64)
    candidate_rows: list[dict[str, object]] = []
    top_rows: list[dict[str, object]] = []
    set_rows: list[dict[str, object]] = []

    for set_id, target_idx in enumerate(target_sets):
        target_mask = np.zeros(n, dtype=np.bool_)
        target_mask[target_idx] = True
        hits, node_counts, _ = simulate_successful_path_visits(
            indptr,
            indices,
            cdf,
            target_mask,
            all_sources,
            True,
            no_types,
            0,
            horizons,
            walks_per_set,
            seed + set_id,
        )
        total_hits = int(hits[0])
        effect = np.divide(
            node_counts[0], total_hits, out=np.zeros(n, dtype=float), where=total_hits > 0
        )
        eligible = (~target_mask) & (graph.out_strength > 0)
        eligible_idx = np.flatnonzero(eligible)
        order = eligible_idx[np.argsort(-effect[eligible_idx], kind="stable")]
        rank = np.full(n, np.nan)
        rank[order] = np.arange(1, len(order) + 1)
        set_rows.append(
            {
                "random_target_set": set_id,
                "target_count": len(target_idx),
                "walks": walks_per_set,
                "successful_walks": total_hits,
                "hit_probability_mc": total_hits / walks_per_set,
                "target_bodyIds": ";".join(map(str, graph.idx_to_body[target_idx].astype(np.uint64))),
            }
        )
        for (_, cand), idx in zip(selected.iterrows(), candidate_indices):
            candidate_rows.append(
                {
                    "random_target_set": set_id,
                    "bodyId": int(cand.bodyId),
                    "cell_type": cand.cell_type,
                    "actual_dn_target_rank": int(cand.ablation_rank),
                    "actual_dn_target_effect": float(cand.relative_drop_all_outgoing_mc),
                    "random_target_rank": float(rank[idx]),
                    "random_target_effect": float(effect[idx]),
                    "successful_walks": total_hits,
                }
            )
        for idx in order[:20]:
            top_rows.append(
                {
                    "random_target_set": set_id,
                    "random_target_rank": int(rank[idx]),
                    "bodyId": int(graph.idx_to_body[idx]),
                    "cell_type": graph.meta.iloc[idx]["cell_type"],
                    "relative_drop": float(effect[idx]),
                }
            )
    return pd.DataFrame(candidate_rows), pd.DataFrame(top_rows), pd.DataFrame(set_rows)


def summarize_random_targets(candidate_results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (body, cell_type), group in candidate_results.groupby(["bodyId", "cell_type"], dropna=False):
        actual = float(group["actual_dn_target_effect"].iloc[0])
        random_effect = group["random_target_effect"].to_numpy(dtype=float)
        rows.append(
            {
                "bodyId": int(body),
                "cell_type": cell_type,
                "actual_dn_target_rank": int(group["actual_dn_target_rank"].iloc[0]),
                "actual_dn_target_effect": actual,
                "random_target_sets": len(group),
                "random_effect_median": float(np.median(random_effect)),
                "random_effect_q05": float(np.quantile(random_effect, 0.05)),
                "random_effect_q95": float(np.quantile(random_effect, 0.95)),
                "random_effect_max": float(np.max(random_effect)),
                "empirical_p_random_effect_ge_actual": float((1 + np.sum(random_effect >= actual)) / (1 + len(group))),
                "actual_effect_percentile_vs_random": float(100 * (np.sum(random_effect < actual) + 0.5 * np.sum(random_effect == actual)) / len(group)),
                "random_rank_median": float(np.nanmedian(group["random_target_rank"])),
                "random_rank_q05": float(np.nanquantile(group["random_target_rank"], 0.05)),
                "random_rank_q95": float(np.nanquantile(group["random_target_rank"], 0.95)),
            }
        )
    out = pd.DataFrame(rows).sort_values("actual_dn_target_rank").reset_index(drop=True)
    # Benjamini-Hochberg correction across the prespecified evaluated candidate
    # panel.  These remain matched-null ensemble statistics, not animal-level
    # inferential p-values.
    p = out["empirical_p_random_effect_ge_actual"].to_numpy(dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty_like(ranked)
    q[order] = np.minimum(ranked, 1.0)
    out["bh_q_random_effect_ge_actual"] = q
    out["target_enrichment_ratio_vs_random_median"] = np.divide(
        out["actual_dn_target_effect"],
        out["random_effect_median"],
        out=np.full(len(out), np.nan),
        where=out["random_effect_median"].to_numpy() > 0,
    )
    return out


def integrate_specificity_and_avoidance(
    random_summary: pd.DataFrame,
    avoidance: pd.DataFrame,
) -> pd.DataFrame:
    out = random_summary.merge(
        avoidance[
            [
                "bodyId",
                "structural_avoidance_relative_drop",
                "structural_avoidance_rank_among_evaluated",
                "avoidance_to_output_block_effect_ratio",
            ]
        ],
        on="bodyId",
        how="inner",
    )
    enriched = out["bh_q_random_effect_ge_actual"].le(0.05)
    persists = out["structural_avoidance_relative_drop"].gt(0)
    out["dn_target_enriched_bh05"] = enriched
    out["positive_effect_under_rerouting"] = persists
    out["integrated_class"] = "general_or_nonspecific_output_block_vulnerability"
    out.loc[~enriched & persists, "integrated_class"] = "nonspecific_but_persists_under_rerouting"
    out.loc[enriched & ~persists, "integrated_class"] = "dn_enriched_output_block_only"
    out.loc[enriched & persists, "integrated_class"] = "dn_enriched_and_persists_under_rerouting"
    return out.sort_values("actual_dn_target_rank")


def partial_failure_analysis(
    graph,
    target_idx: np.ndarray,
    probabilities: np.ndarray,
    horizon: int,
    replicates: int,
    walks_per_replicate: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    indptr, indices, cdf = make_row_walk_csr(graph)
    target_mask = np.zeros(len(graph.idx_to_body), dtype=np.bool_)
    target_mask[target_idx] = True
    rep_hits = np.zeros(replicates, dtype=np.int64)
    rep_contrib = np.zeros((replicates, len(probabilities), len(graph.idx_to_body)), dtype=float)
    for rep in range(replicates):
        hits, contrib = simulate_partial_output_failure(
            indptr,
            indices,
            cdf,
            target_mask,
            probabilities,
            horizon,
            walks_per_replicate,
            seed + rep,
        )
        rep_hits[rep] = hits
        rep_contrib[rep] = contrib

    total_hits = int(rep_hits.sum())
    frames: list[pd.DataFrame] = []
    eligible = (~target_mask) & (graph.out_strength > 0)
    for f_idx, probability in enumerate(probabilities):
        effect = rep_contrib[:, f_idx].sum(axis=0) / total_hits
        rep_effect = np.divide(
            rep_contrib[:, f_idx],
            rep_hits[:, None],
            out=np.zeros_like(rep_contrib[:, f_idx]),
            where=rep_hits[:, None] > 0,
        )
        order_idx = np.flatnonzero(eligible)
        order = order_idx[np.argsort(-effect[order_idx], kind="stable")]
        rank = np.full(len(effect), np.nan)
        rank[order] = np.arange(1, len(order) + 1)
        frame = graph.meta[["bodyId", "cell_type", "instance", "compartment", "out_degree", "out_strength"]].copy()
        frame.insert(0, "failure_probability", float(probability))
        frame["successful_walks"] = total_hits
        frame["relative_drop_partial_output_failure"] = effect
        frame["replicate_mean"] = rep_effect.mean(axis=0)
        frame["replicate_sd"] = rep_effect.std(axis=0, ddof=1) if replicates > 1 else 0.0
        frame["partial_failure_rank"] = rank
        frame["is_target"] = target_mask
        frames.append(frame)
    audit = {"successful_walks": total_hits, "total_walks": replicates * walks_per_replicate}
    return pd.concat(frames, ignore_index=True), audit


def structural_avoidance_analysis(
    graph,
    target_idx: np.ndarray,
    selected: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    graph_t = graph_with_targets(graph, graph.idx_to_body[target_idx])
    sources = np.arange(len(graph.idx_to_body), dtype=np.int32)
    baseline = hit_probability_from_sources(graph_t.transition, target_idx, horizon, sources)
    rows: list[dict[str, object]] = []
    for _, cand in selected.iterrows():
        idx = graph.body_to_idx[int(cand.bodyId)]
        incident = np.flatnonzero((graph.pre_idx == idx) | (graph.post_idx == idx))
        transition = build_removed_transition(graph_t, incident)
        after = hit_probability_from_sources(transition, target_idx, horizon, sources)
        rows.append(
            {
                "bodyId": int(cand.bodyId),
                "cell_type": cand.cell_type,
                "actual_dn_target_rank": int(cand.ablation_rank),
                "output_block_effect_mc": float(cand.relative_drop_all_outgoing_mc),
                "removed_incident_edges": len(incident),
                "baseline_hit_probability_exact": baseline,
                "avoidance_hit_probability_exact": after,
                "structural_avoidance_relative_drop": (baseline - after) / baseline,
            }
        )
    out = pd.DataFrame(rows)
    out["structural_avoidance_rank_among_evaluated"] = out["structural_avoidance_relative_drop"].rank(method="first", ascending=False)
    out["avoidance_to_output_block_effect_ratio"] = np.divide(
        out["structural_avoidance_relative_drop"],
        out["output_block_effect_mc"],
        out=np.full(len(out), np.nan),
        where=out["output_block_effect_mc"].to_numpy() != 0,
    )
    return out.sort_values("actual_dn_target_rank")


def make_figures(
    random_candidates: pd.DataFrame,
    random_summary: pd.DataFrame,
    partial: pd.DataFrame,
    avoidance: pd.DataFrame,
    selected: pd.DataFrame,
    integrated: pd.DataFrame,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    top = random_summary.head(10)
    data = [random_candidates[random_candidates.bodyId.eq(body)]["random_target_effect"].to_numpy() for body in top.bodyId]
    labels = [f"{int(r.bodyId)} {r.cell_type}" for _, r in top.iterrows()]
    fig, ax = plt.subplots(figsize=(10.4, 6.2))
    positions = np.arange(1, len(top) + 1)
    ax.boxplot(data, positions=positions, vert=False, showfliers=False, widths=0.6)
    ax.scatter(top["actual_dn_target_effect"], positions, color="#CC3311", s=38, zorder=3, label="Observed DN targets")
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Relative output-block effect")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(rect=(0, 0, 0.80, 1))
    fig.savefig(FIG_DIR / "matched_random_target_specificity.png", dpi=300)
    fig.savefig(FIG_DIR / "matched_random_target_specificity.pdf")
    plt.close(fig)

    top_ids = selected.head(10)["bodyId"].astype(int).tolist()
    fig, ax = plt.subplots(figsize=(10.4, 6.0))
    for body in top_ids:
        g = partial[partial.bodyId.astype(int).eq(body)].sort_values("failure_probability")
        cell = str(g.cell_type.iloc[0])
        lw = 2.6 if body == 10051 else 1.2
        alpha = 1.0 if body == 10051 else 0.7
        ax.plot(g.failure_probability, g.relative_drop_partial_output_failure, marker="o", lw=lw, alpha=alpha, label=f"{body} {cell}")
    ax.set_xlabel("Per-visit output-failure probability")
    ax.set_ylabel("Relative target-access reduction")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 0.80, 1))
    fig.savefig(FIG_DIR / "partial_output_failure_sensitivity.png", dpi=300)
    fig.savefig(FIG_DIR / "partial_output_failure_sensitivity.pdf")
    plt.close(fig)

    plot = avoidance.head(15).sort_values("output_block_effect_mc")
    labels = [f"{int(r.bodyId)} {r.cell_type}" for _, r in plot.iterrows()]
    y = np.arange(len(plot))
    fig, ax = plt.subplots(figsize=(10.4, 6.5))
    ax.hlines(y, plot.structural_avoidance_relative_drop, plot.output_block_effect_mc, color="#BBBBBB", lw=1.3)
    ax.scatter(plot.output_block_effect_mc, y, color="#0077BB", label="Output block/no rerouting", zorder=3)
    ax.scatter(plot.structural_avoidance_relative_drop, y, color="#EE7733", label="Node avoidance/rerouting", zorder=3)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Relative target-access reduction")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(rect=(0, 0, 0.80, 1))
    fig.savefig(FIG_DIR / "alternative_silencing_model_comparison.png", dpi=300)
    fig.savefig(FIG_DIR / "alternative_silencing_model_comparison.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.2, 6.4))
    enriched = integrated["dn_target_enriched_bh05"]
    ax.scatter(
        integrated.loc[~enriched, "target_enrichment_ratio_vs_random_median"],
        integrated.loc[~enriched, "structural_avoidance_relative_drop"],
        s=35 + 700 * integrated.loc[~enriched, "actual_dn_target_effect"],
        color="#999999", alpha=0.75, label="Not DN-enriched after BH correction",
    )
    ax.scatter(
        integrated.loc[enriched, "target_enrichment_ratio_vs_random_median"],
        integrated.loc[enriched, "structural_avoidance_relative_drop"],
        s=35 + 700 * integrated.loc[enriched, "actual_dn_target_effect"],
        color="#009988", alpha=0.9, label="DN-enriched (BH q≤0.05)",
    )
    ax.axvline(1.0, color="black", ls="--", lw=0.9)
    ax.axhline(0.0, color="black", ls="--", lw=0.9)
    for _, row in integrated.iterrows():
        if row.dn_target_enriched_bh05 or int(row.bodyId) in {10051, 10387}:
            ax.annotate(
                f"{row.cell_type}\n{int(row.bodyId)}",
                (row.target_enrichment_ratio_vs_random_median, row.structural_avoidance_relative_drop),
                xytext=(4, 4), textcoords="offset points", fontsize=7,
            )
    ax.set_xlabel("DN-target effect / matched-random-target median")
    ax.set_ylabel("Effect under structural avoidance/rerouting")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8)
    ax.grid(alpha=0.22)
    fig.tight_layout(rect=(0, 0, 0.76, 1))
    fig.savefig(FIG_DIR / "integrated_target_specificity_and_rerouting.png", dpi=300)
    fig.savefig(FIG_DIR / "integrated_target_specificity_and_rerouting.pdf")
    plt.close(fig)


def write_report(
    args: argparse.Namespace,
    pair_audit: pd.DataFrame,
    set_summary: pd.DataFrame,
    random_summary: pd.DataFrame,
    partial: pd.DataFrame,
    partial_audit: dict[str, float],
    avoidance: pd.DataFrame,
    integrated: pd.DataFrame,
) -> None:
    li_random = random_summary[random_summary.bodyId.eq(10051)].iloc[0]
    li_partial = partial[partial.bodyId.eq(10051)].sort_values("failure_probability")
    li_avoid = avoidance[avoidance.bodyId.eq(10051)].iloc[0]
    match_cols = [c for c in pair_audit.columns if c.startswith("standardized_difference_")]
    max_abs_smd = float(pair_audit[match_cols].mean().abs().max())
    top_cols = [
        "bodyId", "cell_type", "actual_dn_target_rank", "actual_dn_target_effect",
        "random_effect_median", "random_effect_q95", "empirical_p_random_effect_ge_actual",
        "bh_q_random_effect_ge_actual", "actual_effect_percentile_vs_random", "random_rank_median",
    ]
    avoid_cols = [
        "bodyId", "cell_type", "actual_dn_target_rank", "output_block_effect_mc",
        "structural_avoidance_relative_drop", "avoidance_to_output_block_effect_ratio",
        "structural_avoidance_rank_among_evaluated",
    ]
    verdict = (
        "Li39 is unusually associated with the audited DN targets relative to the matched random-target ensemble."
        if li_random.empirical_p_random_effect_ge_actual <= 0.05
        else "Li39 does not pass the prespecified matched-random-target specificity threshold; it should be described as a general transport hub rather than a DN-specific control point."
    )
    lines = [
        "# Target specificity and intervention-sensitivity audit",
        "",
        "## Matched random-target test",
        "",
        f"The audited 17-neuron target set was compared with {args.random_target_sets} random target sets. Each random target was matched exactly on coarse compartment and locally on log in/out degree, log in/out strength, and standardized x/y/z coordinates. The top discovery candidates and the real targets were excluded from the random-target pool.",
        f"Each target set used {args.random_target_walks:,} uniform-source walks at H={args.horizon}. Successful walks ranged from {int(set_summary.successful_walks.min()):,} to {int(set_summary.successful_walks.max()):,}. The largest absolute mean standardized feature difference across matched pairs was {max_abs_smd:.3f}.",
        "",
        f"Li39 actual DN-target effect: {100*li_random.actual_dn_target_effect:.2f}%; matched-random median {100*li_random.random_effect_median:.2f}% and 95th percentile {100*li_random.random_effect_q95:.2f}%. Empirical random-target exceedance probability: {li_random.empirical_p_random_effect_ge_actual:.4f}; observed-effect percentile: {li_random.actual_effect_percentile_vs_random:.1f}.",
        "",
        verdict,
        "",
        random_summary.head(15)[top_cols].to_markdown(index=False),
        "",
        "## Graded output-failure test",
        "",
        f"Every eligible neuron was evaluated at output-failure probabilities {', '.join(f'{x:.2f}' for x in sorted(partial.failure_probability.unique()))} using {args.partial_replicates} replicates of {args.partial_walks_per_replicate:,} walks. The run contained {int(partial_audit['successful_walks']):,} successful baseline trajectories.",
        f"Li39 effects across increasing failure probabilities were: " + ", ".join(f"f={r.failure_probability:.2f}: {100*r.relative_drop_partial_output_failure:.2f}% (rank {int(r.partial_failure_rank)})" for _, r in li_partial.iterrows()) + ".",
        "",
        "## Structural avoidance/rerouting test",
        "",
        "The structural-avoidance counterfactual removes the candidate and all incident edges, then immediately renormalizes the remaining outputs of its presynaptic partners. This is an adaptive rerouting limit, not the same biological intervention as blocking a neuron's output while leaving its inputs intact.",
        f"For Li39, the modeled reduction changes from {100*li_avoid.output_block_effect_mc:.2f}% under output block/no rerouting to {100*li_avoid.structural_avoidance_relative_drop:.2f}% under instantaneous avoidance/rerouting.",
        "",
        avoidance.head(15)[avoid_cols].to_markdown(index=False),
        "",
        "## Integrated interpretation for candidate selection",
        "",
        "Candidate-level matched-null exceedance values were corrected across the evaluated panel using Benjamini-Hochberg. A robust DN-associated candidate must be enriched relative to matched targets and retain a positive effect under the adaptive rerouting counterfactual; raw output-block rank alone is insufficient.",
        "",
        integrated[
            [
                "bodyId", "cell_type", "actual_dn_target_rank",
                "target_enrichment_ratio_vs_random_median",
                "bh_q_random_effect_ge_actual",
                "structural_avoidance_relative_drop", "integrated_class",
            ]
        ].head(20).to_markdown(index=False),
        "",
        "## Critical interpretation",
        "",
        "- Target specificity and intervention sensitivity are separate claims. Passing the random-target test does not make one silencing convention biologically literal.",
        "- Output block is closer to acute synaptic-output failure; structural avoidance assumes immediate reallocation of transition probability and therefore brackets an adaptive routing limit.",
        "- Random-target empirical probabilities describe the sampled matched-target ensemble; they are not animal-level p-values.",
        "- The analysis remains a single reconstructed connectome and does not include experimental GAL4 perturbation data.",
    ]
    (REPORT_DIR / "specificity_and_silencing_tests.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-target-sets", type=int, default=200)
    parser.add_argument("--random-target-walks", type=int, default=100_000)
    # A deliberately tight neighborhood is required because descending-neuron
    # targets occupy an unusual spatial/structural sector of this graph.  A
    # broad pool produced unacceptable covariate imbalance in the audit.
    parser.add_argument("--target-match-neighborhood", type=int, default=3)
    parser.add_argument("--partial-replicates", type=int, default=4)
    parser.add_argument("--partial-walks-per-replicate", type=int, default=250_000)
    parser.add_argument("--failure-probabilities", nargs="+", type=float, default=[0.25, 0.50, 0.75, 1.0])
    parser.add_argument("--structural-candidates", type=int, default=25)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260808)
    args = parser.parse_args()
    if any(x <= 0 or x > 1 for x in args.failure_probabilities):
        raise ValueError("Failure probabilities must lie in (0, 1].")
    if not PRIMARY_PATH.exists():
        raise FileNotFoundError(f"Run the exhaustive analysis first: missing {PRIMARY_PATH}")

    for directory in [TABLE_DIR, FIG_DIR, REPORT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    graph = load_graph()
    definitions = target_definitions(graph)
    target_bodies = definitions["audited17_finalpush_transport"]["transport_ids"]
    graph_t = graph_with_targets(graph, target_bodies)
    primary = pd.read_parquet(PRIMARY_PATH)
    selected = primary[(~primary.is_target) & primary.ablation_rank.notna()].nsmallest(args.structural_candidates, "ablation_rank").copy()
    nod1 = primary[primary.bodyId.eq(10915)]
    if len(nod1) and not selected.bodyId.eq(10915).any():
        selected = pd.concat([selected, nod1], ignore_index=True)
    excluded = set(selected.bodyId.astype(int))

    target_sets, pair_audit = sample_matched_target_sets(
        graph, graph_t.target_idx, excluded, args.random_target_sets,
        args.target_match_neighborhood, args.seed,
    )
    random_candidates, random_top20, random_sets = random_target_specificity(
        graph, target_sets, selected, args.horizon, args.random_target_walks, args.seed + 100_000,
    )
    random_summary = summarize_random_targets(random_candidates)

    probabilities = np.asarray(sorted(set(args.failure_probabilities)), dtype=np.float64)
    partial, partial_audit = partial_failure_analysis(
        graph, graph_t.target_idx, probabilities, args.horizon,
        args.partial_replicates, args.partial_walks_per_replicate, args.seed + 200_000,
    )
    avoidance = structural_avoidance_analysis(graph, graph_t.target_idx, selected, args.horizon)
    integrated = integrate_specificity_and_avoidance(random_summary, avoidance)

    f_one = partial[np.isclose(partial.failure_probability, 1.0)][["bodyId", "relative_drop_partial_output_failure"]]
    validation = primary[["bodyId", "relative_drop_all_outgoing_mc"]].merge(f_one, on="bodyId")
    partial_audit["f1_vs_primary_pearson"] = float(validation[["relative_drop_all_outgoing_mc", "relative_drop_partial_output_failure"]].corr().iloc[0, 1])
    partial_audit["f1_vs_primary_mae"] = float((validation.relative_drop_all_outgoing_mc - validation.relative_drop_partial_output_failure).abs().mean())

    pair_audit.to_csv(TABLE_DIR / "matched_random_target_pairs.csv.gz", index=False, compression="gzip")
    random_sets.to_csv(TABLE_DIR / "matched_random_target_set_baselines.csv", index=False)
    random_candidates.to_csv(TABLE_DIR / "matched_random_target_candidate_results.csv.gz", index=False, compression="gzip")
    random_top20.to_csv(TABLE_DIR / "matched_random_target_top20.csv.gz", index=False, compression="gzip")
    random_summary.to_csv(TABLE_DIR / "matched_random_target_specificity_summary.csv", index=False)
    partial.to_csv(TABLE_DIR / "partial_output_failure_all_neurons.csv.gz", index=False, compression="gzip")
    pd.DataFrame([partial_audit]).to_csv(TABLE_DIR / "partial_output_failure_validation.csv", index=False)
    avoidance.to_csv(TABLE_DIR / "structural_avoidance_sensitivity.csv", index=False)
    integrated.to_csv(TABLE_DIR / "integrated_candidate_evidence.csv", index=False)

    make_figures(random_candidates, random_summary, partial, avoidance, selected, integrated)
    write_report(args, pair_audit, random_sets, random_summary, partial, partial_audit, avoidance, integrated)
    print(f"Done. Specificity tests written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
