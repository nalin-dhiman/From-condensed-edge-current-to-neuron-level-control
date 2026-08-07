#!/usr/bin/env python3
"""Integrity and numerical smoke tests for the public computational release."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from run_candidate_analysis import load_graph  # noqa: E402
from run_neuron_attribution import (  # noqa: E402
    graph_with_targets,
    hit_probability_from_sources,
    source_definitions,
)
from run_target_set_audit import target_definitions  # noqa: E402


def close(actual: float, expected: float, tolerance: float, label: str) -> None:
    if not np.isfinite(actual) or abs(actual - expected) > tolerance:
        raise AssertionError(
            f"{label}: observed {actual!r}, expected {expected!r} ± {tolerance}"
        )


def check_graph() -> None:
    graph = load_graph()
    assert len(graph.idx_to_body) == 46_463
    assert len(graph.edges) == 6_099_492
    assert list(graph.edges.columns) == ["pre", "post", "s_ij"]
    close(float(graph.weights.sum()), 23_753_506.0, 1e-6, "total synapse weight")

    definitions = target_definitions(graph)
    target17 = definitions["audited17_finalpush_transport"]["transport_ids"]
    target11 = definitions["strict11_v2_7_final_inclusion"]["transport_ids"]
    assert len(target17) == 17
    assert len(target11) == 11

    sources = source_definitions(graph)
    assert len(sources["uniform_all_nodes"]) == 46_463
    assert len(sources["optic_input_proxy_R1toR8_L1toL5"]) == 701

    graph17 = graph_with_targets(graph, target17)
    baseline = hit_probability_from_sources(
        graph17.transition,
        graph17.target_idx,
        horizon=50,
        sources=sources["uniform_all_nodes"],
    )
    close(baseline, 0.0445898234, 2e-10, "primary exact hit probability")


def check_archived_results() -> None:
    tables = ROOT / "results" / "tables"

    primary = pd.read_parquet(
        tables / "exhaustive_all_neuron_ablation_primary.parquet"
    )
    robustness = pd.read_parquet(
        tables / "all_neuron_ablation_robustness.parquet"
    )
    assert len(robustness) == 557_556
    assert robustness["bodyId"].nunique() == 46_463
    assert set(robustness["horizon"].unique()) == {20, 50, 100}
    li39 = primary.loc[primary["bodyId"].eq(10051)].iloc[0]
    assert int(li39["ablation_rank"]) == 1
    close(
        float(li39["relative_drop_all_outgoing_mc"]),
        0.0929795517,
        2e-10,
        "Li39 output-block effect",
    )

    specificity = pd.read_csv(
        tables / "matched_random_target_specificity_summary.csv"
    )
    li39_specificity = specificity.loc[specificity["bodyId"].eq(10051)].iloc[0]
    close(
        float(li39_specificity["bh_q_random_effect_ge_actual"]),
        0.911352,
        2e-6,
        "Li39 matched-target BH value",
    )

    integrated = pd.read_csv(tables / "integrated_candidate_evidence.csv")
    retained = integrated.loc[
        integrated["dn_target_enriched_bh05"].astype(bool)
        & integrated["structural_avoidance_relative_drop"].gt(0),
        "cell_type",
    ]
    expected = {"LT1c", "LC31b", "LT1b", "LT60", "LPT52"}
    assert expected.issubset(set(retained))

    graph_ranks = pd.read_csv(tables / "graph_uncertainty_featured_candidates.csv")
    assert int(graph_ranks.loc[graph_ranks["cell_type"].eq("LPT52"), "rank"].max()) == 8477

    cumulative = pd.read_csv(
        tables / "cumulative_topk_neuron_output_failure.csv"
    ).set_index("top_k_neurons")
    close(
        float(cumulative.loc[10, "cumulative_relative_drop"]),
        0.3826558023,
        2e-10,
        "top-10 cumulative effect",
    )
    close(
        float(cumulative.loc[100, "cumulative_relative_drop"]),
        0.7996284026,
        2e-10,
        "top-100 cumulative effect",
    )


def check_public_release_hygiene() -> None:
    forbidden_names = {
        "main_manuscript.tex",
        "main_manuscript.pdf",
        "supplementary_material.tex",
        "supplementary_material.pdf",
        "manuscript_draft.md",
    }
    tracked_candidates = [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]
    present_forbidden = sorted(p.name for p in tracked_candidates if p.name in forbidden_names)
    assert not present_forbidden, f"draft/submission files found: {present_forbidden}"

    too_large = [(p.relative_to(ROOT), p.stat().st_size) for p in tracked_candidates if p.stat().st_size >= 100_000_000]
    assert not too_large, f"files at or above 100 MB: {too_large}"

    token_patterns = [
        re.compile(rb"ghp_[A-Za-z0-9]{30,}"),
        re.compile(rb"github_pat_[A-Za-z0-9_]{30,}"),
        re.compile(rb"sk-[A-Za-z0-9]{20,}"),
        re.compile(rb"AKIA[0-9A-Z]{16}"),
    ]
    text_suffixes = {".py", ".md", ".txt", ".csv", ".yaml", ".yml", ".cff", ".json"}
    leaked = []
    for path in tracked_candidates:
        if path.suffix.lower() not in text_suffixes or path.stat().st_size > 20_000_000:
            continue
        content = path.read_bytes()
        if any(pattern.search(content) for pattern in token_patterns):
            leaked.append(str(path.relative_to(ROOT)))
    assert not leaked, f"possible credentials found: {leaked}"


def main() -> None:
    check_graph()
    print("[ok] canonical graph, targets, sources, and exact baseline")
    check_archived_results()
    print("[ok] archived numerical results")
    check_public_release_hygiene()
    print("[ok] release hygiene and GitHub file-size boundary")
    print("All release checks passed.")


if __name__ == "__main__":
    main()
