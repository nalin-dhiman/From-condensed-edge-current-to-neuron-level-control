#!/usr/bin/env python3
"""Audit target-set provenance and sensitivity for the follow-up candidate study."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from run_candidate_analysis import (  # noqa: E402
    ROOT,
    STUDY,
    FIG_DIR,
    TABLE_DIR,
    TARGET_PATH,
    build_removed_transition,
    finite_hit_probability,
    load_graph,
    pagerank_to_targets,
    top_flux_edges,
    aggregate_neurons,
)


RAW27_PATH = ROOT / "data/annotations/DN_identification_audit.csv"
STRICT11_PATH = ROOT / "data/annotations/DN_validated_list.csv"


def load_body_ids(path: Path, final_only: bool = False) -> np.ndarray:
    frame = pd.read_csv(path)
    if final_only:
        frame = frame[frame["final_inclusion"].astype(bool)]
    return frame["bodyId"].astype(np.uint64).to_numpy()


def target_definitions(graph) -> dict[str, dict[str, object]]:
    node_ids = set(map(int, graph.idx_to_body))
    audited17 = load_body_ids(TARGET_PATH)
    raw27 = load_body_ids(RAW27_PATH)
    strict11 = load_body_ids(STRICT11_PATH, final_only=True)

    definitions = {
        "audited17_finalpush_transport": {
            "source": str(TARGET_PATH.relative_to(ROOT)),
            "candidate_ids": audited17,
            "transport_ids": np.array([x for x in audited17 if int(x) in node_ids], dtype=np.uint64),
            "interpretation": "Current transport target set used in the revised paper and follow-up candidate ranking.",
        },
        "legacy27_annotation_audit_intersection": {
            "source": str(RAW27_PATH.relative_to(ROOT)),
            "candidate_ids": raw27,
            "transport_ids": np.array([x for x in raw27 if int(x) in node_ids], dtype=np.uint64),
            "interpretation": "Older 27-candidate DN audit intersected with the current canonical graph.",
        },
        "strict11_v2_7_final_inclusion": {
            "source": str(STRICT11_PATH.relative_to(ROOT)),
            "candidate_ids": strict11,
            "transport_ids": np.array([x for x in strict11 if int(x) in node_ids], dtype=np.uint64),
            "interpretation": "Most conservative final-inclusion DN list from the v2.7 audit.",
        },
    }
    return definitions


def write_target_provenance(graph, definitions: dict[str, dict[str, object]]) -> None:
    rows = []
    all_ids = sorted({int(x) for d in definitions.values() for x in d["candidate_ids"]})
    present = set(map(int, graph.idx_to_body))
    meta = graph.meta.set_index("bodyId")
    for body in all_ids:
        row = {"bodyId": body, "present_in_canonical_graph": body in present}
        for name, d in definitions.items():
            candidate_ids = set(map(int, d["candidate_ids"]))
            transport_ids = set(map(int, d["transport_ids"]))
            row[f"in_{name}_candidate_file"] = body in candidate_ids
            row[f"in_{name}_transport_set"] = body in transport_ids
        if body in set(meta.index.astype(int)):
            m = meta.loc[np.uint64(body)]
            row.update(
                {
                    "cell_type": m.get("cell_type", ""),
                    "instance": m.get("instance", ""),
                    "compartment": m.get("compartment", ""),
                    "type_group": m.get("type_group", ""),
                    "out_strength": m.get("out_strength", np.nan),
                }
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(TABLE_DIR / "target_set_provenance_audit.csv", index=False)

    summary = []
    for name, d in definitions.items():
        candidate_ids = set(map(int, d["candidate_ids"]))
        transport_ids = set(map(int, d["transport_ids"]))
        summary.append(
            {
                "target_definition": name,
                "source": d["source"],
                "candidate_ids_in_source": len(candidate_ids),
                "transport_ids_present_in_graph": len(transport_ids),
                "missing_from_current_graph": len(candidate_ids - transport_ids),
                "transport_bodyIds": ";".join(map(str, sorted(transport_ids))),
                "missing_bodyIds": ";".join(map(str, sorted(candidate_ids - transport_ids))),
                "interpretation": d["interpretation"],
            }
        )
    pd.DataFrame(summary).to_csv(TABLE_DIR / "target_set_summary.csv", index=False)


def evaluate_definition(graph, name: str, body_ids: np.ndarray, alpha: float, horizon: int, top_fraction: float) -> tuple[dict[str, object], pd.DataFrame]:
    idx = np.array([graph.body_to_idx[int(x)] for x in body_ids if int(x) in graph.body_to_idx], dtype=np.int64)
    graph_t = replace(graph, target_body_ids=body_ids, target_idx=idx)
    pi = pagerank_to_targets(graph.transition, idx, alpha)
    edge_flux = pi[graph.pre_idx] * graph.edge_prob
    edge_table, top_idx = top_flux_edges(graph_t, edge_flux, top_fraction)
    baseline = finite_hit_probability(graph.transition, idx, horizon)
    after = finite_hit_probability(build_removed_transition(graph, top_idx), idx, horizon)
    candidates = aggregate_neurons(graph_t, edge_table, float(edge_flux.sum()))
    candidates = candidates[(~candidates["is_target"]) & candidates["out_strength"].fillna(0).gt(0)].copy()
    top_candidates = candidates.sort_values(["top1_incident_flux", "top1_out_flux"], ascending=False).head(25)
    top_candidates = top_candidates[
        [
            "bodyId",
            "cell_type",
            "instance",
            "compartment",
            "type_group",
            "top1_incident_flux_share_of_total",
            "top1_out_flux_share_of_total",
            "candidate_role",
        ]
    ].copy()
    top_candidates.insert(0, "target_definition", name)
    row = {
        "target_definition": name,
        "transport_target_count": len(idx),
        "alpha": alpha,
        "top_fraction": top_fraction,
        "F_top_1pct": float(edge_table["flux_share"].sum()),
        "R50_baseline": float(baseline),
        "R50_after_top1pct": float(after),
        "relative_drop": float((baseline - after) / baseline) if baseline else np.nan,
        "top25_candidate_bodyIds": ";".join(map(str, top_candidates["bodyId"].astype(int).to_list())),
    }
    return row, top_candidates


def make_sensitivity_figure(metrics: pd.DataFrame) -> None:
    labels = metrics["target_definition"].str.replace("_", "\n")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    axes[0].bar(labels, metrics["F_top_1pct"] * 100, color="#4477AA")
    axes[0].set_ylabel("Top 1% edge flux (%)")
    axes[0].set_title("Flux concentration")
    axes[1].bar(labels, metrics["relative_drop"] * 100, color="#CC6677")
    axes[1].set_ylabel("Relative R50 drop (%)")
    axes[1].set_title("Top-1% edge deletion")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=0, labelsize=7)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "target_set_sensitivity.png", dpi=300)
    fig.savefig(FIG_DIR / "target_set_sensitivity.pdf")
    plt.close(fig)


def write_report(metrics: pd.DataFrame) -> None:
    report = STUDY / "results/audits/target_set_audit.md"
    lines = [
        "# Target-set audit and sensitivity",
        "",
        "The revised paper's target denominator statement is internally consistent only if the final audited transport target file is treated as the operative target definition: it contains 17 in-graph descending-neuron targets. The older 27-candidate audit table is useful provenance, but only 11 of those body IDs are present in the current canonical graph.",
        "",
        "Therefore the follow-up candidate list keeps the 17-node audited transport set as primary, and reports the stricter 11-node intersection as a sensitivity check.",
        "",
        "## Metric sensitivity",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Decision",
        "",
        "- Keep `audited17_finalpush_transport` as the primary target set for candidate prioritization because it is the target file used by the revised transport analysis.",
        "- Do not claim that the 17 targets are exactly the intersection of the old 27-row audit CSV with the current canonical graph; that statement is false for the local files.",
        "- State the provenance carefully: the analysis starts from an externally annotated descending-neuron candidate pool and uses a reconciled 17-node in-graph transport target set.",
        "- For experimental planning, candidates that remain high under the 11-node sensitivity are stronger than candidates that only appear under the broader 17-node set.",
        "",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (STUDY / "results/audits").mkdir(parents=True, exist_ok=True)
    graph = load_graph()
    definitions = target_definitions(graph)
    write_target_provenance(graph, definitions)

    rows = []
    top_tables = []
    for name, d in definitions.items():
        row, top = evaluate_definition(graph, name, d["transport_ids"], alpha=0.15, horizon=50, top_fraction=0.01)
        rows.append(row)
        top_tables.append(top)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(TABLE_DIR / "target_set_metric_sensitivity.csv", index=False)
    pd.concat(top_tables, ignore_index=True).to_csv(TABLE_DIR / "target_set_top25_flux_candidates.csv", index=False)
    make_sensitivity_figure(metrics)
    write_report(metrics)
    print(f"Done. Target audit outputs written under {STUDY}")


if __name__ == "__main__":
    main()
