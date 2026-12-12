#!/usr/bin/env python3
"""Validate the packaged graph, annotations, and output budgets without edits.

Defaults are relative to this script's resource directory, so this check also
works after the complete executable resource has been moved or unzipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


RESOURCE = Path(__file__).resolve().parents[1]
EXPECTED_TARGETS = {
    10063, 10065, 10068, 10106, 10143, 10264, 10286, 10705,
    11103, 11369, 20418, 512245, 517830, 536048, 575082,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def numeric(frame: pd.DataFrame, column: str, nonnegative: bool = True) -> np.ndarray:
    require(column in frame, f"Missing required column: {column}")
    values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
    require(np.isfinite(values).all(), f"Non-finite values in {column}")
    if nonnegative:
        require((values >= 0).all(), f"Negative values in {column}")
    return values


def identifiers(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = numeric(frame, column)
    require((values > 0).all() and np.equal(values, np.floor(values)).all(),
            f"Identifiers in {column} must be positive integers")
    # This dataset's integer IDs lie well within the exact float64 range.
    require((values < 2**53).all(), f"Unexpected ID range in {column}")
    return values.astype(np.uint64)


def text_column(frame: pd.DataFrame, names: tuple[str, ...]) -> tuple[str, pd.Series]:
    column = next((name for name in names if name in frame), None)
    require(column is not None, f"Missing text field: {' or '.join(names)}")
    values = frame[column]
    require(values.dropna().map(lambda value: isinstance(value, str)).all(),
            f"Non-string, non-null values in {column}")
    return column, values.astype("string").fillna("")


def first_file(paths: list[Path], description: str) -> Path:
    for path in paths:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {description}; checked: " + ", ".join(map(str, paths)))


def check(canonical: Path, annotations: Path, tables: Path) -> dict:
    nodes = pd.read_parquet(canonical / "nodes.parquet")
    edges = pd.read_parquet(canonical / "edges.parquet")
    require(len(nodes) == 46_463, "Expected exactly 46,463 graph nodes")
    require(len(edges) == 6_099_492, "Expected exactly 6,099,492 directed graph edges")
    body = identifiers(nodes, "bodyId")
    require(len(np.unique(body)) == len(body), "Duplicate node body identifiers")
    pre_body = identifiers(edges, "pre")
    post_body = identifiers(edges, "post")
    require((pre_body != post_body).all(), "Autapses are present")
    index = pd.Index(body)
    pre = index.get_indexer(pre_body)
    post = index.get_indexer(post_body)
    require((pre >= 0).all() and (post >= 0).all(), "An edge endpoint is absent from the node table")
    require(not edges.duplicated(["pre", "post"]).any(), "Duplicate directed neuron-pair edges")
    weights = numeric(edges, "s_ij")
    require((weights >= 1).all() and np.equal(weights, np.floor(weights)).all(),
            "Synapse weights must be positive integers")
    require(float(weights.sum()) == 23_753_506, "Unexpected total retained synaptic weight")
    if "d_ij" in edges:
        numeric(edges, "d_ij")
    for coordinate in ("x", "y", "z"):
        numeric(nodes, coordinate, nonnegative=False)
    type_name, cell_types = text_column(nodes, ("type", "cell_type"))
    text_column(nodes, ("instance:string", "instance"))

    n = len(nodes)
    out_degree = np.bincount(pre, minlength=n)
    in_degree = np.bincount(post, minlength=n)
    out_strength = np.bincount(pre, weights=weights, minlength=n)
    in_strength = np.bincount(post, weights=weights, minlength=n)
    for column, expected in (("out_degree", out_degree), ("in_degree", in_degree),
                             ("out_strength", out_strength), ("in_strength", in_strength)):
        values = numeric(nodes, column)
        require(np.array_equal(values, expected), f"Cached node {column} disagrees with edges")

    targets_path = first_file([annotations / "targets.csv", tables / "targets.csv"], "curated target table")
    targets = pd.read_csv(targets_path)
    target_ids = identifiers(targets, "bodyId")
    require(len(target_ids) == 15 and len(np.unique(target_ids)) == 15,
            "Curated target table must contain 15 distinct body IDs")
    require(set(map(int, target_ids)) == EXPECTED_TARGETS, "Target IDs differ from this release's curated 15-cell definition")
    target_index = index.get_indexer(target_ids)
    require((target_index >= 0).all(), "A curated target is absent from the graph")
    require(not cell_types.iloc[target_index].str.startswith("DN1a").any(), "Circadian DN1a cells entered the target set")
    require(cell_types.iloc[target_index].nunique() == 11, "Expected 11 represented descending-neuron type labels")
    if "cell_type" in targets:
        require(np.array_equal(targets.cell_type.to_numpy(str), cell_types.iloc[target_index].to_numpy(str)),
                "Target type annotations disagree with the canonical node labels")

    budgets_path = first_file([tables / "output_budgets.csv", annotations / "output_budgets.csv"], "neuron output-budget table")
    budgets = pd.read_csv(budgets_path)
    budget_ids = identifiers(budgets, "bodyId")
    require(len(np.unique(budget_ids)) == len(budget_ids), "Duplicate output-budget body IDs")
    downstream = numeric(budgets, "downstream_synapse_count")
    require(np.equal(downstream, np.floor(downstream)).all(), "Downstream synapse budgets must be integer counts")
    budget_index = pd.Index(budget_ids).get_indexer(body)
    require((budget_index >= 0).all(), "Output budget missing for at least one graph node")
    downstream = downstream[budget_index]
    if "retained_out_strength" in budgets:
        cached_retained = numeric(budgets, "retained_out_strength")[budget_index]
        require(np.array_equal(cached_retained, out_strength), "Output-budget retained strengths disagree with canonical edges")

    compartment_path = annotations / "neuron_compartment_membership.csv"
    require(compartment_path.is_file(), "Missing neuron_compartment_membership.csv")
    compartments = pd.read_csv(compartment_path)
    compartment_ids = identifiers(compartments, "bodyId")
    require(len(np.unique(compartment_ids)) == len(compartment_ids), "Duplicate compartment annotation body IDs")
    text_column(compartments, ("compartment",))

    optic = cell_types.str.match(r"^(?:R1-?R?6|R7|R8|L[1-5])(?:$|[_-])", case=False, na=False)
    optic.iloc[target_index] = False
    require(int(optic.sum()) == 711, "Expected 711 non-target cells in the corrected early-visual reference proxy")
    probability = weights / out_strength[pre]
    closed_rows = np.bincount(pre, weights=probability, minlength=n)
    positive = out_strength > 0
    require(np.allclose(closed_rows[positive], 1.0, rtol=0, atol=1e-12), "Closed-network rows are not stochastic")
    require((closed_rows[~positive] == 0).all(), "Nodes without outputs do not have zero rows")
    denominator = np.maximum(out_strength, downstream)
    open_probability = weights / denominator[pre]
    open_rows = np.bincount(pre, weights=open_probability, minlength=n)
    expected_open = np.divide(out_strength, denominator, out=np.zeros(n), where=denominator > 0)
    require(np.allclose(open_rows, expected_open, rtol=0, atol=1e-12), "Open-boundary row sums disagree with synapse budgets")
    require((open_rows >= 0).all() and (open_rows <= 1 + 1e-12).all(), "Open-boundary rows are not substochastic")

    return dict(status="PASS", nodes=n, edges=len(edges), synapses=int(weights.sum()),
                curated_targets=len(target_ids), target_types=11, early_visual_sources=int(optic.sum()),
                nodes_with_positive_output=int(positive.sum()), output_budgets_covered=n,
                nodes_with_output_deficit=int(np.sum((open_rows > 0) & (open_rows < 1 - 1e-12))),
                compartment_annotations_covered=int(np.isin(body, compartment_ids).sum()),
                canonical_type_field=type_name, cached_node_summaries="agree exactly with edge table",
                closed_rows="stochastic or zero", budget_rows="substochastic with explicit failure deficit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-dir", type=Path, default=RESOURCE / "data/canonical")
    parser.add_argument("--annotations-dir", type=Path, default=RESOURCE / "data/annotations")
    parser.add_argument("--tables-dir", type=Path, default=RESOURCE / "tables")
    args = parser.parse_args()
    print(json.dumps(check(args.canonical_dir, args.annotations_dir, args.tables_dir), indent=2))


if __name__ == "__main__":
    main()
