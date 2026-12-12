#!/usr/bin/env python3
"""Export deterministic, induced CNS subgraphs for the browser graph workspace.

Generation requires pandas, NumPy, SciPy and a parquet engine. ``--check`` uses
only the standard library to verify the saved JSON and its source-file hashes.
No connectome analysis is rerun and no synthetic edges are added.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "2026-12-12"
EXPANDED = ROOT / "releases" / RELEASE / "expanded"
GRAPH = EXPANDED / "data" / "whole_cns"
RESULT = EXPANDED / "results" / "whole_cns_fixed15_closed"
SNAPSHOT = ROOT / "site" / "graphs.json"
FEATURED = ["10051", "10764", "12236", "10231", "16474", "11169"]
LC4_TARGETS = ["10106", "10117", "10197", "10259"]
MAX_NODES = 220
CONTEXT_POINTS = 4000


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes():
    paths = [GRAPH / "nodes.parquet", GRAPH / "weights.npz", GRAPH / "provenance.json",
             RESULT / "per_target.csv", RESULT / "all_neurons.csv.gz",
             EXPANDED / "results" / "looming_wiring_control" / "lc4_dn_edges.csv"]
    return {path.relative_to(ROOT).as_posix(): sha256(path) for path in paths}


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def text(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def position(value):
    """Preserve exported soma coordinates; missing locations remain null."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    coords = json.loads(value) if isinstance(value, str) else list(value)
    if len(coords) != 3 or not all(math.isfinite(float(x)) for x in coords):
        return None
    return [int(x) if float(x).is_integer() else float(x) for x in coords]


def content_sha256(nodes, edges):
    """Pin exact subgraph content independently of the selection algorithm."""
    canonical = json.dumps({"nodes": nodes, "edges": edges}, ensure_ascii=False,
                           allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def context_sha256(points, classes):
    """Pin the aligned context coordinates and source neuron classes."""
    canonical = json.dumps({"points": points, "classes": classes}, ensure_ascii=False,
                           allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def generate_snapshot():
    # Scientific dependencies are deliberately optional for verification/builds.
    import numpy as np
    import pandas as pd
    from scipy import sparse

    nodes = pd.read_parquet(GRAPH / "nodes.parquet")
    weights = sparse.load_npz(GRAPH / "weights.npz").tocsr()
    weights.sort_indices()
    if weights.shape != (len(nodes), len(nodes)):
        raise ValueError("CNS matrix dimensions do not match the node table")
    if not np.all(np.isfinite(weights.data)) or not np.all(weights.data == np.floor(weights.data)):
        raise ValueError("CNS contacts must be finite integers")
    if np.any(weights.data <= 0):
        raise ValueError("CNS edges must have positive synapse counts")
    body_ids = nodes.bodyId.astype(str).tolist()
    index = {body: i for i, body in enumerate(body_ids)}
    if len(index) != len(nodes):
        raise ValueError("Duplicate CNS body IDs")
    in_strength = np.asarray(weights.sum(axis=0)).ravel().astype(np.int64)
    out_strength = np.asarray(weights.sum(axis=1)).ravel().astype(np.int64)
    if not np.array_equal(out_strength, nodes.out_strength.to_numpy()):
        raise ValueError("Node metadata and matrix output strengths disagree")
    if not np.array_equal(in_strength, nodes.in_strength.to_numpy()):
        raise ValueError("Node metadata and matrix input strengths disagree")
    locations = [position(value) for value in nodes.soma_location]
    target_ids = [row["bodyId"] for row in read_rows(RESULT / "per_target.csv")]
    ranking = read_rows(RESULT / "all_neurons.csv.gz")
    ranking = [row for row in ranking if row.get("rank_mc")]
    ranking.sort(key=lambda row: (float(row["rank_mc"]), int(row["bodyId"])))
    top_ids = [row["bodyId"] for row in ranking[:20]]
    lc4_ids = [body_ids[i] for i, cell_type in enumerate(nodes.cell_type) if cell_type == "LC4"]
    control_sources = {row["source_bodyId"] for row in read_rows(
        EXPANDED / "results" / "looming_wiring_control" / "lc4_dn_edges.csv")}
    if set(lc4_ids) != control_sources:
        raise ValueError("LC4 population does not match the wiring-control source table")
    sources = source_hashes()

    def dataset(dataset_id, label, anchors, targets, defaults, focus, description):
        anchor_indices = np.array(sorted({index[body] for body in anchors + targets}))
        # One deterministic pass scores total bidirectional contacts with anchors.
        # It does not recursively grow toward densely connected unrelated hubs.
        score = np.asarray(weights[anchor_indices, :].sum(axis=0)).ravel()
        score += np.asarray(weights[:, anchor_indices].sum(axis=1)).ravel()
        order = np.lexsort((nodes.bodyId.to_numpy(), -score))
        chosen = set(anchor_indices.tolist())
        for candidate in order:
            if len(chosen) >= MAX_NODES:
                break
            if score[candidate] > 0:
                chosen.add(int(candidate))
        # Preserve the exact matrix/node row alignment in both JSON arrays.
        selected = sorted(chosen)
        selected_ids = {body_ids[i] for i in selected}
        if defaults is None:
            defaults = [body_ids[i] for i in selected if body_ids[i] not in targets]
        sub = weights[selected, :][:, selected].tocoo()
        edges = [[int(a), int(b), int(w)] for a, b, w in zip(sub.row, sub.col, sub.data)]
        edges.sort(key=lambda edge: (edge[0], edge[1]))
        records = []
        for i in selected:
            row = nodes.iloc[i]
            records.append({"id": body_ids[i], "type": text(row.cell_type),
                            "instance": text(row.instance), "superclass": text(row.superclass),
                            "position": locations[i], "outStrength": int(out_strength[i]),
                            "inStrength": int(in_strength[i])})
        if not set(defaults + targets + focus) <= selected_ids:
            raise ValueError("A default source, target or focus is absent from the subgraph")
        return {"id": dataset_id, "label": label, "scope": "whole_cns_induced_subgraph",
                "selection": description + " All anchors are retained, including neurons without soma coordinates. "
                             "Remaining nodes have the largest summed incoming plus outgoing synapse counts "
                             "to the anchors and targets; ties use ascending body ID. Every induced edge is retained.",
                "defaultSources": defaults, "defaultTargets": targets, "focus": focus,
                "boundaryRule": "outStrength is the full CNS neuronal row sum. Outputs outside this induced "
                                "subgraph are boundary loss under the CNS-output budget rule. This denominator "
                                "does not include unresolved segments or non-neuronal bodies.",
                "counts": {"nodes": len(records), "edges": len(edges),
                           "synapses": sum(edge[2] for edge in edges),
                           "located": sum(record["position"] is not None for record in records)},
                "nodes": records, "edges": edges,
                "content_sha256": content_sha256(records, edges), "source_sha256": sources}

    datasets = [
        dataset("lc4", "LC4 visuomotor", lc4_ids, LC4_TARGETS, lc4_ids, LC4_TARGETS,
                "All 126 LC4 neurons, bilateral DNp02 and DNp11, and their strongest CNS partners."),
        dataset("featured", "Visual projection context", FEATURED, target_ids, None, FEATURED,
                "Li39, LT1c, LC31b, LT1b, LT60 and LPT52, the fixed 15 descending targets, and their strongest CNS partners."),
        dataset("interception", "CNS interception context", top_ids, target_ids, None, top_ids,
                "The top 20 bodies from the saved CNS fixed-15-target Monte Carlo screen, its 15 targets, "
                "and their strongest CNS partners. Saved ranks select the anchors; browser results are recomputed within the displayed subgraph."),
    ]
    located = [i for i, point in enumerate(locations) if point is not None]
    context = sorted(located, key=lambda i: hashlib.sha256(body_ids[i].encode()).digest())[:CONTEXT_POINTS]
    context_points = [locations[i] for i in context]
    context_classes = [text(nodes.iloc[i].superclass) or "unknown" for i in context]
    return {"schema_version": 1, "release": RELEASE, "datasets": datasets,
            "context": {"points": context_points, "classes": context_classes,
                        "classCounts": dict(sorted(Counter(context_classes).items())),
                        "content_sha256": context_sha256(context_points, context_classes),
                        "selection": "Up to 4000 located CNS neurons with the smallest SHA256(bodyId), without replacement.",
                        "totalLocated": len(located), "units": "exported soma-coordinate units"},
            "source_sha256": sources}


def serialize(payload):
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def validate_snapshot(payload, verify_sources=True):
    if payload.get("schema_version") != 1 or payload.get("release") != RELEASE:
        raise ValueError("Unrecognized graph snapshot schema or release")
    if not payload.get("datasets"):
        raise ValueError("No graph datasets")
    context = payload.get("context", {})
    points = context.get("points", [])
    if len(points) > CONTEXT_POINTS or any(
            not isinstance(point, list) or len(point) != 3 or
            not all(type(value) in (int, float) and math.isfinite(value) for value in point)
            for point in points):
        raise ValueError("Invalid context soma coordinates")
    if type(context.get("totalLocated")) is not int or context["totalLocated"] < len(points):
        raise ValueError("Invalid context population count")
    # These fields extend schema v1 without invalidating older coordinate-only
    # snapshots. When present, all three must agree so color metadata cannot
    # silently move out of alignment with its soma positions.
    if any(key in context for key in ("classes", "classCounts", "content_sha256")):
        classes = context.get("classes")
        if not isinstance(classes, list) or len(classes) != len(points) or any(
                not isinstance(value, str) or not value for value in classes):
            raise ValueError("Context classes must align with soma coordinates")
        if context.get("classCounts") != dict(Counter(classes)):
            raise ValueError("Context class counts differ from context contents")
        if context.get("content_sha256") != context_sha256(points, classes):
            raise ValueError("Context content fingerprint differs")
    sources = payload["source_sha256"]
    if verify_sources:
        for relative, expected in sources.items():
            path = ROOT / relative
            if not path.is_relative_to(ROOT) or sha256(path) != expected:
                raise ValueError(f"Graph source hash differs: {relative}")
    for dataset in payload["datasets"]:
        nodes = dataset["nodes"]
        if dataset.get("content_sha256") != content_sha256(nodes, dataset["edges"]):
            raise ValueError("Dataset content fingerprint differs")
        ids = [node["id"] for node in nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate subgraph body IDs")
        if not set(dataset["defaultSources"] + dataset["defaultTargets"] + dataset["focus"]) <= set(ids):
            raise ValueError("Missing graph source, target or focus")
        if set(dataset["defaultSources"]) & set(dataset["defaultTargets"]):
            raise ValueError("Default sources must exclude targets")
        for node in nodes:
            if not isinstance(node["id"], str) or not node["id"].isdigit():
                raise ValueError("Body IDs must remain decimal strings")
            if any(type(node[key]) is not int or node[key] < 0 for key in ["inStrength", "outStrength"]):
                raise ValueError("CNS strengths must be nonnegative integers")
            point = node["position"]
            if point is not None and (len(point) != 3 or not all(math.isfinite(x) for x in point)):
                raise ValueError("Invalid soma coordinate")
        retained = [0] * len(nodes)
        pairs = set()
        for source, target, count in dataset["edges"]:
            if not all(type(x) is int for x in [source, target, count]):
                raise ValueError("Edge indexes and synapse counts must be integers")
            if not (0 <= source < len(nodes) and 0 <= target < len(nodes) and count > 0):
                raise ValueError("Edge index or weight is out of range")
            if (source, target) in pairs:
                raise ValueError("Duplicate induced edge")
            pairs.add((source, target))
            retained[source] += count
        if any(retained[i] > nodes[i]["outStrength"] for i in range(len(nodes))):
            raise ValueError("Induced output exceeds its full CNS denominator")
        if dataset["source_sha256"] != sources:
            raise ValueError("Dataset source provenance differs")
        counts = dataset["counts"]
        if counts != {"nodes": len(nodes), "edges": len(pairs), "synapses": sum(retained),
                      "located": sum(node["position"] is not None for node in nodes)}:
            raise ValueError("Graph count metadata differs from graph contents")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify saved JSON and source hashes using only the standard library")
    args = parser.parse_args()
    if args.check:
        payload = json.loads(SNAPSHOT.read_text())
        validate_snapshot(payload)
        if SNAPSHOT.read_text() != serialize(payload):
            raise SystemExit("Graph snapshot serialization is not canonical")
        print("Graph snapshot, integer counts and CNS source hashes verified.")
    else:
        payload = generate_snapshot()
        validate_snapshot(payload, verify_sources=False)
        SNAPSHOT.write_text(serialize(payload))
        for dataset in payload["datasets"]:
            print(dataset["id"], dataset["counts"])
        print(f"Exported {SNAPSHOT.relative_to(ROOT)} ({SNAPSHOT.stat().st_size:,} bytes).")


if __name__ == "__main__":
    main()
