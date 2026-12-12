#!/usr/bin/env python3
"""Export a compact, traceable results browser and assemble a static Pages site.

Uses only the Python standard library. No transport analysis is rerun here.
"""
from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import json
import math
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "releases" / "2026-12-12"
RESULTS = RELEASE / "expanded" / "results"
FEATURED = ["10051", "10764", "12236", "10231", "16474", "11169"]
LABELS = {
    "whole_cns_fixed15_closed": "CNS · fixed 15 targets · row normalized",
    "whole_cns_fixed15_budget": "CNS · fixed 15 targets · output budget",
    "whole_cns_fixed15_early_visual_closed": "CNS · early visual sources",
    "whole_cns_without_DNp11_closed": "CNS · 14 targets, excluding DNp11",
    "whole_cns_all_descending_closed": "CNS · all descending targets",
    "whole_cns_horizon20": "CNS · 20 transitions",
    "whole_cns_horizon100": "CNS · 100 transitions",
    "whole_cns_threshold5_closed": "CNS · ≥5 synapses · row normalized",
    "whole_cns_threshold5_fixed_budget": "CNS · ≥5 synapses · fixed output budget",
    "regional_fixed15_budget": "Regional · fixed 15 targets · output budget",
    "regional_fixed15_closed": "Regional · fixed 15 targets · row normalized",
    "regional_fixed15_early_visual_budget": "Regional · early visual sources · output budget",
    "regional_all31_budget": "Regional · all 31 targets · output budget",
}


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value):
    if value in (None, ""):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def export_data():
    sources = {}

    def remember(path):
        relative = path.relative_to(ROOT).as_posix()
        sources[relative] = hashlib.sha256(path.read_bytes()).hexdigest()

    conditions = []
    for condition_id, label in LABELS.items():
        folder = RESULTS / condition_id
        summary_path = folder / "summary.json"
        remember(summary_path)
        summary = json.loads(summary_path.read_text())
        # Runtime depends on the host; it is not an analysis parameter.
        summary.pop("seconds", None)
        exact_path = folder / "selected_exact.csv"
        remember(exact_path)
        exact = {r["bodyId"]: r for r in rows(exact_path)}
        candidates_path = folder / "all_neurons.csv.gz"
        remember(candidates_path)
        candidates = []
        with gzip.open(candidates_path, "rt", newline="") as handle:
            for row in csv.DictReader(handle):
                rank = number(row["rank_mc"])
                body = row["bodyId"]
                if rank is None or (rank > 200 and body not in FEATURED and body not in exact):
                    continue
                candidate = {k: row.get(k, "") for k in ["bodyId", "cell_type", "instance"]}
                for key in ["rank_mc", "effect_mc", "ci_low", "ci_high", "in_strength", "out_strength", "output_retained_fraction"]:
                    candidate[key] = number(row.get(key))
                candidate["effect_exact"] = number(exact.get(body, {}).get("effect_exact"))
                candidates.append(candidate)
        candidates.sort(key=lambda r: (r["rank_mc"], int(r["bodyId"])))
        target_path = folder / "per_target.csv"
        remember(target_path)
        targets = []
        for row in rows(target_path):
            target = {k: row[k] for k in ["bodyId", "cell_type", "instance"]}
            for key in ["in_strength", "out_strength", "hit_probability", "share_of_success"]:
                target[key] = number(row[key])
            targets.append(target)
        targets.sort(key=lambda r: -r["share_of_success"])
        decomposition_path = folder / "candidate_per_target_exact.csv"
        remember(decomposition_path)
        decomposition = defaultdict(list)
        for row in rows(decomposition_path):
            decomposition[row["candidate_bodyId"]].append({
                "bodyId": row["target_bodyId"], "cell_type": row["target_type"],
                "share": number(row["fraction_of_candidate_loss"]),
                "loss_probability": number(row["loss_probability"]),
            })
        # Show the largest 15 contributions, explicitly labelled in the interface.
        decomposition = {body: sorted(values, key=lambda r: -r["share"])[:15]
                         for body, values in decomposition.items()}
        feature_path = folder / "local_feature_comparison.csv"
        union_path = folder / "top20_union_comparison.csv"
        for path in [feature_path, union_path]:
            remember(path)
        features = [{"feature": r["feature"], "spearman": number(r["spearman"]),
                     "top20_overlap": number(r["top20_overlap"])} for r in rows(feature_path)]
        unions = [{"selection": r["selection"], "k": number(r["k"]),
                   "exact_union_loss": number(r["exact_union_loss"])} for r in rows(union_path)]
        conditions.append({"id": condition_id, "label": label, "summary": summary,
                           "candidates": candidates, "targets": targets,
                           "decomposition": decomposition, "features": features, "unions": unions})
    common_path = RESULTS / "common_sources_exact.csv"
    remember(common_path)
    common = []
    for row in rows(common_path):
        common.append({**row, "sources": int(row["sources"]),
                       "baseline_exact": number(row["baseline_exact"]),
                       "effect_exact": number(row["effect_exact"])})
    control_path = RESULTS / "looming_wiring_control" / "summary.json"
    remember(control_path)
    return {"schema_version": 1, "release": "2026-12-12", "featured": FEATURED,
            "candidate_scope": "Top 200 Monte Carlo ranks plus featured and exactly evaluated bodies; full screens are linked separately.",
            "conditions": conditions, "common_sources": common,
            "wiring_control": json.loads(control_path.read_text()), "source_sha256": dict(sorted(sources.items()))}


def serialized_data():
    return json.dumps(export_data(), ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the saved browser snapshot differs from the source tables")
    parser.add_argument("--site-dir", type=Path, help="Assemble a deployable site, including the original offline 3D HTML")
    args = parser.parse_args()
    subprocess.run([sys.executable, str(ROOT / "scripts/export_graph_lab.py"), "--check"], check=True)
    graph_payload = (ROOT / "site/graphs.json").read_text()
    data_path = ROOT / "site" / "data.json"
    payload = serialized_data()
    if args.check:
        if not data_path.exists() or data_path.read_text() != payload:
            raise SystemExit("Explorer data differs from the processed tables. Run scripts/build_explorer.py.")
        print("Explorer snapshot matches all source tables and hashes.")
    else:
        data_path.write_text(payload)
        print(f"Exported {len(LABELS)} conditions to {data_path.relative_to(ROOT)} ({len(payload.encode()):,} bytes).")
    if args.site_dir:
        destination = args.site_dir.resolve()
        source = (ROOT / "site").resolve()
        if destination == source or source in destination.parents or destination in source.parents:
            raise SystemExit("Build destination must be outside the site source tree.")
        shutil.copytree(source, destination, dirs_exist_ok=True)
        archive = destination / "archive"
        archive.mkdir(exist_ok=True)
        shutil.copy2(ROOT / "results/figures/advanced/interactive_connectome_control_map.html", archive / "connectome-3d.html")
        (destination / ".nojekyll").touch()
        offline = (source / "index.html").read_text()
        offline = offline.replace('<link rel="stylesheet" href="style.css">', '<style>' + (source / "style.css").read_text() + '</style>')
        offline = offline.replace('<script defer src="simulator.js"></script>', '<script>' + (source / "simulator.js").read_text() + '</script>')
        offline = offline.replace('<script defer src="graph-engine.js"></script>', '<script>' + (source / "graph-engine.js").read_text() + '</script>')
        offline = offline.replace('<script defer src="app.js"></script>', '')
        offline = offline.replace('<script defer src="graph-lab.js"></script>', '')
        data_script = '<script>window.EXPLORER_DATA=' + payload.strip().replace('</', '<\\/') + ';</script>'
        graph_script = '<script>window.GRAPH_DATA=' + graph_payload.strip().replace('</', '<\\/') + ';</script>'
        app_script = '<script>' + (source / "app.js").read_text() + '</script>'
        graph_app_script = '<script>' + (source / "graph-lab.js").read_text() + '</script>'
        offline = offline.replace('</body>', data_script + graph_script + app_script + graph_app_script + '</body>')
        icon = 'data:image/svg+xml;base64,' + base64.b64encode((source / 'assets/icon.svg').read_bytes()).decode()
        offline = offline.replace('assets/icon.svg', icon)
        live = 'https://nalin-dhiman.github.io/From-condensed-edge-current-to-neuron-level-control/'
        offline = offline.replace('href="historical.html"', 'href="' + live + 'historical.html"')
        (destination / 'explorer-offline.html').write_text(offline)
        print(f"Static site assembled at {destination}.")


if __name__ == "__main__":
    main()
