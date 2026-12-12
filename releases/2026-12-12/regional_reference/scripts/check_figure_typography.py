#!/usr/bin/env python3
"""Check embedded figure fonts against the configured Latin Modern setup."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import subprocess

STEMS = [
    'Fig1_method', 'Fig2_neuron_effects', 'Fig3_target_comparison',
    'Fig4_graph_sensitivity', 'Fig5_boundary', 'Fig6_combined_blocks',
    'FigS1_spatial', 'FigS2_current_validation', 'FigS3_target_dependence',
    'FigS4_matching', 'FigS5_graded_and_types', 'FigS6_boundary_condition',
]


def check(directory: Path, require_reference_set: bool = True) -> None:
    if shutil.which('pdffonts') is None:
        raise RuntimeError('Install Poppler pdffonts to inspect embedded PDF fonts')
    # Retain the original required set, and also inspect additional plots.
    required = STEMS if require_reference_set else []
    stems = required + sorted({p.stem for p in directory.glob('*.pdf')} - set(required))
    if not stems:
        raise ValueError(f'No PDF figures found in {directory}')
    for stem in stems:
        path = directory / f'{stem}.pdf'
        if not path.is_file():
            raise FileNotFoundError(path)
        output = subprocess.run(['pdffonts', str(path)], check=True,
                                capture_output=True, text=True).stdout
        rows = output.splitlines()[2:]
        if not rows:
            raise ValueError(f'{stem}: no embedded text fonts found')
        names = []
        for row in rows:
            fields = row.split()
            # Poppler columns end with emb/sub/uni/object-ID/generation-ID.
            name = re.sub(r'^[A-Z]{6}\+', '', fields[0])
            if not name.startswith('LM') or 'bold' in name.lower():
                raise ValueError(f'{stem}: inconsistent or bold font: {name}')
            if len(fields) < 6 or fields[-5] != 'yes':
                raise ValueError(f'{stem}: font not embedded: {name}')
            names.append(name)
        print(f'PASS {stem}: ' + ', '.join(sorted(set(names))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'figures')
    parser.add_argument('--all-pdfs', action='store_true',
                        help='Check the PDFs present without requiring the reference set')
    args = parser.parse_args()
    check(args.figures_dir, require_reference_set=not args.all_pdfs)


if __name__ == '__main__':
    main()
