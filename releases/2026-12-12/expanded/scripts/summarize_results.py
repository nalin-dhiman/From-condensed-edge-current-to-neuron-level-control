#!/usr/bin/env python3
"""Aggregate exact baseline and candidate effects across saved conditions."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
rows=[]
for path in sorted((ROOT/'results').glob('*/summary.json')):
    summary=json.loads(path.read_text())
    if 'success_exact' not in summary:continue
    exact=pd.read_csv(path.parent/'selected_exact.csv').set_index('bodyId')
    rows.append(dict(condition=path.parent.name,targets=summary['targets'],
        sources=summary['sources'],baseline=summary['success_exact'],
        li39=float(exact.loc[10051,'effect_exact']),
        lt1c=float(exact.loc[10764,'effect_exact']),
        replicate_top20_overlap=summary['two_replicate_top20_overlap']))
pd.DataFrame(rows).to_csv(ROOT/'results/all_conditions_summary.csv',index=False)
print('Summarized',len(rows),'conditions')
