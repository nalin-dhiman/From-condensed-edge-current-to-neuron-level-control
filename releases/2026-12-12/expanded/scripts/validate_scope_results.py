"""Check conservation, definitions and reported precision in final outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from analyze_scope import ROOT,OUT

reports=[]
for p in sorted(OUT.glob('*/summary.json')):
    s=json.loads(p.read_text())
    if 'success_exact' not in s:continue
    d=p.parent
    f=pd.read_csv(d/'all_neurons.csv.gz');q=pd.read_csv(d/'per_target.csv')
    e=pd.read_csv(d/'selected_exact.csv');parts=pd.read_csv(d/'candidate_per_target_exact.csv')
    assert np.all((f.visit_count>=0)&(f.visit_count<=s['successful_draws']))
    assert np.all((f.effect_mc>=0)&(f.effect_mc<=1))
    assert np.all(f.ci_low>=-1e-14) and np.all(f.ci_high<=1+1e-14)
    targets=f.bodyId.isin(q.bodyId)
    assert (f.loc[targets,'visit_count']==0).all() and f.loc[targets,'rank_mc'].isna().all()
    if 'graph_out_strength' in f:
        assert f.loc[f.graph_out_strength==0,'rank_mc'].isna().all()
    np.testing.assert_allclose(q.hit_probability.sum(),s['success_exact'],rtol=1e-11)
    assert q.sampled_successes.sum()==s['successful_draws']
    assert (parts.loss_probability>=-1e-14).all()
    loss=parts.groupby('candidate_bodyId').loss_probability.sum()
    np.testing.assert_allclose(loss.loc[e.bodyId].to_numpy(),e.absolute_loss,rtol=1e-9,atol=1e-15)
    np.testing.assert_allclose(e.effect_exact,e.absolute_loss/s['success_exact'],rtol=1e-10)
    eligible=f[f.rank_mc.notna()]
    reports.append(dict(condition=d.name,checks_passed=True,candidates_exact=len(e),
        selected_exact_in_mc95_interval=int(((e.effect_exact>=e.ci_low)&(e.effect_exact<=e.ci_high)).sum()),
        max_absolute_mc_exact_difference=float((e.effect_mc-e.effect_exact).abs().max()),
        source_count=s['sources'],target_count=s['targets'],eligible_count=len(eligible)))
assert json.loads((OUT/'regional_all31_budget/summary.json').read_text())['targets']==31
assert len(pd.read_csv(OUT/'whole_cns_matched_targets/effects_by_set.csv').set_id.unique())==100
identity=pd.read_csv(ROOT/'metadata/body_identity.csv')
assert identity.type_agrees.all()
(OUT/'numerical_validation.json').write_text(json.dumps(dict(all_checks_passed=True,conditions=reports),indent=2)+'\n')
print(f'Validated {len(reports)} conditions, endpoint sums, eligibility, ID agreement, and body/type identity.')
