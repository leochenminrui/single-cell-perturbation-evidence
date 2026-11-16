"""Independent feature-only choices, acquired-arm fits, and decision summaries."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, tempfile
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from decision_case_20261009 import feature_payload, select

R=Path(__file__).resolve().parents[1]
O=R/'results/acquisition_policy/evaluation';E=R/'evidence/acquisition_policy/evaluation'
OLD=R/'results/measurement_value/endpoint_comparisons/support_ablation'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def near(a,b):np.testing.assert_allclose(a,b,atol=2e-12,rtol=1e-10)

def verify():
    started_utc=datetime.now(timezone.utc).isoformat()
    p=json.loads((E/'analysis_plan.json').read_text());sel=json.loads((O/'selection_execution.json').read_text());ev=json.loads((O/'evaluation_execution.json').read_text())
    for name,h in p['inputs'].items():assert sha(R/name)==h,name
    assert p['recorded_utc']<sel['started_utc']<sel['completed_utc']<ev['started_utc']
    assert sha(O/'choices_before_outcomes.csv')==sel['choices_sha256']==ev['choices_sha256']
    assert sha(O/'selection_inputs.npz')==sel['selection_input_sha256']
    with np.load(O/'selection_inputs.npz') as clean:
        assert set(clean.files)=={'training_targets','training_features','targets','test_features','baseline_training_masks'}
        payload={k:clean[k].copy() for k in ['training_targets','training_features','targets','test_features']}
        masks=clean['baseline_training_masks']
    choices=pd.read_csv(O/'choices_before_outcomes.csv');score=pd.read_csv(O/'candidate_design_scores.csv')
    reproduced,_,_=select(payload);pd.testing.assert_frame_equal(reproduced,choices,check_exact=False,rtol=1e-12)
    with tempfile.TemporaryDirectory(prefix='decision-no-outcomes-') as temporary:
        # The same reader accepts a real NPZ whose outcome arrays are absent,
        # and a second NPZ with all such arrays replaced by unusable sentinels.
        path=Path(temporary)/'poisoned_outcomes.npz'
        np.savez_compressed(path,**payload,training_responses=np.array([np.nan]),observations=np.array([-999.]),predictions=np.array([np.inf]))
        mutated,_,_=select(feature_payload(path))
        pd.testing.assert_frame_equal(mutated,reproduced)
    training=list(payload['training_targets']);targets=list(payload['targets']);X=payload['training_features'];x=payload['test_features']
    independent=[];max_gain=0.
    for ti,t in enumerate(targets):
        components=t.split('_');keep=np.array([q not in components for q in training]);assert np.array_equal(keep,masks[ti]);assert not set(np.array(training)[keep])&set(components)
        Z=np.c_[X[keep],np.ones(keep.sum())];A=Z.T@Z+np.diag(np.r_[np.ones(X.shape[1]),0.]);c=np.r_[x[ti],1.]
        base=float(c@np.linalg.inv(A)@c);gains=[];counts=[]
        for g in components:
            u=np.r_[X[training.index(g)],1.];after=float(c@np.linalg.inv(A+np.outer(u,u))@c);gain=base-after;gains.append(gain)
            row=score[(score.target==t)&(score.candidate==g)].iloc[0];max_gain=max(max_gain,abs(gain-row.design_gain));near(gain,row.design_gain)
            column=np.flatnonzero(X[training.index(g)])[0];count=int(X[keep & (X.sum(1)>1),column].sum());assert count==row.other_double_identity_coverage;counts.append(count)
        choice=min(components) if np.isclose(*gains,atol=1e-12,rtol=1e-10) else components[int(np.argmax(gains))]
        low=min(components,key=lambda g:(counts[components.index(g)],g))
        saved=choices[choices.target==t].iloc[0];assert choice==saved.variance_choice and low==saved.coverage_choice
        assert saved.exposure_representable==(min(counts)>0);independent.append(choice)
    a=np.load(OLD/'predictions.npz');saved=np.load(O/'predictions_and_observations.npz');idx=pd.read_csv(O/'prediction_index.csv');arm=pd.read_csv(O/'all_available_action_outcomes.csv')
    assert len(idx)==108 and idx[['target','arm','acquired']].fillna('').equals(arm[['target','arm','acquired']].fillna(''))
    near(saved['observations'],a['observations']);assert np.array_equal(saved['targets'],a['targets'])
    assert set(json.loads((OLD/'metadata.json').read_text())['feature_selection_training_identities']).isdisjoint(targets+json.loads((OLD/'metadata.json').read_text())['excluded_singleton_union'])
    max_pred=0.;max_mse=0.
    for j,row in enumerate(idx.itertuples()):
        ti=targets.index(row.target);components=row.target.split('_');acquired=[] if pd.isna(row.acquired) else row.acquired.split(';')
        missing=[g for g in components if g not in acquired];keep=~np.isin(training,missing)
        pred=Ridge(alpha=1,fit_intercept=True).fit(X[keep],a['training_responses'][keep]).predict(x[[ti]])[0]
        max_pred=max(max_pred,float(abs(pred-saved['predictions'][j]).max()))
        mse=float(np.mean((pred-a['observations'][ti])**2));max_mse=max(max_mse,abs(mse-arm.mse.iloc[j]));near(mse,arm.mse.iloc[j])
        assert keep.sum()==arm.train_identities.iloc[j]
    assert max_pred<1e-11 and max_mse<1e-12
    detail=pd.read_csv(O/'target_decision_outcomes.csv');assert len(detail)==81 and not detail.duplicated(['target','policy']).any()
    for t,g in detail.groupby('target'):
        raw=arm[arm.target==t];d=choices[choices.target==t].iloc[0];m=[float(raw[raw.acquired==gene].mse.iloc[0]) for gene in [d.component_a,d.component_b]]
        for row in g.itertuples():
            expected=np.mean(m) if row.policy=='random' else float(raw[raw.acquired==row.selected_component].mse.iloc[0]);near(row.mse,expected);near(row.regret,expected-min(m));near(row.difference_from_random,expected-np.mean(m))
            near(row.hindsight_lower_error_choice,1 if np.isclose(*m,atol=1e-12,rtol=0) else (.5 if row.policy=='random' else float(expected==min(m))))
            if row.policy!='random':assert row.selected_component==getattr(d,'variance_choice' if row.policy=='target_design_variance' else 'coverage_choice')
    summary=pd.read_csv(O/'policy_summary.csv');contrast=pd.read_csv(O/'policy_contrasts.csv');rr=pd.read_csv(O/'random_reference.csv');leave=pd.read_csv(O/'leave_component_out.csv')
    boot=np.load(O/'target_bootstrap_indices.npz');drawfile=np.load(O/'random_assignment_indices.npz');draws=drawfile['choices'];assert draws.shape==(100000,27)
    rng=np.random.default_rng(p['seed']);assert np.array_equal(draws,rng.integers(0,2,size=(100000,27),dtype=np.int8))
    for pop,ts in [('exposure_defined_23',list(choices[choices.exposure_representable].target)),('all_27',targets)]:
        n=len(ts);wide=detail[detail.target.isin(ts)].pivot(index='target',columns='policy',values='mse').loc[ts]
        assert np.array_equal(boot[pop],rng.integers(0,n,(2000,n)))
        for row in summary[summary.population==pop].itertuples():
            f=detail[(detail.policy==row.policy)&detail.target.isin(ts)];near(row.mean_mse,f.mse.mean());near(row.mean_regret,f.regret.mean());near(row.lower_error_choice_fraction,f.hindsight_lower_error_choice.mean());near(row.mean_acquired_cells,f.acquired_cell_count.mean())
        for row in contrast[contrast.population==pop].itertuples():
            d=(wide.target_design_variance-wide[row.reference]).to_numpy();near(row.mean_mse_difference,d.mean());near(row.percent_difference,100*(wide.target_design_variance.mean()/wide[row.reference].mean()-1));near([row.descriptive_target_bootstrap_q025,row.descriptive_target_bootstrap_q975],np.quantile(d[boot[pop]].mean(1),[.025,.975]));assert (row.better_targets,row.worse_targets,row.equal_targets)==(int((d< -1e-12).sum()),int((d>1e-12).sum()),int((abs(d)<=1e-12).sum()))
        sub=detail[(detail.policy=='target_design_variance')&detail.target.isin(ts)].set_index('target').loc[ts];pair=sub[['component_a_mse','component_b_mse']].to_numpy();ids=[targets.index(t) for t in ts];sim=np.where(draws[:,ids]==0,pair[:,0],pair[:,1]).mean(1)
        row=rr[rr.population==pop].iloc[0];near(row.exact_expected_mse,pair.mean());near(row.exact_assignment_sd,np.sqrt(np.sum(np.diff(pair,axis=1)**2)/(4*n*n)));near([row.assignment_q025,row.assignment_q975],np.quantile(sim,[.025,.975]))
        expected_genes={gene for t in ts for gene in t.split('_')};l=leave[leave.population==pop];assert set(l.omitted_component)==expected_genes
        for row in l.itertuples():
            retained=[t for t in ts if row.omitted_component not in t.split('_')];assert row.retained_targets.split(';')==retained and row.n_retained==len(retained);near(row.mean_policy_minus_random,(wide.loc[retained].target_design_variance-wide.loc[retained]['random']).mean())
    completed_utc=datetime.now(timezone.utc).isoformat()
    out=dict(passed=True,started_utc=started_utc,completed_utc=completed_utc,verified_utc=completed_utc,
        verifier_script_sha256=sha(__file__),selection_implementation_sha256=sha(R/'scripts/decision_case_20261009.py'),
        selection_reproduced_without_any_response_arrays=True,selection_unchanged_with_poisoned_responses=True,
        selection_keys_available=list(payload),selection_completed_before_outcome_access=True,independent_direct_inverse_gain_checks=54,max_design_gain_difference=max_gain,
        independent_sklearn_arm_refits=108,max_prediction_difference=max_pred,max_mse_difference=max_mse,
        all27target_decisions_verified=True,all81target_policy_outcomes_verified=True,all72component_omissions_verified=len(leave)==72,
        random_assignment_draws_verified=100000,bootstrap_draws_per_population_verified=2000,
        interpretation='Independent numerical replay of one retrospective source experiment; not new biological evidence or prospective experimental validation.')
    (O/'verification.json').write_text(json.dumps(out,indent=2)+'\n');return out

if __name__=='__main__':
    with threadpool_limits(limits=4): print(json.dumps(verify(),indent=2))
