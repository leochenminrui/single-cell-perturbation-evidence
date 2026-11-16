"""A fixed, retrospective one-singleton acquisition decision for each target.

Run selection first. It reads identity/feature arrays only; outcomes are accessed
only by the separate evaluation mode after the selection artefacts are hashed.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

R = Path(__file__).resolve().parents[1]
OLD = R/'results/measurement_value/endpoint_comparisons/support_ablation'
E = R/'evidence/acquisition_policy/evaluation'
O = R/'results/acquisition_policy/evaluation'
FEATURE_KEYS = ('training_targets', 'training_features', 'targets', 'test_features')
ALPHA = 1.


def now(): return datetime.now(timezone.utc).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p, d): Path(p).write_text(json.dumps(d, indent=2, allow_nan=False)+'\n')
def plan():
    p=json.loads((E/'analysis_plan.json').read_text())
    for name,h in p['inputs'].items(): assert sha(R/name)==h,name
    return p


def feature_payload(path):
    with np.load(path) as z: return {k:z[k].copy() for k in FEATURE_KEYS}


def select(payload):
    """The selection interface has no outcomes, expression arrays or cell counts."""
    training=list(payload['training_targets']);targets=list(payload['targets'])
    X=payload['training_features'];query=payload['test_features']
    genes=sorted(t for t in training if '_' not in t)
    assert len(training)==len(set(training)) and set(training).isdisjoint(targets)
    for t,x in zip(training,X): assert np.array_equal(x,[g in t.split('_') for g in genes])
    for t,x in zip(targets,query): assert np.array_equal(x,[g in t.split('_') for g in genes])
    rows=[];masks=[];choices=[]
    penalty=np.diag(np.r_[np.ones(X.shape[1])*ALPHA,0.])
    for ti,target in enumerate(targets):
        components=target.split('_');keep=~np.isin(training,components);masks.append(keep)
        Z=np.column_stack([X[keep],np.ones(keep.sum())]);A=Z.T@Z+penalty
        c=np.r_[query[ti],1.];solc=np.linalg.solve(A,c)
        coverage=[];gain=[]
        for component in components:
            ri=training.index(component);u=np.r_[X[ri],1.];solu=np.linalg.solve(A,u)
            g=float((c@solu)**2/(1+u@solu));gain.append(g)
            count=sum('_' in t and component in t.split('_') for t in np.array(training)[keep]);coverage.append(count)
            rows.append(dict(target=target,candidate=component,candidate_training_row=ri,design_gain=g,
                target_design_variance=float(c@solc),other_double_identity_coverage=count,baseline_train_identities=int(keep.sum())))
        tied=bool(np.isclose(gain[0],gain[1],atol=1e-12,rtol=1e-10))
        vd=min(components) if tied else components[int(np.argmax(gain))]
        low=min(components,key=lambda g:(coverage[components.index(g)],g))
        choices.append(dict(target=target,component_a=components[0],component_b=components[1],
            exposure_representable=bool(min(coverage)>0),variance_choice=vd,coverage_choice=low,
            variance_tie=tied,coverage_tie=coverage[0]==coverage[1],policies_disagree=vd!=low,
            gain_a=gain[0],gain_b=gain[1],coverage_a=coverage[0],coverage_b=coverage[1]))
    return pd.DataFrame(choices),pd.DataFrame(rows),np.stack(masks)


def selection():
    started=now();p=plan();O.mkdir(exist_ok=True)
    payload=feature_payload(OLD/'predictions.npz')
    choices,candidates,masks=select(payload)
    scope=json.loads((OLD/'representable_scope.json').read_text())['targets']
    assert list(choices.loc[choices.exposure_representable,'target'])==scope
    np.savez_compressed(O/'selection_inputs.npz',**payload,baseline_training_masks=masks)
    choices.to_csv(O/'choices_before_outcomes.csv',index=False)
    candidates.to_csv(O/'candidate_design_scores.csv',index=False)
    dump(O/'selection_execution.json',dict(started_utc=started,completed_utc=now(),
        plan_sha256=sha(E/'analysis_plan.json'),script_sha256=sha(__file__),
        source_arrays_accessed=list(FEATURE_KEYS),outcome_arrays_accessed=[],
        selection_input_sha256=sha(O/'selection_inputs.npz'),choices_sha256=sha(O/'choices_before_outcomes.csv'),
        candidate_scores_sha256=sha(O/'candidate_design_scores.csv'),
        context='All decisions frozen before running evaluation mode; earlier support-ablation results were already known.'))
    print(json.dumps({'phase':'selection','targets':len(choices),'representable':int(choices.exposure_representable.sum()),'policy_disagreements':int(choices.policies_disagree.sum()),'selection_completed_utc':now()}))


def closed_ridge(X,Y,x):
    xm,ym=X.mean(0),Y.mean(0)
    return (x-xm)@np.linalg.solve((X-xm).T@(X-xm)+ALPHA*np.eye(X.shape[1]),(X-xm).T@(Y-ym))+ym


def evaluate():
    started=now();p=plan();selection_record=json.loads((O/'selection_execution.json').read_text())
    assert sha(O/'choices_before_outcomes.csv')==selection_record['choices_sha256']
    choices=pd.read_csv(O/'choices_before_outcomes.csv');index=pd.read_csv(OLD/'prediction_index.csv')
    meta=json.loads((OLD/'metadata.json').read_text());a=np.load(OLD/'predictions.npz')
    assert set(meta['feature_selection_training_identities']).isdisjoint(list(a['targets'])+meta['excluded_singleton_union'])
    targets=list(a['targets']);training=list(a['training_targets']);X=a['training_features'];Y=a['training_responses'];query=a['test_features']
    original=a['predictions'];truth=a['observations'];predictions=[];pred_index=[];arms=[];max_refit=0.
    for ti,target in enumerate(targets):
        ga,gb=target.split('_')
        for name,removed,acquired in [('support_0',[ga,gb],''),('support_1_a',[ga],gb),('support_1_b',[gb],ga),('support_2',[],ga+';'+gb)]:
            keep=~np.isin(training,removed);j=index.index[(index.target==target)&(index.arm==name)&(index.model=='ridge')][0]
            pred=original[j];refit=closed_ridge(X[keep],Y[keep],query[ti]);max_refit=max(max_refit,float(abs(refit-pred).max()))
            mse=float(((pred-truth[ti])**2).mean());predictions.append(pred);pred_index.append(dict(target=target,arm=name,acquired=acquired))
            arms.append(dict(target=target,arm=name,acquired=acquired,mse=mse,train_identities=int(keep.sum()),
                train_cells=sum(meta['training_identity_cell_counts'][t] for t,k in zip(training,keep) if k),
                acquired_cells=sum(meta['training_identity_cell_counts'][g] for g in acquired.split(';') if g)))
    assert max_refit<1e-11
    arm=pd.DataFrame(arms);arm.to_csv(O/'all_available_action_outcomes.csv',index=False)
    pd.DataFrame(pred_index).to_csv(O/'prediction_index.csv',index=False)
    np.savez_compressed(O/'predictions_and_observations.npz',predictions=np.stack(predictions),observations=truth,targets=a['targets'],genes=a['genes'])
    rows=[]
    for decision in choices.to_dict('records'):
        t=decision['target'];frame=arm[arm.target==t];bygene=frame[frame.acquired.isin([decision['component_a'],decision['component_b']])].set_index('acquired')
        m=[float(bygene.loc[g,'mse']) for g in [decision['component_a'],decision['component_b']]]
        zero=float(frame.loc[frame.arm=='support_0','mse'].iloc[0]);two=float(frame.loc[frame.arm=='support_2','mse'].iloc[0])
        for policy,selected in [('target_design_variance',decision['variance_choice']),('least_coverage',decision['coverage_choice']),('random','')]:
            error=float(np.mean(m)) if policy=='random' else float(bygene.loc[selected,'mse'])
            best=min(m);equal=np.isclose(m[0],m[1],atol=1e-12,rtol=0)
            correct=1. if equal else (.5 if policy=='random' else float(error==best))
            cells=float(bygene.acquired_cells.mean()) if policy=='random' else int(bygene.loc[selected,'acquired_cells'])
            rows.append(dict(target=t,policy=policy,selected_component=selected or 'Uniform random expectation',
                exposure_representable=decision['exposure_representable'],mse=error,no_acquisition_mse=zero,both_measured_mse=two,
                exact_random_expected_mse=float(np.mean(m)),posthoc_best_of_two_mse=best,regret=error-best,
                hindsight_lower_error_choice=correct,improvement_over_no_acquisition=zero-error,
                difference_from_random=error-float(np.mean(m)),measurement_identity_budget=1,acquired_cell_count=cells,
                component_a_mse=m[0],component_b_mse=m[1],design_gain_contrast=decision['gain_a']-decision['gain_b'],
                realized_gain_contrast=m[1]-m[0],policies_disagree=decision['policies_disagree']))
    outcomes=pd.DataFrame(rows);outcomes.to_csv(O/'target_decision_outcomes.csv',index=False)
    rng=np.random.default_rng(p['seed']);draws=rng.integers(0,2,size=(100000,len(targets)),dtype=np.int8);np.savez_compressed(O/'random_assignment_indices.npz',choices=draws,targets=np.array(targets))
    populations={'exposure_defined_23':list(choices.loc[choices.exposure_representable,'target']),'all_27':targets}
    summary=[];contrasts=[];random=[];leave=[];bootstrap={};association=[]
    for pop,ts in populations.items():
        ids=[targets.index(t) for t in ts];b=rng.integers(0,len(ts),(2000,len(ts)));bootstrap[pop]=b
        wide=outcomes[outcomes.target.isin(ts)].pivot(index='target',columns='policy',values='mse').loc[ts]
        detail=outcomes[(outcomes.policy=='target_design_variance')&outcomes.target.isin(ts)].set_index('target').loc[ts]
        arr=detail[['component_a_mse','component_b_mse']].to_numpy();random_means=np.take_along_axis(np.broadcast_to(arr,(len(draws),*arr.shape)),draws[:,ids,None],axis=2).squeeze(2).mean(1)
        randmean=float(arr.mean());randsd=float(np.sqrt(np.sum((arr[:,0]-arr[:,1])**2)/(4*len(ts)**2)))
        random.append(dict(population=pop,n_targets=len(ts),exact_expected_mse=randmean,exact_assignment_sd=randsd,
            assignment_q025=float(np.quantile(random_means,.025)),assignment_q975=float(np.quantile(random_means,.975)),draws=len(draws)))
        for policy in ['target_design_variance','least_coverage','random']:
            f=outcomes[(outcomes.policy==policy)&outcomes.target.isin(ts)].set_index('target').loc[ts];m=f.mse.to_numpy()
            summary.append(dict(population=pop,policy=policy,n_targets=len(ts),mean_mse=float(m.mean()),
                no_acquisition_mse=float(f.no_acquisition_mse.mean()),both_measured_mse=float(f.both_measured_mse.mean()),
                mean_regret=float(f.regret.mean()),lower_error_choice_fraction=float(f.hindsight_lower_error_choice.mean()),
                mean_acquired_cells=float(f.acquired_cell_count.mean()),mean_improvement_over_no_acquisition=float(f.improvement_over_no_acquisition.mean())))
        for reference in ['random','least_coverage']:
            d=(wide.target_design_variance-wide[reference]).to_numpy();boot=d[b].mean(1)
            contrasts.append(dict(population=pop,reference=reference,n_targets=len(ts),mean_mse_difference=float(d.mean()),
                percent_difference=float(100*(wide.target_design_variance.mean()/wide[reference].mean()-1)),
                descriptive_target_bootstrap_q025=float(np.quantile(boot,.025)),descriptive_target_bootstrap_q975=float(np.quantile(boot,.975)),
                better_targets=int((d< -1e-12).sum()),worse_targets=int((d>1e-12).sum()),equal_targets=int((abs(d)<=1e-12).sum())))
        for gene in sorted({g for t in ts for g in t.split('_')}):
            keep=[t for t in ts if gene not in t.split('_')];d=wide.loc[keep].target_design_variance-wide.loc[keep]['random']
            leave.append(dict(population=pop,omitted_component=gene,n_retained=len(keep),mean_policy_minus_random=float(d.mean()),retained_targets=';'.join(keep)))
        rho=spearmanr(detail.design_gain_contrast,detail.realized_gain_contrast).statistic
        association.append(dict(population=pop,spearman_design_gain_vs_realized_gain=float(rho),unit='Across target-specific two-candidate contrasts; descriptive, shared components'))
    for name,rows in [('policy_summary',summary),('policy_contrasts',contrasts),('random_reference',random),('leave_component_out',leave),('design_gain_calibration',association)]:pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False)
    np.savez_compressed(O/'target_bootstrap_indices.npz',**bootstrap)
    dump(O/'evaluation_execution.json',dict(started_utc=started,completed_utc=now(),plan_sha256=sha(E/'analysis_plan.json'),
        choices_sha256=sha(O/'choices_before_outcomes.csv'),choices_completed_utc=selection_record['completed_utc'],
        script_sha256=sha(__file__),independent_original_arm_refits=108,max_prediction_error=max_refit,
        selection_preceded_outcome_access=selection_record['completed_utc']<started,
        unit='One fixed source experiment; separate target-specific acquisition decisions, not a shared-budget campaign.'))
    print(pd.DataFrame(summary).to_string(index=False));print(pd.DataFrame(contrasts).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',required=True,choices=['select','evaluate']);args=parser.parse_args()
    with threadpool_limits(limits=4):
        (selection if args.mode=='select' else evaluate)()
