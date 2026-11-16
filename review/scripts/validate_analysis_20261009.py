"""Focused, dated sensitivity and independent numerical replay.

The original results remain immutable inputs. See the analysis plan for the
known-result boundary, fixed penalty grid, populations, and estimands.
"""
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import argparse, hashlib, json, shutil
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import solve
import anndata as ad
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'results/measurement_value/endpoint_comparisons'
OUT = ROOT / 'results/measurement_value/validation'
EVID = ROOT / 'evidence/measurement_value/validation'
PLAN = json.loads((EVID/'analysis_plan.json').read_text())
FILES = {'norman':'NormanWeissman2019_filtered.h5ad', 'tian':'TianKampmann2021_CRISPRa.h5ad'}


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(4*1024*1024), b''): h.update(x)
    return h.hexdigest()


def load_ablation():
    f=OLD/'support_ablation'
    for p,h in PLAN['inputs'].items(): assert sha(ROOT/p)==h, f'Changed frozen input: {p}'
    return (np.load(f/'predictions.npz'), pd.read_csv(f/'prediction_index.csv'),
            pd.read_csv(f/'target_metrics.csv'), json.loads((f/'metadata.json').read_text()),
            json.loads((f/'representable_scope.json').read_text()))


def ridge_closed(X,Y,x,alpha):
    """Independent centered normal-equation implementation; no sklearn fit."""
    xm,ym=X.mean(0),Y.mean(0)
    xc,yc=X-xm,Y-ym
    coefficients=solve(xc.T@xc+alpha*np.eye(X.shape[1]), xc.T@yc, assume_a='pos')
    return (x-xm)@coefficients+ym


def sensitivities():
    a,index,metrics,meta,scope=load_ablation()
    targets=list(a['targets']); training=list(a['training_targets'])
    populations={'all_27':targets,'exposure_defined_23':scope['targets']}
    records=[];predictions=[];schemas=[];matching=[];max_prediction_error=0.;max_identity_error=0.
    exposure=pd.read_csv(OLD/'support_ablation/component_exposure.csv')
    derived=exposure[exposure.arm=='support_0'].groupby('target').other_training_doubles.min()
    assert scope['targets']==[t for t in targets if derived[t]>0]
    assert set(meta['feature_selection_training_identities']).isdisjoint(targets+meta['excluded_singleton_union'])
    constituents=sorted(t for t in training if '_' not in t)
    for t,xf in zip(training,a['training_features']): assert np.array_equal(xf,[g in t.split('_') for g in constituents])
    for t,xf in zip(targets,a['test_features']): assert np.array_equal(xf,[g in t.split('_') for g in constituents])
    for ti,target in enumerate(targets):
        components=target.split('_')
        rows=metrics[(metrics.target==target)&(metrics.model=='ridge')].set_index('arm')
        candidates=sorted(set(constituents)-set(components));matched=[]
        for g in components:
            counts=meta['training_identity_cell_counts']
            matched.append(min((q for q in candidates if q not in matched),key=lambda q:(abs(counts[q]-counts[g]),q)))
        for direct,control in [('support_1_a','size_control_1_a'),('support_1_b','size_control_1_b'),('support_0','size_control_2')]:
            matching.append(dict(target=target,direct_arm=direct,matched_arm=control,
                direct_removed=rows.loc[direct,'removed_identities'],unrelated_removed=rows.loc[control,'removed_identities'],
                direct_train_identities=int(rows.loc[direct,'train_identities']),matched_train_identities=int(rows.loc[control,'train_identities']),
                direct_train_cells=int(rows.loc[direct,'train_cells']),matched_train_cells=int(rows.loc[control,'train_cells']),
                retained_cell_difference=int(rows.loc[control,'train_cells']-rows.loc[direct,'train_cells'])))
        assert rows.loc['support_1_a','removed_identities']==components[0]
        assert rows.loc['support_1_b','removed_identities']==components[1]
        assert rows.loc['size_control_2','removed_identities']==';'.join(matched)
        for arm,row in rows.iterrows():
            remove=[] if pd.isna(row.removed_identities) else row.removed_identities.split(';')
            keep=~np.isin(a['training_targets'],remove)
            assert keep.sum()==row.train_identities
            assert sum(meta['training_identity_cell_counts'][t] for t,k in zip(training,keep) if k)==row.train_cells
            assert set(training).isdisjoint(targets)
            for alpha in PLAN['alphas']:
                prediction=ridge_closed(a['training_features'][keep],a['training_responses'][keep],a['test_features'][ti],alpha)
                y=a['observations'][ti];add=a['full_measured_additive'][ti]
                mse=np.mean((prediction-y)**2);resmse=np.mean(((prediction-add)-(y-add))**2)
                max_identity_error=max(max_identity_error,abs(mse-resmse))
                if alpha==1:
                    ix=index.index[(index.target==target)&(index.arm==arm)&(index.model=='ridge')][0]
                    max_prediction_error=max(max_prediction_error,float(abs(prediction-a['predictions'][ix]).max()))
                    assert abs(mse-row.joint_response_mse)<1e-12
                records.append(dict(target=target,alpha=alpha,arm=arm,train_identities=int(keep.sum()),
                    joint_response_mse=float(mse),measured_additive_mse=float(np.mean((y-add)**2)),
                    skill_relative_to_measured_additive_baseline=float(1-mse/np.mean((y-add)**2)),
                    exposure_representable=target in scope['targets']))
                predictions.append(prediction);schemas.append(dict(target=target,alpha=alpha,arm=arm))
    assert max_prediction_error<1e-11 and max_identity_error<1e-12
    frame=pd.DataFrame(records);frame.to_csv(OUT/'ridge_target_arm_metrics.csv',index=False)
    pd.DataFrame(schemas).to_csv(OUT/'ridge_prediction_index.csv',index=False)
    np.savez_compressed(OUT/'ridge_predictions.npz',predictions=np.stack(predictions),targets=a['targets'],genes=a['genes'],
                        observations=a['observations'],full_measured_additive=a['full_measured_additive'])
    matching=pd.DataFrame(matching);matching.to_csv(OUT/'training_size_matching.csv',index=False)
    assert (matching.direct_train_identities==matching.matched_train_identities).all()
    frame['condition']=frame.arm.replace({'support_1_a':'support_1','support_1_b':'support_1','size_control_1_a':'size_control_1','size_control_1_b':'size_control_1'})
    collapsed=frame.groupby(['target','alpha','condition'],sort=False)[['joint_response_mse','measured_additive_mse']].mean().reset_index()
    collapsed.to_csv(OUT/'ridge_target_condition_metrics.csv',index=False)
    summary=[];effects=[];leave=[];pairs=[]
    for pop,tt in populations.items():
        genes=sorted({g for t in tt for g in t.split('_')})
        for alpha in PLAN['alphas']:
            c=collapsed[(collapsed.alpha==alpha)&collapsed.target.isin(tt)]
            for condition,g in c.groupby('condition',sort=False):
                mse=g.joint_response_mse.mean();base=g.measured_additive_mse.mean()
                summary.append(dict(population=pop,alpha=alpha,condition=condition,n_targets=len(g),mse_mean=mse,
                    measured_additive_mse=base,skill_relative_to_measured_additive_baseline=1-mse/base))
            wide=c.pivot(index='target',columns='condition',values='joint_response_mse').loc[tt]
            for arm,base in [('support_0','support_2'),('support_1','support_2'),('support_0','size_control_2'),('support_1','size_control_1')]:
                delta=wide[arm]-wide[base]
                effects.append(dict(population=pop,alpha=alpha,contrast=arm+' minus '+base,n_targets=len(tt),
                    reference_mean_mse=wide[base].mean(),changed_mean_mse=wide[arm].mean(),
                    mean_mse_difference=delta.mean(),percent_change=100*(wide[arm].mean()/wide[base].mean()-1),
                    higher=int((delta>1e-12).sum()),lower=int((delta < -1e-12).sum()),equal=int((abs(delta)<=1e-12).sum())))
            for gene in genes:
                excluded=[t for t in tt if gene in t.split('_')];retained=[t for t in tt if t not in excluded]
                v=wide.loc[retained];delta=v.support_0-v.support_2
                leave.append(dict(population=pop,alpha=alpha,excluded_component=gene,n_excluded=len(excluded),n_retained=len(retained),
                    excluded_targets=';'.join(excluded),retained_targets=';'.join(retained),
                    two_support_mean_mse=v.support_2.mean(),zero_support_mean_mse=v.support_0.mean(),
                    mean_mse_difference=delta.mean(),percent_change=100*(v.support_0.mean()/v.support_2.mean()-1)))
            if pop=='all_27':
                for target,row in wide.iterrows():
                    pairs.append(dict(target=target,alpha=alpha,exposure_representable=target in scope['targets'],
                        two_support_mse=row.support_2,zero_support_mse=row.support_0,
                        paired_mse_difference=row.support_0-row.support_2,
                        percent_change=100*(row.support_0/row.support_2-1)))
    for name,rows in [('population_condition_summary',summary),('paired_effects',effects),('leave_component_out',leave),('paired_target_differences',pairs)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    result=dict(independent_implementation='Centered ridge normal equations via scipy.linalg.solve, no sklearn estimator',
        fits=567,original_alpha1_refits=189,alpha1_prediction_max_absolute_error=max_prediction_error,
        joint_additive_residual_squared_error_max_difference=max_identity_error,
        all_arm_identity_counts_and_cell_counts_recomputed=True,both_one_component_choices_checked=True,
        deterministic_unrelated_singleton_selection_checked=True,populations={k:len(v) for k,v in populations.items()},
        matching_cell_difference_min=int(matching.retained_cell_difference.min()),matching_cell_difference_max=int(matching.retained_cell_difference.max()))
    dump(OUT/'ridge_replay_validation.json',result)
    print(json.dumps(result),flush=True)


def normalize(x):
    x=x.tocsr().astype(float);tot=np.asarray(x.sum(1)).ravel();assert np.all(tot>0)
    x=sp.diags(10000/tot)@x;x=x.tocsr();x.data=np.log1p(x.data)
    return x


def raw_boundary_replay(data_dir):
    a,index,metrics,meta,scope=load_ablation();path=data_dir/FILES['norman']
    assert sha(path)==meta['source_sha256']
    raw=ad.read_h5ad(path,backed='r');labels=raw.obs.perturbation.astype(str).to_numpy();strata=raw.obs.gemgroup.astype(str).to_numpy()
    names=raw.obs_names.astype(str).to_numpy();genes=raw.var_names.astype(str).to_numpy();panel=raw.var_names.get_indexer(meta['genes'])
    keys=json.loads((ROOT/'results/external_primary/norman/keys.json').read_text())
    targets=list(a['training_targets'])+list(a['targets']);mapping={t:i for i,t in enumerate(targets)};smap={s:i for i,s in enumerate(keys['strata'])}
    allowed=set(meta['feature_selection_training_identities']);train_ctl=set(meta['training_control_cell_ids'])
    feature=np.isin(labels,list(allowed))|np.isin(names,list(train_ctl))
    assert not np.any(np.isin(labels[feature],meta['fixed_targets']+meta['excluded_singleton_union']))
    assert int(feature.sum())==meta['feature_selection_cells']
    sums=np.zeros(len(genes));squares=sums.copy();target_sums=np.zeros((len(targets),len(panel)));target_counts=np.zeros(len(targets),int)
    target_strata=np.zeros((len(targets),len(smap)),int);control_sums=np.zeros((len(smap),len(panel)));control_counts=np.zeros(len(smap),int)
    singleton_sums={g:np.zeros_like(control_sums) for g in meta['excluded_singleton_union']}
    singleton_counts={g:np.zeros(len(smap),int) for g in meta['excluded_singleton_union']}
    for start in range(0,raw.n_obs,2048):
        stop=min(start+2048,raw.n_obs);x=normalize(raw.X[start:stop,:]);fs=feature[start:stop]
        if fs.any():
            q=x[fs];sums+=np.asarray(q.sum(0)).ravel();squares+=np.asarray(q.power(2).sum(0)).ravel()
        z=x[:,panel].toarray();lab=labels[start:stop];st=strata[start:stop];nm=names[start:stop]
        for t in np.unique(lab):
            if t not in mapping: continue
            use=lab==t;i=mapping[t];target_sums[i]+=z[use].sum(0);target_counts[i]+=use.sum()
            for s,j in smap.items():
                ss=use&(st==s);target_strata[i,j]+=ss.sum()
                if t in singleton_sums:
                    singleton_sums[t][j]+=z[ss].sum(0);singleton_counts[t][j]+=ss.sum()
        controls=np.isin(nm,list(train_ctl))
        for s,j in smap.items():
            ss=controls&(st==s);control_sums[j]+=z[ss].sum(0);control_counts[j]+=ss.sum()
    variance=np.maximum(squares/feature.sum()-(sums/feature.sum())**2,0)
    recovered=np.array(sorted(sorted(range(len(genes)),key=lambda j:(-variance[j],genes[j]))[:2000]))
    assert np.array_equal(recovered,panel), 'Raw training-only gene ranking differs'
    assert np.all(target_counts>0) and np.all(control_counts>0)
    controls=control_sums/control_counts[:,None];weights=target_strata/target_counts[:,None]
    responses=target_sums/target_counts[:,None]-weights@controls
    original=np.concatenate([a['training_responses'],a['observations']]);err=float(abs(responses-original).max());assert err<1e-11
    additive=[]
    for t in a['targets']:
        components=t.split('_');assert all(np.all(singleton_counts[g]>0) for g in components)
        additive.append(sum(weights[mapping[t]]@(singleton_sums[g]/singleton_counts[g][:,None]-controls) for g in components))
    additive_error=float(abs(np.stack(additive)-a['full_measured_additive']).max());assert additive_error<1e-11
    raw.file.close()
    result=dict(source_sha256=meta['source_sha256'],all_original_raw_cells_visited=int(len(names)),
        feature_cells=int(feature.sum()),feature_panel_recovered_exactly=True,
        no_test_or_removed_component_singleton_in_feature_selection=True,
        training_and_test_response_rows_recovered=len(targets),response_max_absolute_error=err,
        measured_stratum_matched_additive_max_absolute_error=additive_error,
        output_basis='No PCA or learned output projection; 2000 normalized-log expression coordinates',
        penalty_choice='Fixed before sensitivity results; no test-response alpha selection',
        normalized_from_raw_counts=True)
    dump(OUT/'raw_training_boundary_validation.json',result);print(json.dumps(result),flush=True)


def direct_match(q,r):
    d=np.mean((q[:,None,:]-r[None,:,:])**2,axis=-1)
    tied=np.isclose(d,d.min(1,keepdims=True),atol=1e-12,rtol=1e-10)
    return tied/tied.sum(1,keepdims=True)


def matching_replay(data_dir):
    result={};replays=[]
    for dataset in FILES:
        f=OLD/dataset;idx=np.load(f/'split_cell_indices.npz');z=np.load(f/'split_responses.npz');meta=json.loads((f/'split_metadata.json').read_text())
        keys=json.loads((ROOT/'results/external_primary'/dataset/'keys.json').read_text());schema=json.loads((ROOT/'results/external_primary'/dataset/'score_schema.json').read_text())
        path=data_dir/FILES[dataset];assert sha(path)==keys['source_sha256'];raw=ad.read_h5ad(path,backed='r')
        names=raw.obs_names.astype(str).to_numpy();rows={v:i for i,v in enumerate(names)};arr=idx['indices'];targets=list(idx['targets']);panel=raw.var_names.get_indexer(meta['genes'])
        labels=raw.obs.perturbation.astype(str).to_numpy();stratum=raw.obs[meta['technical_stratum_column']].astype(str).to_numpy()
        assert np.array_equal(names,idx['row_cell_ids']) and targets==keys['test'] and meta['genes']==keys['genes']
        train_control=[]
        for s in meta['strata']:
            take=sorted(rows[c] for c in keys['control_partition'][s]['training'])
            train_control.append(np.asarray(normalize(raw.X[take,:])[:,panel].mean(0)).ravel())
        control=idx['stratum_allocation']/arr.shape[-1]@np.stack(train_control)
        assert np.allclose(control,z['training_control'],atol=1e-12,rtol=1e-10)
        for draw in range(200):
            assert len(np.unique(arr[draw]))==arr[draw].size
            for ti,t in enumerate(targets):
                assert np.all(labels[arr[draw,:,ti]]==t)
                for half in [0,1]: assert np.array_equal([np.sum(stratum[arr[draw,half,ti]]==s) for s in meta['strata']],idx['stratum_allocation'][ti])
        assert set(names[np.unique(arr)]).isdisjoint(c for v in keys['control_partition'].values() for c in v['training'])
        saved=pd.read_csv(f/'matched_retrieval_draws.csv');maxraw=0.;maxscore=0.;randomerr=0.
        for draw in [0,199]:
            selected=np.unique(arr[draw]);cells=normalize(raw.X[selected,:])[:,panel].toarray();lookup={int(v):i for i,v in enumerate(selected)}
            reconstructed=np.stack([np.stack([cells[[lookup[int(v)] for v in arr[draw,h,ti]]].mean(0)-control[ti] for ti in range(len(targets))]) for h in [0,1]])
            maxraw=max(maxraw,float(abs(reconstructed-z['responses'][draw]).max()))
            # Match the declared saved float32 centroid representation exactly.
            reconstructed=reconstructed.astype(np.float32).astype(float)
            for model in ['observed_split','ridge','knn']:
                q=reconstructed[0] if model=='observed_split' else z['fixed_model_responses'][:,schema['models'].index(model)]
                credit=direct_match(q,reconstructed[1]);accuracy=float(np.diag(credit).mean())
                expected=saved[(saved.draw==draw)&(saved.model==model)].iloc[0]
                null=credit[np.arange(len(targets))[None,:],idx['permutations']].mean(1)
                maxscore=max(maxscore,abs(accuracy-expected.accuracy));randomerr=max(randomerr,abs(float(null.mean())-expected.random_label_mean))
                replays.append(dict(dataset=dataset,draw=draw,model=model,accuracy=accuracy,saved_accuracy=expected.accuracy,
                                    random_label_mean=float(null.mean()),cells_per_half=int(arr.shape[-1]),candidate_count=len(targets)))
        assert maxraw<2e-7 and maxscore<1e-12 and randomerr<1e-12
        raw.file.close()
        result[dataset]=dict(all_200_splits_disjoint_and_target_strata_checked=True,genes_candidates_and_control_pool_match=True,
            raw_reconstructed_draws=[0,199],raw_centroid_max_error=maxraw,raw_paired_accuracy_max_error=maxscore,
            random_label_mean_max_error=randomerr,control_mean_max_error=float(abs(control-z['training_control']).max()),
            independent_biological_replicates=False)
    pd.DataFrame(replays).to_csv(OUT/'raw_count_matched_retrieval_replay.csv',index=False)
    dump(OUT/'matching_replay_validation.json',result);print(json.dumps(result),flush=True)


def reference_replay():
    records=[];result={}
    for dataset in FILES:
        f=ROOT/'results/external_primary'/dataset;k=json.loads((f/'keys.json').read_text());schema=json.loads((f/'score_schema.json').read_text())
        a=np.load(f/'prepared.npz');p=np.load(f/'fixed_predictions_g2000.npz');saved=np.load(f/'paired_scores_g2000.npz');ix=saved['reference_indices'];refs=a['references']
        maximum=0.;absolute=[];pairs=[]
        for draw in range(200):
            for h,pool in enumerate(k['pools']): assert len(set(ix[draw,:,h].ravel()))==ix[draw,:,h].size and set(ix[draw,:,h].ravel())<=set(pool)
        for bi,budget in enumerate(k['budgets']):
            for draw in [0,99,199]:
                ca=p['weights']@refs[ix[draw,0,:,:budget]].mean(1);cb=p['weights']@refs[ix[draw,1,:,:budget]].mean(1)
                s=np.empty_like(saved['scores'][bi,draw])
                for metric,metric_name in enumerate(schema['metrics']):
                    for mi,model in enumerate(schema['models']):
                        for ci,(u,v) in enumerate([(ca,ca),(cb,cb),(ca,cb),(cb,ca)]):
                            x=p['predictions'][:,mi]-u;y=p['observations']-v
                            if metric_name=='pearson': x=x-x.mean(1,keepdims=True);y=y-y.mean(1,keepdims=True)
                            s[:,metric,mi,ci]=(x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
                maximum=max(maximum,float(abs(s-saved['scores'][bi,draw]).max()))
                for mi,model in enumerate(schema['models']):
                    for pairing,combos in [('shared',[0,1]),('nonshared',[2,3])]:
                        records.append(dict(dataset=dataset,budget=budget,draw=draw,metric='pearson',model=model,pairing=pairing,
                            absolute_score=float(s[:,0,mi,:][:,combos].mean())))
            allscores=saved['scores'][bi,:,:,0,:,:]
            shared=allscores[...,:2].mean(-1).mean(1);nonshared=allscores[...,2:].mean(-1).mean(1)
            for mi,model in enumerate(schema['models']):
                absolute.append(dict(dataset=dataset,budget=budget,metric='pearson',model=model,
                    shared_absolute_score=shared[:,mi].mean(),nonshared_absolute_score=nonshared[:,mi].mean(),
                    absolute_score_change=(nonshared[:,mi]-shared[:,mi]).mean()))
            i=schema['models'].index('ridge');j=schema['models'].index('knn')
            pairs.append(dict(dataset=dataset,budget=budget,metric='pearson',model_i='ridge',model_j='knn',
                shared_paired_difference=(shared[:,i]-shared[:,j]).mean(),nonshared_paired_difference=(nonshared[:,i]-nonshared[:,j]).mean(),
                paired_difference_change=((nonshared[:,i]-nonshared[:,j])-(shared[:,i]-shared[:,j])).mean()))
        assert maximum<1e-12
        pd.DataFrame(absolute).to_csv(OUT/(dataset+'_reference_absolute_scores.csv'),index=False)
        pd.DataFrame(pairs).to_csv(OUT/(dataset+'_reference_model_differences.csv'),index=False)
        result[dataset]=dict(score_max_absolute_error=maximum,metrics=schema['metrics'],replayed_draws=[0,99,199],
                            budgets=k['budgets'],all_reference_sample_identity_disjointness_checked=True,
                            interpretation='Fixed predictions, targets and finite control pool; no training or biological resampling')
    pd.DataFrame(records).to_csv(OUT/'reference_absolute_replay_draws.csv',index=False)
    dump(OUT/'reference_replay_validation.json',result);print(json.dumps(result),flush=True)


def rpe1_reference_replay():
    folder=ROOT.parent/'replogle/prepared'
    manifest=json.loads((folder/'manifest.json').read_text())
    for name,expected in manifest['hashes'].items(): assert sha(folder/name)==expected
    a=np.load(folder/'arrays.npz');keys=json.loads((folder/'keys.json').read_text())
    saved=np.load(ROOT/'results/rpe1_replay/scores_k04.npz');ix=saved['reference_indices'];maximum=0.;absolute=[];pairs=[]
    for pi,pool in enumerate(['R1','R2']):
        for draw in range(200):
            for h,eligible in enumerate(keys['pools'][pool]):
                q=ix[pi,draw,:,h];assert len(set(q.ravel()))==q.size and set(q.ravel())<=set(eligible)
        for draw in [0,99,199]:
            ca=a['weights']@a['refs'][ix[pi,draw,0]].mean(1);cb=a['weights']@a['refs'][ix[pi,draw,1]].mean(1)
            scores=np.empty_like(saved['scores'][pi,draw])
            for mi,pred in enumerate([a['p1'],a['p0']]):
                for metric in [0,1]:
                    for ci,(u,v) in enumerate([(ca,ca),(cb,cb),(ca,cb),(cb,ca)]):
                        x=pred-u;y=a['y']-v
                        if metric==0:x=x-x.mean(1,keepdims=True);y=y-y.mean(1,keepdims=True)
                        scores[:,metric,mi,ci]=(x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
            maximum=max(maximum,float(abs(scores-saved['scores'][pi,draw]).max()))
        q=saved['scores'][pi,:,:,0,:,:];ss=q[...,:2].mean(-1).mean(1);ns=q[...,2:].mean(-1).mean(1)
        for mi,model in enumerate(['perturbation_mean','control_mean']):
            absolute.append(dict(dataset='rpe1',technical_pool=pool,budget=4,metric='pearson',model=model,
                shared_absolute_score=float(ss[:,mi].mean()),nonshared_absolute_score=float(ns[:,mi].mean()),
                absolute_score_change=float((ns[:,mi]-ss[:,mi]).mean())))
        pairs.append(dict(dataset='rpe1',technical_pool=pool,budget=4,metric='pearson',model_i='perturbation_mean',model_j='control_mean',
            shared_paired_difference=float((ss[:,0]-ss[:,1]).mean()),nonshared_paired_difference=float((ns[:,0]-ns[:,1]).mean()),
            paired_difference_change=float(((ns[:,0]-ns[:,1])-(ss[:,0]-ss[:,1])).mean())))
    assert maximum<1e-12
    pd.DataFrame(absolute).to_csv(OUT/'rpe1_reference_absolute_scores.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'rpe1_reference_model_differences.csv',index=False)
    result=dict(prepared_source_manifest_hashes_verified=True,score_max_absolute_error=maximum,
        technical_pools=['R1','R2'],replayed_draws=[0,99,199],budget_per_stratum_per_reference=4,
        all_200_draw_reference_membership_and_disjointness_checked=True,
        previous_complete_five_budget_replay='results/rpe1_replay/verification.json; preserved, not re-executed',
        biological_replicate_inference=False)
    dump(OUT/'rpe1_reference_replay_validation.json',result);print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data-dir',type=Path);parser.add_argument('--mode',choices=['all','sensitivity','raw','reference','rpe1'],default='all');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.mode in ['all','sensitivity']: sensitivities()
    if args.mode in ['all','raw']:
        assert args.data_dir is not None, '--data-dir needed for raw reconstruction'
        raw_boundary_replay(args.data_dir);matching_replay(args.data_dir)
    if args.mode in ['all','reference']: reference_replay()
    if args.mode in ['all','reference','rpe1']:rpe1_reference_replay()
    now=datetime.now(timezone.utc)
    dump(OUT/('execution_'+args.mode+'.json'),dict(completed_utc=now.isoformat(),completed_Asia_Shanghai=now.astimezone(ZoneInfo('Asia/Shanghai')).isoformat(),
        mode=args.mode,analysis_plan_sha256=sha(EVID/'analysis_plan.json'),script_sha256=sha(Path(__file__)),original_results_modified=False))


if __name__=='__main__':
    with threadpool_limits(limits=4): main()
