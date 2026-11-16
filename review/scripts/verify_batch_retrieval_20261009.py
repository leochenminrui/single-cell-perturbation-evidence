"""Independent replay of saved technical-batch retrieval draws, without refitting.

Uses explicit cell sums and scipy's direct squared-difference distances rather
than the production retrieval algebra. Optional raw input verifies selected
representative count rows; every saved sampled index and result is checked.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

R=Path(__file__).resolve().parents[1]
E=R/'evidence/measurement_value/batch_retrieval'
O=R/'results/measurement_value/batch_retrieval'

def now(): return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def verify(ds, plan, data_dir):
    p=O/ds; f=plan['feasibility'][ds]
    with np.load(p/'input_identity_arrays.npz') as z: v={k:z[k] for k in z.files}
    with np.load(p/'sampling_indices.npz') as z: s={k:z[k] for k in z.files}
    X=sp.load_npz(p/'normalized_selected_panel.npz')
    keys=json.loads((R/'results/external_primary'/ds/'keys.json').read_text())
    pred=np.load(R/'results/external_primary'/ds/'fixed_predictions_g2000.npz')
    schema=json.loads((R/'results/external_primary'/ds/'score_schema.json').read_text())
    models=['observed_split','ridge','knn']; nt=len(v['targets']); ng=X.shape[1]
    n=f['new_matched_budget_per_half']; alloc=s['allocations']; ids=s['indices']
    assert ng==2000 and nt==f['target_count'] and ids.shape==(3,200,2,nt,n)
    assert list(v['targets'])==f['targets'] and list(v['genes'])==keys['genes']
    assert np.array_equal(v['fixed_model_responses'],(pred['predictions']-pred['training_control_reference'][:,None,:])[:,[schema['models'].index(m) for m in models[1:]]])
    expected_control={x for st in v['strata'] for x in keys['control_partition'][st]['training']}
    assert set(v['cell_ids'][v['is_training_control']])==expected_control
    assert not expected_control.intersection(v['cell_ids'][ids.ravel()])
    assert not np.any(v['is_training_control'][ids])
    assert np.array_equal(alloc.sum(axis=-1),np.full((3,2,nt),n))
    assert np.array_equal(alloc[1],np.broadcast_to(f['common_within_allocation'],(2,nt,len(v['strata']))))
    assert np.array_equal(alloc[2],np.broadcast_to(np.array(f['cross_group_allocations'])[:,None,:],alloc[2].shape))
    assert not np.any(alloc[2,0]*alloc[2,1])
    assert (ids>=0).all() and (ids<X.shape[0]).all()
    counts=pd.read_csv(E/f'{ds}_target_stratum_cell_counts.csv',index_col=0)
    representatives=[]; cmeans=[]
    for ti,t in enumerate(v['targets']):
        assert np.all(v['perturbation'][ids[:,:,:,ti]]==t)
        for si,st in enumerate(v['strata']):
            ii=np.flatnonzero((v['perturbation']==t)&(v['stratum']==st))
            assert len(ii)==counts.iloc[ti,si]
            representatives.extend([int(ii[0]),int(ii[-1])])
            assert np.array_equal((v['stratum'][ids[:,:,:,ti]]==st).sum(axis=-1),np.broadcast_to(alloc[:,:,ti,si][:,None,:],(3,200,2)))
    for st in v['strata']:
        ii=np.flatnonzero(v['is_training_control']&(v['stratum']==st))
        cmeans.append(np.asarray(X[ii].sum(axis=0)).ravel()/len(ii))
        representatives.extend([int(ii[0]),int(ii[-1])])
    cmeans=np.stack(cmeans)
    control_error=float(abs(cmeans-v['training_controls_by_stratum']).max())
    assert control_error<1e-12
    with np.load(p/'control_reference_arrays.npz') as cf:
        assert np.array_equal(cf['original_fixed_model_reference'],pred['training_control_reference'])
        expected_offsets=np.stack([[np.stack([sum(float(alloc[ci,h,ti,si])*cmeans[si] for si in range(len(cmeans)))/n for ti in range(nt)]) for h in range(2)] for ci in range(3)])
        assert np.allclose(expected_offsets,cf['observed_offsets'],rtol=0,atol=1e-12)
    diagnostic=pd.read_csv(O/'control_reference_diagnostics.csv'); diagnostic=diagnostic[diagnostic.dataset==ds]
    assert len(diagnostic)==3*2*nt
    for r in diagnostic.to_dict('records'):
        ci=list(s['conditions']).index(r['condition']); ti=list(v['targets']).index(r['target']); h=r['half']
        offset=expected_offsets[ci,h,ti]; old=pred['training_control_reference'][ti]; delta=offset-old
        metrics=dict(offset_l2=np.sqrt(sum(offset**2)),original_reference_l2=np.sqrt(sum(old**2)),difference_from_original_l2=np.sqrt(sum(delta**2)),difference_from_original_rmse=np.sqrt(sum(delta**2)/ng),difference_from_other_half_l2=np.sqrt(sum((offset-expected_offsets[ci,1-h,ti])**2)))
        for k,value in metrics.items(): assert abs(r[k]-value)<1e-11
    for ci in range(3):
        for draw in range(200):
            for ti in range(nt):
                assert len(np.unique(ids[ci,draw,:,ti]))==2*n
    raw_check=dict(performed=False,reason='No --data-dir supplied; cached normalized inputs only')
    if data_dir is not None:
        raw=data_dir/f['raw_file']; assert sha(raw)==f['raw_source_sha256']
        a=ad.read_h5ad(raw,backed='r'); rr=np.unique(representatives)
        # First and last cells in every target/stratum and training-control
        # stratum are chosen from identifiers, independently of expression.
        rawrows=v['original_rows'][rr]
        assert np.array_equal(a.obs.index.astype(str).to_numpy()[rawrows],v['cell_ids'][rr])
        z=a[rawrows].X.tocsr().astype(float); lib=np.asarray(z.sum(axis=1)).ravel()
        assert np.array_equal(lib,v['raw_libraries'][rr])
        gi=a.var.index.get_indexer(v['genes']); assert (gi>=0).all()
        direct=np.log1p(z[:,gi].toarray()*10000/lib[:,None])
        err=float(abs(direct-X[rr].toarray()).max()); assert err<1e-12
        a.file.close()
        raw_check=dict(performed=True,representative_cells=len(rr),gene_values_checked=int(direct.size),max_normalized_error=err,raw_sha256=sha(raw))
    target=pd.read_csv(p/'target_results.csv')
    results=pd.read_csv(p/'draw_results.csv')
    bytarget=target.groupby(['condition','draw','direction','model'],sort=False)
    saved=results.set_index(['condition','draw','direction','model'])
    rebuilt=[]; max_distance=0.; max_reference_shift_invariance_error=0.
    for ci,condition in enumerate(s['conditions']):
        for draw in range(200):
            cent=[]
            for half in range(2):
                uncentered=np.stack([np.asarray(X[ii].sum(axis=0)).ravel()/n for ii in ids[ci,draw,half]])
                offset=np.einsum('ts,sg->tg',alloc[ci,half],cmeans)/n
                mean=uncentered-offset
                if ci==1:
                    assert np.all(offset==offset[0])
                    # Identical control offsets cancel from observed distances
                    # before the documented float32 centroid serialization.
                    if half==0: raw_query,centered_query=uncentered,mean
                    else:
                        delta=float(abs(cdist(raw_query,uncentered,'sqeuclidean')/ng-cdist(centered_query,mean,'sqeuclidean')/ng).max())
                        max_reference_shift_invariance_error=max(max_reference_shift_invariance_error,delta)
                        assert delta<1e-12
                cent.append(mean.astype(np.float32).astype(float))
            for qh,rh in ([(0,1)] if ci<2 else [(0,1),(1,0)]):
                direction=f'{qh}to{rh}'
                for mi,model in enumerate(models):
                    query=cent[qh] if mi==0 else v['fixed_model_responses'][:,mi-1]
                    dist=cdist(query,cent[rh],metric='sqeuclidean')/ng
                    ties=np.isclose(dist,dist.min(axis=1)[:,None],rtol=1e-10,atol=1e-12)
                    credits=ties/ties.sum(axis=1)[:,None]
                    correct=np.diag(credits); null=credits[np.arange(nt)[None,:],s['permutations']].mean(axis=1)
                    expected=bytarget.get_group((condition,draw,direction,model)).set_index('target').loc[v['targets']]
                    assert np.allclose(correct,expected.correct_credit,rtol=0,atol=1e-12)
                    assert np.allclose(dist.diagonal(),expected.true_distance,rtol=0,atol=1e-11)
                    assert np.allclose(dist.min(axis=1),expected.minimum_distance,rtol=0,atol=1e-11)
                    assert [';'.join(v['targets'][r]) for r in ties]==list(expected.nearest_targets)
                    max_distance=max(max_distance,float(abs(dist.diagonal()-expected.true_distance).max()),float(abs(dist.min(axis=1)-expected.minimum_distance).max()))
                    row=saved.loc[(condition,draw,direction,model)]
                    metrics=dict(accuracy=correct.mean(),random_label_mean=null.mean(),random_label_q025=np.quantile(null,.025),random_label_q975=np.quantile(null,.975))
                    for key,value in metrics.items(): assert abs(float(row[key])-value)<1e-12,(key,value,row[key])
                    rebuilt.append(dict(dataset=ds,condition=condition,draw=draw,model=model,accuracy=correct.mean(),random_label_mean=null.mean()))
    rebuilt=pd.DataFrame(rebuilt).groupby(['dataset','condition','draw','model'],sort=False).mean().reset_index()
    original=pd.read_csv(p/'reciprocal_averaged_draws.csv')
    order=['dataset','condition','draw','model']
    pd.testing.assert_frame_equal(rebuilt.sort_values(order).reset_index(drop=True),original.sort_values(order).reset_index(drop=True),check_exact=False,atol=1e-12,rtol=0)
    summary=pd.read_csv(p/'summary.csv')
    for (condition,model),g in rebuilt.groupby(['condition','model']):
        r=summary[(summary.condition==condition)&(summary.model==model)].iloc[0]
        for key,value in dict(accuracy_mean=g.accuracy.mean(),accuracy_q025=g.accuracy.quantile(.025),accuracy_q975=g.accuracy.quantile(.975),random_label_mean=g.random_label_mean.mean()).items():
            assert abs(r[key]-value)<1e-12
    previous=pd.read_csv(R/'results/measurement_value/endpoint_comparisons'/ds/'matched_retrieval_summary.csv')
    pd.testing.assert_frame_equal(summary[summary.condition=='original_saved_budget'][previous.columns].reset_index(drop=True),previous,check_exact=False,rtol=0,atol=1e-12)
    for r in pd.read_csv(p/'contrasts.csv').to_dict('records'):
        w=rebuilt[rebuilt.model==r['model']].pivot(index='draw',columns='condition',values='accuracy'); d=w[r['comparison']]-w[r['reference']]
        assert abs(d.mean()-r['mean_accuracy_difference'])<1e-12
        assert abs(d.quantile(.025)-r['conditional_draw_q025'])<1e-12
        assert abs(d.quantile(.975)-r['conditional_draw_q975'])<1e-12
    return dict(dataset=ds,targets=nt,genes=ng,cells_per_half=n,draws=200,condition_direction_model_rows=len(results),per_target_distance_rows=len(target),
        saved_cell_indices_checked=int(ids.size),control_mean_max_error=control_error,direct_distance_max_error=max_distance,
        common_reference_distance_invariance_max_error=max_reference_shift_invariance_error,raw_check=raw_check,
        fixed_predictors_unchanged=True,all_original_targets_retained=True,all_index_budget_stratum_disjointness_checks=True,
        reciprocal_averaging_verified=True,permutation_reference_verified=True,original_budget_summary_preserved=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--data-dir',type=Path); args=parser.parse_args()
    started=now(); plan=json.loads((E/'analysis_plan.json').read_text())
    for name,h in plan['inputs'].items(): assert sha(R/name)==h,name
    with threadpool_limits(limits=4): results=[verify(ds,plan,args.data_dir) for ds in ['norman','tian']]
    report=dict(status='passed',started_utc=started,completed_utc=now(),verification_script_sha256=sha(__file__),plan_sha256=sha(E/'analysis_plan.json'),datasets=results,
        scope='Conditional technical sampling replay only; no refitting, biological replication, or new source evidence.')
    (O/'verification.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
