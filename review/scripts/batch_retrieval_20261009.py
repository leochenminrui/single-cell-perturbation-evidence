"""Fixed-predictor technical batch-composition and cross-group retrieval checks."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from threadpoolctl import threadpool_limits
from analysis_extension_20261008 import allocation, retrieval

R=Path(__file__).resolve().parents[1]
E=R/'evidence/measurement_value/batch_retrieval';O=R/'results/measurement_value/batch_retrieval'
CONDITIONS=['target_specific_matched_budget','common_batch_composition','cross_batch_groups']
MODELS=['observed_split','ridge','knn']

def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def run(ds,data_dir,plan):
    start=now();f=plan['feasibility'][ds];out=O/ds;out.mkdir(exist_ok=True)
    raw=data_dir/f['raw_file'];assert sha(raw)==f['raw_source_sha256']
    keys=json.loads((R/'results/external_primary'/ds/'keys.json').read_text())
    fixed=np.load(R/'results/external_primary'/ds/'fixed_predictions_g2000.npz')
    schema=json.loads((R/'results/external_primary'/ds/'score_schema.json').read_text())
    a=ad.read_h5ad(raw,backed='r');obs=a.obs;names=obs.index.astype(str).to_numpy()
    target_names=np.asarray(f['targets']);strata=np.asarray(f['strata']);labels=obs.perturbation.astype(str).to_numpy();batch=obs[f['stratum_column']].astype(str).to_numpy()
    control_ids={c for s in strata for c in keys['control_partition'][s]['training']}
    mask=np.isin(labels,target_names)|np.isin(names,list(control_ids));original=np.flatnonzero(mask)
    X=a[original].X.tocsr().astype(np.float64);genes=a.var.index.get_indexer(keys['genes']);assert (genes>=0).all()
    assert (X.data>=0).all() and np.allclose(X.data,np.round(X.data))
    library=np.asarray(X.sum(1)).ravel();assert (library>0).all()
    panel=(sp.diags(10000/library)@X).tocsr()[:,genes];panel.data=np.log1p(panel.data);del X;a.file.close()
    local_names=names[original];local_labels=labels[original];local_batch=batch[original]
    ctl=np.isin(local_names,list(control_ids));groups=[[np.flatnonzero((local_labels==t)&(local_batch==s)) for s in strata] for t in target_names]
    counts=np.array([[len(g) for g in row] for row in groups]);expected=pd.read_csv(E/f'{ds}_target_stratum_cell_counts.csv',index_col=0)
    assert np.array_equal(counts,expected.to_numpy())
    controls=np.stack([np.asarray(panel[ctl&(local_batch==s)].mean(0)).ravel() for s in strata])
    full=np.stack([np.asarray(panel[local_labels==t].mean(0)).ravel() for t in target_names])
    err=float(abs(full-fixed['observations']).max());assert err<1e-11
    pred=(fixed['predictions']-fixed['training_control_reference'][:,None,:])[:,[schema['models'].index(m) for m in MODELS[1:]]]
    n=f['new_matched_budget_per_half'];nt=len(target_names)
    native=np.stack([allocation(c,n) for c in counts]);common=np.broadcast_to(f['common_within_allocation'],native.shape)
    cross=np.broadcast_to(np.array(f['cross_group_allocations'])[:,None,:],(2,nt,len(strata)))
    alloc=np.stack([np.stack([native,native]),np.stack([common,common]),cross])
    rng=np.random.default_rng(plan['seed']+(ds=='tian'))
    permutations=np.array([rng.permutation(nt) for _ in range(plan['permutations'])])
    indices=np.empty((3,plan['draws'],2,nt,n),np.int32)
    rows=[];target_rows=[]
    for draw in range(plan['draws']):
        shuffled=[[rng.permutation(g) for g in row] for row in groups]
        for ci,condition in enumerate(CONDITIONS):
            cent=[]
            for half in range(2):
                half_cent=[]
                for ti in range(nt):
                    pick=[]
                    for si,g in enumerate(shuffled[ti]):
                        size=int(alloc[ci,half,ti,si]);offset=int(alloc[ci,0,ti,si]) if half and ci<2 else 0
                        pick.extend(g[offset:offset+size])
                    assert len(pick)==n
                    indices[ci,draw,half,ti]=pick
                    half_cent.append(np.asarray(panel[pick].mean(0)).ravel()-alloc[ci,half,ti]@controls/n)
                cent.append(np.stack(half_cent).astype(np.float32).astype(float))
            for ti in range(nt):assert not set(indices[ci,draw,0,ti])&set(indices[ci,draw,1,ti])
            # Reciprocal directions are retained separately; their average is
            # the primary cross-group summary, not two independent experiments.
            directions=[(0,1)] if ci<2 else [(0,1),(1,0)]
            for qh,rh in directions:
                for mi,model in enumerate(MODELS):
                    query=cent[qh] if mi==0 else pred[:,mi-1]
                    dist,credit=retrieval(query,cent[rh]);null=credit[np.arange(nt)[None,:],permutations].mean(1)
                    rows.append(dict(dataset=ds,condition=condition,draw=draw,direction=f'{qh}to{rh}',model=model,
                                     n_targets=nt,cells_per_half=n,accuracy=float(np.diag(credit).mean()),
                                     random_label_mean=float(null.mean()),random_label_q025=float(np.quantile(null,.025)),random_label_q975=float(np.quantile(null,.975))))
                    for ti,t in enumerate(target_names):target_rows.append(dict(dataset=ds,condition=condition,draw=draw,direction=f'{qh}to{rh}',model=model,target=t,
                        correct_credit=float(credit[ti,ti]),nearest_targets=';'.join(target_names[credit[ti]>0]),true_distance=float(dist[ti,ti]),minimum_distance=float(dist[ti].min())))
    frame=pd.DataFrame(rows);frame.to_csv(out/'draw_results.csv',index=False);pd.DataFrame(target_rows).to_csv(out/'target_results.csv',index=False)
    sp.save_npz(out/'normalized_selected_panel.npz',panel)
    np.savez_compressed(out/'input_identity_arrays.npz',cell_ids=local_names.astype(str),original_rows=original,perturbation=local_labels.astype(str),
        stratum=local_batch.astype(str),is_training_control=ctl,genes=np.asarray(keys['genes']),targets=target_names,strata=strata,
        fixed_model_responses=pred,training_controls_by_stratum=controls,raw_libraries=library)
    np.savez_compressed(out/'sampling_indices.npz',indices=indices,allocations=alloc,permutations=permutations,conditions=np.array(CONDITIONS))
    bydraw=frame.groupby(['dataset','condition','draw','model'],sort=False)[['accuracy','random_label_mean']].mean().reset_index()
    bydraw.to_csv(out/'reciprocal_averaged_draws.csv',index=False)
    summary=[]
    for (condition,model),g in bydraw.groupby(['condition','model'],sort=False):
        summary.append(dict(dataset=ds,condition=condition,model=model,n_targets=nt,cells_per_half=n,draws=plan['draws'],accuracy_mean=g.accuracy.mean(),
            accuracy_q025=g.accuracy.quantile(.025),accuracy_q975=g.accuracy.quantile(.975),random_label_mean=g.random_label_mean.mean(),chance=1/nt,
            direction_aggregation='Average of reciprocal technical group directions' if condition=='cross_batch_groups' else 'Half0 to half1'))
    old=pd.read_csv(R/'results/measurement_value/endpoint_comparisons'/ds/'matched_retrieval_summary.csv')
    for row in old.to_dict('records'):summary.append(dict(row,condition='original_saved_budget',direction_aggregation='Original half0 to half1; preserved'))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    contrasts=[]
    for model,g in bydraw.groupby('model'):
        wide=g.pivot(index='draw',columns='condition',values='accuracy')
        for a,b in [('common_batch_composition','target_specific_matched_budget'),('cross_batch_groups','common_batch_composition')]:
            delta=wide[a]-wide[b];contrasts.append(dict(dataset=ds,model=model,comparison=a,reference=b,
                mean_accuracy_difference=float(delta.mean()),conditional_draw_q025=float(delta.quantile(.025)),conditional_draw_q975=float(delta.quantile(.975)),n_targets=nt,cells_per_half=n))
    pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False)
    record=dict(dataset=ds,started_utc=start,completed_utc=now(),plan_sha256=sha(E/'analysis_plan.json'),script_sha256=sha(__file__),
                original_observation_max_error=err,raw_source_sha256=f['raw_source_sha256'],fixed_prediction_sha256=sha(R/'results/external_primary'/ds/'fixed_predictions_g2000.npz'),
                inputs=dict(selected_cells=len(original),training_controls=int(ctl.sum()),target_cells=int((~ctl).sum()),genes=len(genes)),
                source_roles='Only test-target cells and frozen training controls were loaded. Original model predictions, genes and training choices are not changed.',
                outputs={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='execution.json'})
    (out/'execution.json').write_text(json.dumps(record,indent=2)+'\n');print(pd.DataFrame(summary).to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data-dir',required=True,type=Path);args=parser.parse_args()
    plan=json.loads((E/'analysis_plan.json').read_text())
    for name,h in plan['inputs'].items():assert sha(R/name)==h,name
    assert plan['recorded_utc']<now()
    with threadpool_limits(limits=4):
        for ds in ['norman','tian']:run(ds,args.data_dir,plan)
