"""Frozen lightweight-model validation on independent public experimental sources."""
from pathlib import Path
from datetime import datetime,timezone
import argparse, hashlib, itertools, json, warnings, shutil
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from paired_reference import score_four,coupled_samples,summarize,identity_retrieval,similarity

ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'config/external_validation.json').read_text())
FIT_VERSION='v1'

def dump(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def order(names,salt):
    return sorted(names,key=lambda t:hashlib.sha256(f'{CFG["seed"]}:{salt}:{t}'.encode()).hexdigest())
def dense(x):return x.toarray() if sp.issparse(x) else np.asarray(x)

def prepare(name):
    setup=CFG['datasets'][name];out=ROOT/'results/external'/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'prepared.npz').exists():return out
    raw=ROOT/'data'/setup['file'];retrieval=json.loads((ROOT/'evidence'/f'{setup["file"]}.retrieval.json').read_text())
    assert sha(raw)==retrieval['sha256']
    a=ad.read_h5ad(raw);obs=a.obs.copy();genes=np.asarray(a.var_names,dtype=str)
    assert obs.index.is_unique and a.var_names.is_unique
    labels=obs.perturbation.astype(str).to_numpy();stratum=obs[setup['stratum']].astype(str).to_numpy()
    strata=sorted(set(stratum));bindex=np.array([strata.index(b) for b in stratum])
    counts=pd.Series(labels).value_counts();eligible=sorted(t for t in counts.index if t!='control' and counts[t]>=CFG['minimum_target_cells'])
    excluded=[{'target':t,'reason':'fewer_than_30_cells','n_cells':int(counts[t])} for t in counts.index if t!='control' and t not in eligible]
    if name=='norman':
        single={t for t in eligible if '_' not in t};double=[]
        for t in eligible:
            if '_' in t:
                if len(t.split('_'))==2 and set(t.split('_'))<=single:double.append(t)
                else:excluded.append({'target':t,'reason':'constituent_not_eligible_in_training','n_cells':int(counts[t])})
        ordered=order(double,name);n=len(ordered);train=sorted(single|set(ordered[:int(.6*n)]));val=ordered[int(.6*n):int(.8*n)];test=ordered[int(.8*n):]
        constituents=sorted(single)
    else:
        possible=[t for t in eligible if t in set(genes)]
        excluded.extend({'target':t,'reason':'target_gene_not_in_expression_matrix','n_cells':int(counts[t])} for t in eligible if t not in possible)
        ordered=order(possible,name);n=len(ordered);train=ordered[:int(.6*n)];val=ordered[int(.6*n):int(.8*n)];test=ordered[int(.8*n):]
        constituents=None
    targets=train+val+test;assert len(set(targets))==len(targets) and len(test)>=10
    ctl_train=[];ctl_score=[];ctl_audit=[];controls_by_stratum={}
    byid={str(s):i for i,s in enumerate(obs.index)}
    for s,b in enumerate(strata):
        ids=order(obs.index[(labels=='control')&(bindex==s)].astype(str).tolist(),name+':control:'+b)
        n=len(ids);parts=[ids[:n//4],ids[n//4:3*n//4],ids[3*n//4:]]
        for acc,part in zip([ctl_train,ctl_score,ctl_audit],parts):acc.extend(byid[i] for i in part)
        controls_by_stratum[b]={key:part for key,part in zip(['training','scoring','audit'],parts)}
    training=np.isin(labels,train);training[ctl_train]=True
    X=a.X.tocsr().astype(np.float64) if sp.issparse(a.X) else sp.csr_matrix(a.X,dtype=float)
    assert np.isfinite(X.data).all() and (X.data>=0).all() and np.allclose(X.data,np.round(X.data))
    libraries=np.asarray(X.sum(1)).ravel();assert np.all(libraries>0)
    X=sp.diags(CFG['normalization_total']/libraries)@X;X.data=np.log1p(X.data);X=X.tocsr()
    tr=X[training];mean=np.asarray(tr.mean(0)).ravel();variance=np.maximum(np.asarray(tr.power(2).mean(0)).ravel()-mean**2,0)
    ranked=sorted(range(len(genes)),key=lambda j:(-variance[j],genes[j]))[:max(CFG['panel_sizes'])]
    assert variance[ranked[-1]]>0
    # Full-gene training-target pseudobulks define gene features without test expression.
    target_rows=[np.flatnonzero(labels==t) for t in targets]
    train_full=np.stack([np.asarray(X[ix].mean(0)).ravel() for ix in target_rows[:len(train)]])
    ctl_full=np.asarray(X[ctl_train].mean(0)).ravel()
    if name=='norman':features=np.array([[float(g in t.split('_')) for g in constituents] for t in targets])
    else:
        gene_by_condition=train_full.T
        gene_by_condition=gene_by_condition-gene_by_condition.mean(1,keepdims=True)
        gene_basis=PCA(n_components=min(CFG['gene_feature_components'],len(train)-1),svd_solver='full')
        gene_features=gene_basis.fit_transform(gene_by_condition)
        feature_index=[list(genes).index(t) for t in targets]
        features=np.column_stack([gene_features[feature_index],ctl_full[feature_index]])
        np.savez_compressed(out/'gene_feature_basis.npz',components=gene_basis.components_,mean=gene_basis.mean_)
    panel=np.array(sorted(ranked));Z=dense(X[:,panel]);del X,tr,a
    weights=[];y=[]
    for ix in target_rows:
        c=np.bincount(bindex[ix],minlength=len(strata));weights.append(c/c.sum());y.append(Z[ix].mean(0))
    weights=np.array(weights);y=np.array(y)
    ctrlmeans=np.stack([Z[np.intersect1d(ctl_train,np.flatnonzero(bindex==s))].mean(0) for s in range(len(strata))])
    pertmeans=np.stack([Z[np.flatnonzero(np.isin(labels,train+val)&(bindex==s))].mean(0) for s in range(len(strata))])
    p0=weights@ctrlmeans;p1=weights@pertmeans
    auditmeans=np.stack([Z[np.intersect1d(ctl_audit,np.flatnonzero(bindex==s))].mean(0) for s in range(len(strata))])
    refs=Z[ctl_score];pool_strata=bindex[ctl_score]
    pools=[np.flatnonzero(pool_strata==s).tolist() for s in range(len(strata))]
    feasible=[k for k in CFG['budgets'] if all(len(pool)>=2*k for pool in pools)]
    assert len(feasible)>=3
    mask1000=np.isin(panel,ranked[:1000])
    np.savez_compressed(out/'prepared.npz',y=y,p0=p0,p1=p1,features=features,weights=weights,
                        references=refs,audit_reference=weights@auditmeans,panel1000=mask1000)
    keys={'dataset':name,'source_sha256':retrieval['sha256'],'raw_cells':len(obs),'raw_genes':len(genes),
          'targets':targets,'train':train,'validation':val,'test':test,'genes':genes[panel].tolist(),
          'strata':strata,'reference_cell_ids':obs.index[ctl_score].astype(str).tolist(),'pools':pools,
          'control_partition':controls_by_stratum,'budgets':feasible,'task':setup['task'],
          'feature_definition':setup['features'],'excluded':excluded,
          'target_cell_ids':{t:obs.index[ix].astype(str).tolist() for t,ix in zip(targets,target_rows)},
          'input_config_sha256':sha(ROOT/'config/external_validation.json'),
          'no_test_expression_used_for_fitting':True,'created_utc':datetime.now(timezone.utc).isoformat()}
    dump(out/'keys.json',keys)
    print(name,'prepared',len(train),len(val),len(test),'targets;',len(ctl_score),'scoring controls',flush=True)
    return out

def fit_and_score(out):
    keys=json.loads((out/'keys.json').read_text());data=np.load(out/'prepared.npz');nt=len(keys['train']);nv=len(keys['validation'])
    train=np.arange(nt);val=np.arange(nt,nt+nv);test=np.arange(nt+nv,len(keys['targets']));tv=np.r_[train,val]
    scaler=StandardScaler().fit(data['features'][train]);features=scaler.transform(data['features'])
    fitting=[];models=['control_mean','perturbation_mean','ridge','knn','mlp']
    for panel_size in CFG['panel_sizes']:
        mask=data['panel1000'] if panel_size==1000 else np.ones(len(keys['genes']),bool)
        yy=data['y'][:,mask];p0=data['p0'][:,mask];p1=data['p1'][:,mask];response=yy-p0
        basis=PCA(n_components=min(CFG['response_components'],len(train)-1),svd_solver='full').fit(response[train])
        latent=basis.transform(response);preds=[p0[test],p1[test]]
        for model in models[2:]:
            candidates=[]
            if model=='ridge':settings=[{'alpha':a} for a in CFG['ridge_alphas']]
            elif model=='knn':settings=[{'n_neighbors':k,'weights':'distance'} for k in CFG['knn_neighbors']]
            else:settings=[{'hidden_layer_sizes':tuple(h),'alpha':a,'solver':CFG.get('mlp_solver','lbfgs'),'max_iter':CFG['mlp_max_iterations'],
                           **CFG.get('mlp_optimizer_options',{}),
                           'random_state':CFG['seed']} for h,a in itertools.product(CFG['mlp_architectures'],CFG['mlp_alphas'])]
            for params in settings:
                reg={'ridge':Ridge,'knn':KNeighborsRegressor,'mlp':MLPRegressor}[model](**params)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always');reg.fit(features[train],latent[train])
                estimate=basis.inverse_transform(reg.predict(features[val]));error=float(np.mean((estimate-response[val])**2))
                candidates.append((error,params))
                fitting.append({'panel':panel_size,'model':model,'params':params,'validation_mse':error,
                                'warnings':[str(w.message) for w in caught],
                                'iterations':int(reg.n_iter_) if model=='mlp' else None,
                                'training_loss':float(reg.loss_) if model=='mlp' else None})
                if FIT_VERSION=='v2' and caught:raise RuntimeError(f'{model} fit warning: {[str(w.message) for w in caught]}')
            _,best=min(candidates,key=lambda pair:pair[0]);reg={'ridge':Ridge,'knn':KNeighborsRegressor,'mlp':MLPRegressor}[model](**best)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');reg.fit(features[tv],latent[tv])
            fitted=basis.inverse_transform(reg.predict(features[test]));preds.append(p0[test]+fitted)
            fitting.append({'panel':panel_size,'model':model,'selected':best,'refit_warnings':[str(w.message) for w in caught]})
            if FIT_VERSION=='v2' and caught:raise RuntimeError(f'{model} refit warning: {[str(w.message) for w in caught]}')
            if model=='ridge':np.savez_compressed(out/f'ridge_parameters_g{panel_size}.npz',coef=reg.coef_,intercept=reg.intercept_)
            if model=='mlp':np.savez_compressed(out/f'mlp_parameters_g{panel_size}.npz',**{f'weight_{i}':v for i,v in enumerate(reg.coefs_)},**{f'bias_{i}':v for i,v in enumerate(reg.intercepts_)})
        pred=np.stack(preds,axis=1);y=yy[test];w=data['weights'][test];refs=data['references'][:,mask]
        np.savez_compressed(out/f'fixed_predictions_g{panel_size}.npz',predictions=pred,observations=y,weights=w,
            audit_reference=data['audit_reference'][test][:,mask],training_control_reference=p0[test],
            feature_scaler_mean=scaler.mean_,feature_scaler_scale=scaler.scale_,
            response_basis=basis.components_,response_center=basis.mean_,fitted_model_features=features[tv],fitted_model_responses=latent[tv])
        sample=coupled_samples(keys['pools'],keys['budgets'],CFG['draws'],CFG['seed'])
        scores=np.empty((len(keys['budgets']),CFG['draws'],len(test),2,len(models),4))
        for ki,k in enumerate(keys['budgets']):
            for d in range(CFG['draws']):
                ca=w@refs[sample[d,0,:,:k]].mean(1);cb=w@refs[sample[d,1,:,:k]].mean(1)
                scores[ki,d]=score_four(pred,y,ca,cb)
            print(keys['dataset'],panel_size,'genes k=',k,'scored',flush=True)
        assert np.isfinite(scores).all()
        np.savez_compressed(out/f'paired_scores_g{panel_size}.npz',scores=scores,reference_indices=sample)
        for tolerance in CFG['tolerances']:
            summary,targetsummary=summarize(scores,models,keys['budgets'],tolerance)
            pd.DataFrame(summary).to_csv(out/f'global_comparisons_g{panel_size}_tol{tolerance:g}.csv',index=False)
            frame=pd.DataFrame(targetsummary);frame['target']=frame.target_index.map(dict(enumerate(keys['test'])))
            frame.to_csv(out/f'target_comparisons_g{panel_size}_tol{tolerance:g}.csv',index=False)
        retrieval=[];absolute=[]
        for mi,model in enumerate(models):
            # Remove the declared stratum-matched training-control offset before identity checks.
            r=identity_retrieval(pred[:,mi]-p0[test],y-p0[test],CFG['permutations'],CFG['seed'])
            retrieval.append({'model':model,**r})
            for metric,met in enumerate(['pearson','cosine']):
                a=data['audit_reference'][test][:,mask]
                direct=similarity(pred[:,mi]-a,y-a,met)
                for ki,k in enumerate(keys['budgets']):
                    for arm,combos in [('shared',[0,1]),('nonshared',[2,3])]:
                        s=scores[ki,:,:,metric,mi][:,:,combos].mean(-1).mean(1)
                        absolute.append({'model':model,'metric':met,'k':k,'arm':arm,'mean':float(s.mean()),
                                         'q025':float(np.quantile(s,.025)),'q975':float(np.quantile(s,.975)),
                                         'heldout_large_reference_score':float(direct.mean())})
        pd.DataFrame(retrieval).to_csv(out/f'identity_retrieval_g{panel_size}.csv',index=False)
        pd.DataFrame(absolute).to_csv(out/f'absolute_scores_g{panel_size}.csv',index=False)
    dump(out/'fitting.json',fitting)
    dump(out/'score_schema.json',{'axes':['budget','draw','test_target','metric','model','combo'],
        'models':models,'metrics':['pearson','cosine'],'combos':['AA','BB','AB','BA'],
        'targets':keys['test'],'budgets':keys['budgets'],'reference_sampling':'nested prefixes of disjoint A/B groups; coupled budgets',
        'source_keys':'keys.json','completed_utc':datetime.now(timezone.utc).isoformat()})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['norman','tian']);p.add_argument('--version',choices=['v1','v2'],default='v2');a=p.parse_args()
    FIT_VERSION=a.version
    if a.version=='v2':
        CFG=json.loads((ROOT/'config/external_validation_v2.json').read_text())
        out=ROOT/'results/external_v2'/a.dataset;out.mkdir(parents=True,exist_ok=True)
        for source in ['prepared.npz','keys.json','gene_feature_basis.npz']:
            original=ROOT/'results/external'/a.dataset/source
            if original.exists() and not (out/source).exists():shutil.copy2(original,out/source)
        assert (out/'prepared.npz').exists()
    else:out=prepare(a.dataset)
    with threadpool_limits(limits=4):fit_and_score(out)
