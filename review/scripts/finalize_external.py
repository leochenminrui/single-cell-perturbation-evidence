"""Publish converged prespecified models; preserve failed network attempts separately."""
from pathlib import Path
import itertools,json,shutil
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parents[1]
for dataset in ['norman','tian']:
    source=R/'results/external'/dataset;out=R/'results/external_primary'/dataset;out.mkdir(parents=True,exist_ok=True)
    keys=json.loads((source/'keys.json').read_text());schema=json.loads((source/'score_schema.json').read_text());models=schema['models'][:4]
    for filename in ['keys.json','prepared.npz','fitting.json','gene_feature_basis.npz']:
        if (source/filename).exists():shutil.copy2(source/filename,out/filename)
    schema.update(models=models,excluded_model='MLP: failed numerical convergence; details in original fitting.json and optimizer amendment',family_size_retained=200)
    (out/'score_schema.json').write_text(json.dumps(schema,indent=2)+'\n')
    for G in [1000,2000]:
        p=dict(np.load(source/f'fixed_predictions_g{G}.npz'));p['predictions']=p['predictions'][:,:4]
        np.savez_compressed(out/f'fixed_predictions_g{G}.npz',**p)
        s=np.load(source/f'paired_scores_g{G}.npz');scores=s['scores'][:,:,:,:,:4,:]
        np.savez_compressed(out/f'paired_scores_g{G}.npz',scores=scores,reference_indices=s['reference_indices'])
        for model in ['ridge']:
            shutil.copy2(source/f'{model}_parameters_g{G}.npz',out/f'{model}_parameters_g{G}.npz')
        for path in source.glob(f'*g{G}*.csv'):
            frame=pd.read_csv(path)
            if 'model' in frame:frame=frame[frame.model.isin(models)]
            else:frame=frame[frame.model_i.isin(models)&frame.model_j.isin(models)]
            frame.to_csv(out/path.name,index=False)
        # Preserve exactly coupled draw differences when budgets are compared.
        sh=scores[...,0:2].mean(-1);ns=scores[...,2:4].mean(-1)
        rows=[];signalrows=[]
        signal=np.linalg.norm(p['observations']-p['audit_reference'],axis=1)/np.sqrt(G)
        quartiles=pd.qcut(signal,q=4,labels=False,duplicates='drop')
        pd.DataFrame({'target':keys['test'],'observed_response_rms':signal,'signal_quartile':quartiles+1}).to_csv(out/f'signal_strata_g{G}.csv',index=False)
        for i,j in itertools.combinations(range(4),2):
            for mi,metric in enumerate(['pearson','cosine']):
                for arm,values in [('shared',sh),('nonshared',ns)]:
                    adv=values[:,:,:,mi,i]-values[:,:,:,mi,j]
                    global_draws=adv.mean(2)
                    for b in range(1,len(keys['budgets'])):
                        diff=global_draws[b]-global_draws[b-1];q=np.quantile(diff,[.025,.975])
                        rows.append(dict(model_i=models[i],model_j=models[j],metric=metric,arm=arm,k0=keys['budgets'][b-1],k1=keys['budgets'][b],mean=float(diff.mean()),q025=q[0],q975=q[1],mcse=diff.std(ddof=1)/np.sqrt(len(diff))))
                    for b,k in enumerate(keys['budgets']):
                        for q in np.unique(quartiles):
                            v=adv[b][:,quartiles==q].mean(1);bounds=np.quantile(v,[.025,.975])
                            signalrows.append(dict(model_i=models[i],model_j=models[j],metric=metric,arm=arm,k=k,signal_quartile=int(q)+1,n_targets=int(np.sum(quartiles==q)),mean=v.mean(),q025=bounds[0],q975=bounds[1]))
        pd.DataFrame(rows).to_csv(out/f'coupled_budget_differences_g{G}.csv',index=False)
        pd.DataFrame(signalrows).to_csv(out/f'signal_stratum_advantages_g{G}.csv',index=False)
        targets=pd.read_csv(out/f'target_comparisons_g{G}_tol0.01.csv')
        targets['unresolved']=~(targets.joint_stable|targets.stable_reversal)
        summary=targets.groupby(['metric','model_i','model_j','k']).agg(n_targets=('target','size'),joint_stable=('joint_stable','sum'),stable_reversal=('stable_reversal','sum'),unresolved=('unresolved','sum')).reset_index()
        summary.to_csv(out/f'target_classification_summary_g{G}.csv',index=False)
    print(dataset,'primary results finalized')
