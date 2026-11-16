"""Known-truth reference-scoring simulation with distinct development/confirmation grids."""
from pathlib import Path
import argparse,itertools,json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from paired_reference import similarity,lower_probability

ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'config/simulation.json').read_text())

def colored(rng,shape,rho):
    z=rng.normal(size=shape);out=np.empty_like(z);out[...,0]=z[...,0]
    for g in range(1,shape[-1]):out[...,g]=rho*out[...,g-1]+np.sqrt(1-rho*rho)*z[...,g]
    return out

def orthogonal(error,truth):
    # Orthogonality in centered gene space fixes ideal Pearson quality independently of alignment.
    x=truth-truth.mean(-1,keepdims=True);e=error-error.mean(-1,keepdims=True)
    e-=((e*x).sum(-1)/(x*x).sum(-1))[...,None]*x
    return e/(np.linalg.norm(e,axis=-1)[...,None]+1e-15)*np.linalg.norm(x,axis=-1)[...,None]

def draw_scores(pred,y,controls,samples,k):
    ca=controls[samples[:,0,:k]].mean(1)[:,None,:]
    cb=controls[samples[:,1,:k]].mean(1)[:,None,:]
    scores=np.empty((len(samples),len(y),2,2,4))
    for mi,met in enumerate(['pearson','cosine']):
        for model in range(2):
            for ci,(u,v) in enumerate([(ca,ca),(cb,cb),(ca,cb),(cb,ca)]):
                scores[:,:,mi,model,ci]=similarity(pred[None,:,model]-u,y[None]-v,met)
    return scores

def run(phase):
    seed=CFG[f'{phase}_seed'];reps=CFG[f'{phase}_replicates_per_setting'];out=ROOT/'results/simulation'/phase;out.mkdir(parents=True,exist_ok=True)
    settings=list(itertools.product(CFG['scenarios'],CFG[f'{phase}_signal'],CFG[f'{phase}_ar1'],CFG['pool_sizes']))
    all_rows=[];all_details=[]
    for setting,(scenario,signal,rho,N) in enumerate(settings):
        path=out/f'setting_{setting:02d}.csv'
        if path.exists():
            all_rows.extend(pd.read_csv(path).to_dict('records'));continue
        rows=[];details=[]
        for rep in range(reps):
            rng=np.random.default_rng(np.random.SeedSequence([seed,setting,rep]));T=CFG['targets'];G=CFG['genes']
            controls=colored(rng,(N,G),rho)
            common=colored(rng,(1,G),rho)*signal
            specific=colored(rng,(T,G),rho)*signal
            truth=common+specific+.3*signal
            y=truth+colored(rng,(T,G),rho)*CFG['observation_noise_sd']
            errors=colored(rng,(2,T,G),rho)
            if scenario=='reference_dependent':errors[1]=np.broadcast_to(controls[:max(2,N//8)].mean(0),(T,G)).copy()
            ratios=CFG['near_tie_error_ratios'] if scenario=='near_tie' else CFG['separated_error_ratios']
            p1=truth+ratios[0]*orthogonal(errors[0],truth)
            p0=truth+ratios[1]*orthogonal(errors[1],truth)
            if scenario=='common_only':p0=np.broadcast_to(common,truth.shape).copy()
            pred=np.stack([p1,p0],axis=1)
            oracle=np.stack([similarity(pred[:,0],truth,met)-similarity(pred[:,1],truth,met) for met in ['pearson','cosine']],axis=1).mean(0)
            # A/B groups are disjoint prefixes of the same random permutation at every budget.
            D=CFG['calibration_draws'];V=CFG['validation_draws'];maximum=max(CFG['budgets'])
            sample=np.empty((D+V,2,maximum),int)
            for d in range(D+V):
                ix=rng.choice(N,2*maximum,replace=False);sample[d,0]=ix[:maximum];sample[d,1]=ix[maximum:]
            stored=[]
            for ki,k in enumerate(CFG['budgets']):
                scores=draw_scores(pred,y,controls,sample,k)
                shared=scores[...,0:2].mean(-1);non=scores[...,2:4].mean(-1)
                ds=shared[:,:,:,0]-shared[:,:,:,1];dn=non[:,:,:,0]-non[:,:,:,1]
                # Preserve global paired draw advantages; target arrays for the first realization of every cell.
                stored.append(np.stack([ds.mean(1),dn.mean(1)],axis=-1))
                for mi,met in enumerate(['pearson','cosine']):
                    gs=ds[:, :,mi].mean(1);gn=dn[:,:,mi].mean(1);tau=CFG['tolerance']
                    jointpos=(gs>tau)&(gn>tau);jointneg=(gs<-tau)&(gn<-tau)
                    tail=CFG['family_error']/(2*2*len(CFG['budgets']))
                    lowerp=lower_probability(int(jointpos[:D].sum()),D,tail);lowern=lower_probability(int(jointneg[:D].sum()),D,tail)
                    decision=1 if lowerp>=.95 else -1 if lowern>=.95 else 0
                    ideal_direction=int(np.sign(oracle[mi])) if abs(oracle[mi])>tau else 0
                    for arm,values in [('shared',gs),('nonshared',gn)]:
                        q=np.quantile(values[:D],[.025,.975]);mean=float(values[:D].mean())
                        mean_direction=int(np.sign(mean)) if abs(mean)>tau else 0
                        rows.append({'phase':phase,'setting':setting,'scenario':scenario,'signal':signal,'rho':rho,'pool_size':N,'replicate':rep,
                            'k':k,'metric':met,'arm':arm,'ideal_advantage':float(oracle[mi]),'ideal_direction':ideal_direction,
                            'estimated_advantage':mean,'bias':mean-float(oracle[mi]),'mean_direction':mean_direction,
                            'mean_wrong_direction':bool(mean_direction!=0 and mean_direction!=ideal_direction),
                            'reference_interval_covers_ideal':bool(q[0]<=oracle[mi]<=q[1]),
                            'joint_stable_direction':decision,'joint_wrong_direction':bool(decision!=0 and decision!=ideal_direction),
                            'resolved':bool(decision),'positive_probability_lower':lowerp,'negative_probability_lower':lowern,
                            'heldout_joint_probability':float((jointpos if decision==1 else jointneg)[D:].mean()) if decision else None,
                            'q025':float(q[0]),'q975':float(q[1])})
                if rep==0:
                    details.append({'k':k,'mean_shared':shared[:D].mean((0,1)).tolist(),'mean_nonshared':non[:D].mean((0,1)).tolist()})
            np.savez_compressed(out/f'draws_setting{setting:02d}_rep{rep:03d}.npz',
                global_paired_advantages=np.stack(stored),reference_indices=sample,
                ideal_advantage=oracle,controls=controls,predictions=pred,observations=y,true_response=truth)
        pd.DataFrame(rows).to_csv(path,index=False);all_rows.extend(rows)
        (out/f'example_setting{setting:02d}.json').write_text(json.dumps(details,indent=2)+'\n')
        print(phase,setting+1,'/',len(settings),scenario,signal,rho,N,flush=True)
    frame=pd.DataFrame(all_rows);frame.to_csv(out/'all_results.csv',index=False)
    grouping=['phase','scenario','signal','rho','pool_size','k','metric','arm']
    summary=frame.groupby(grouping,dropna=False).agg(replicates=('replicate','size'),mean_bias=('bias','mean'),
        mean_wrong_rate=('mean_wrong_direction','mean'),resolved_fraction=('resolved','mean'),
        joint_wrong_rate=('joint_wrong_direction','mean'),ideal_interval_coverage=('reference_interval_covers_ideal','mean'),
        heldout_joint_probability=('heldout_joint_probability','mean')).reset_index()
    summary.to_csv(out/'summary.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['development','confirmation']);a=p.parse_args()
    with threadpool_limits(limits=2):run(a.phase)
