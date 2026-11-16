"""Equal-budget paired rescoring and finite-Monte-Carlo reference stability."""
from itertools import combinations
import numpy as np
from scipy.stats import beta

def similarity(x,y,metric='pearson'):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if metric=='pearson':x=x-x.mean(-1,keepdims=True);y=y-y.mean(-1,keepdims=True)
    elif metric!='cosine':raise ValueError(metric)
    norm=np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    numerator=np.einsum('...g,...g->...',x,y)
    return np.divide(numerator,norm,out=np.full_like(numerator,np.nan),where=norm>1e-12)

def score_four(predictions,y,ca,cb):
    # targets x models x genes -> targets x metrics x models x four combinations
    out=np.empty((len(y),2,predictions.shape[1],4))
    for mi,metric in enumerate(['pearson','cosine']):
        for model in range(predictions.shape[1]):
            for j,(u,v) in enumerate([(ca,ca),(cb,cb),(ca,cb),(cb,ca)]):
                out[:,mi,model,j]=similarity(predictions[:,model]-u,y-v,metric)
    return out

def coupled_samples(pools,budgets,draws,seed):
    maximum=max(budgets);rng=np.random.default_rng(seed)
    if any(len(pool)<2*maximum for pool in pools):raise ValueError('insufficient control quota')
    sample=np.empty((draws,2,len(pools),maximum),dtype=int)
    for d in range(draws):
        for s,pool in enumerate(pools):
            ix=rng.choice(np.asarray(pool),2*maximum,replace=False)
            sample[d,0,s]=ix[:maximum];sample[d,1,s]=ix[maximum:]
    return sample

def lower_probability(successes,draws,alpha):
    return float(beta.ppf(alpha,successes,draws-successes+1)) if successes else 0.

def summarize(scores,model_names,budgets,tolerance=.01,alpha=.05,probability=.95):
    # budget x draw x target x metric x model x combo
    shared=scores[...,0:2].mean(-1);nonshared=scores[...,2:4].mean(-1)
    pairs=list(combinations(range(len(model_names)),2));records=[];target_records=[]
    # Two possible selected directions, two metrics, all pairs and all budgets.
    tail_alpha=alpha/(2*2*len(pairs)*len(budgets))
    for metric,metric_name in enumerate(['pearson','cosine']):
        for i,j in pairs:
            qualified=[]
            for ki,k in enumerate(budgets):
                ds=shared[ki,:,:,metric,i]-shared[ki,:,:,metric,j]
                dn=nonshared[ki,:,:,metric,i]-nonshared[ki,:,:,metric,j]
                gs=ds.mean(1);gn=dn.mean(1)
                pos=(gs>tolerance)&(gn>tolerance);neg=(gs<-tolerance)&(gn<-tolerance)
                lp=lower_probability(int(pos.sum()),len(pos),tail_alpha)
                ln=lower_probability(int(neg.sum()),len(neg),tail_alpha)
                direction=1 if lp>=probability else -1 if ln>=probability else 0
                qualified.append(direction)
                row={'metric':metric_name,'model_i':model_names[i],'model_j':model_names[j],
                     'k_per_stratum_per_reference':k,'tolerance':tolerance,
                     'shared_advantage':float(gs.mean()),'nonshared_advantage':float(gn.mean()),
                     'advantage_change':float((gn-gs).mean()),
                     'shared_q025':float(np.quantile(gs,.025)),'shared_q975':float(np.quantile(gs,.975)),
                     'nonshared_q025':float(np.quantile(gn,.025)),'nonshared_q975':float(np.quantile(gn,.975)),
                     'delta_mcse':float((gn-gs).std(ddof=1)/np.sqrt(len(gs))),
                     'joint_positive_probability':float(pos.mean()),'joint_negative_probability':float(neg.mean()),
                     'positive_probability_lower':lp,'negative_probability_lower':ln,
                     'stable_direction':direction,'tail_alpha':tail_alpha}
                records.append(row)
                ls,us=np.quantile(ds,[.025,.975],axis=0);ln_,un=np.quantile(dn,[.025,.975],axis=0)
                ts=np.where(ls>tolerance,1,np.where(us<-tolerance,-1,0))
                tn=np.where(ln_>tolerance,1,np.where(un<-tolerance,-1,0))
                for t in range(ds.shape[1]):
                    target_records.append({'target_index':t,'metric':metric_name,'model_i':model_names[i],
                        'model_j':model_names[j],'k':k,'shared_mean':float(ds[:,t].mean()),
                        'nonshared_mean':float(dn[:,t].mean()),'shared_class':int(ts[t]),
                        'nonshared_class':int(tn[t]),'joint_stable':bool(ts[t]!=0 and ts[t]==tn[t]),
                        'stable_reversal':bool(ts[t]*tn[t]==-1)})
            candidates=[budgets[b] for b,d in enumerate(qualified) if d and all(x==d for x in qualified[b:])]
            for row in records[-len(budgets):]:row['minimum_supported_tested_budget']=min(candidates) if candidates else None
    return records,target_records

def identity_retrieval(pred,y,permutations,seed):
    # A common centering cancels in Euclidean distances; specificity comes from identity retrieval and permutation, not this subtraction.
    reference=y.mean(0);xx=pred-reference;yy=y-reference
    distance=((xx[:,None,:]-yy[None,:,:])**2).mean(-1)
    # Exact tie handling prevents identical mean predictions from gaining by row order.
    ties=np.isclose(distance,distance.min(1,keepdims=True),atol=1e-12,rtol=1e-10)
    correct=ties[np.arange(len(y)),np.arange(len(y))]/ties.sum(1)
    rng=np.random.default_rng(seed);null=[]
    for _ in range(permutations):
        perm=rng.permutation(len(y));null.append(float((ties[np.arange(len(y)),perm]/ties.sum(1)).mean()))
    return {'accuracy':float(correct.mean()),'chance':1/len(y),'permutation_mean':float(np.mean(null)),
            'permutation_q025':float(np.quantile(null,.025)),'permutation_q975':float(np.quantile(null,.975)),
            'permutation_p_descriptive':float((1+np.sum(np.asarray(null)>=correct.mean()))/(permutations+1))}
