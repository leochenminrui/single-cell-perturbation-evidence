"""Exact finite-pool checks, score invariants, and a constructive counterexample."""
from pathlib import Path
import itertools,json,sys
import numpy as np
from scipy.stats import binom
from paired_reference import score_four,coupled_samples,lower_probability,similarity

ROOT=Path(__file__).resolve().parents[1]
rng=np.random.default_rng(771)
checks=[]
def check(name,condition,value=None):
    assert condition,name
    checks.append({'check':name,'passed':True,'value':value})

G=5;N=6;k=2;z=rng.normal(size=(N,G));z-=z.mean(0);p=rng.normal(size=(2,G));y=rng.normal(size=G)
refs=[]
for a in itertools.combinations(range(N),k):
    for b in itertools.combinations([j for j in range(N) if j not in a],k):refs.append((z[list(a)].mean(0),z[list(b)].mean(0)))
a,b=np.array(refs).transpose(1,0,2);S=np.cov(z,rowvar=False);V=(1/k-1/N)*S;C=-S/N
check('finite_pool_variance',np.allclose(a.T@a/len(a),V,atol=1e-12))
check('disjoint_cross_covariance',np.allclose(a.T@b/len(a),C,atol=1e-12))
for H in [np.eye(G),np.eye(G)-np.ones((G,G))/G]:
    bilinear=lambda x,v:np.einsum('dg,gh,dh->d',x,H,v)
    for pi in p:
        shared=(bilinear(pi-a,y-a)+bilinear(pi-b,y-b))/2
        non=(bilinear(pi-a,y-b)+bilinear(pi-b,y-a))/2
        check('bilinear_pointwise_identity',np.allclose(shared-non,bilinear(a-b,a-b)/2,atol=1e-12))
        check('shared_numerator_expectation',np.allclose(shared.mean(),pi@H@y+np.trace(H@V),atol=1e-12))
        check('nonshared_numerator_expectation',np.allclose(non.mean(),pi@H@y+np.trace(H@C),atol=1e-12))
    distance=lambda x,v:np.sum((x-v)**2,axis=-1)
    for pi in p:
        ds=(distance(pi-a,y-a)+distance(pi-b,y-b))/2
        dn=(distance(pi-a,y-b)+distance(pi-b,y-a))/2
        check('squared_distance_pointwise_identity',np.allclose(dn-ds,np.sum((a-b)**2,axis=1),atol=1e-12))

pred=rng.normal(size=(4,3,7));obs=rng.normal(size=(4,7));ca=rng.normal(size=(4,7));cb=rng.normal(size=(4,7))
x=score_four(pred,obs,ca,cb);sw=score_four(pred,obs,cb,ca)
check('A_B_swap',np.allclose(x,sw[..., [1,0,3,2]]))
offset=rng.normal(size=7)
check('translation_invariance',np.allclose(x,score_four(pred+offset,obs+offset,ca+offset,cb+offset)))
check('Pearson_gene_constant_invariance',np.allclose(x[:,0],score_four(pred+3,obs+2,ca,cb)[:,0]))
sample=coupled_samples([list(range(64)),list(range(64,160))],[2,4,8,16,32],200,789)
check('A_B_disjoint_and_stratum_membership',all(len(set(s[0,h])&set(s[1,h]))==0 and np.all((s[:,h]>=([0,64][h]))&(s[:,h]<([64,160][h]))) for s in sample for h in range(2)))
check('randomization_reproducibility',np.array_equal(sample,coupled_samples([list(range(64)),list(range(64,160))],[2,4,8,16,32],200,789)))
for family in [20,200]:
    alpha=.05/family;lower=np.array([lower_probability(i,200,alpha) for i in range(201)])
    probabilities=np.linspace(.001,.999,999)
    worst=max(float(binom.pmf(np.arange(201),200,pr)[lower>pr].sum()) for pr in probabilities)
    check('exact_binomial_lower_bound_coverage',worst<=alpha+1e-12,{'family':family,'maximum_noncoverage_on_grid':worst,'alpha':alpha})

# Exhaustive finite-population counterexample search. Selection finds a counterexample,
# not an estimate of prevalence. All vectors and all mean scores are saved.
counter=None
for iteration in range(1000):
    rr=np.random.default_rng(8000+iteration);ctl=rr.normal(size=(6,4))*2;ctl-=ctl.mean(0)
    truth=rr.normal(size=4);pred2=truth+rr.normal(size=(2,4))*rr.uniform(.1,2,size=(2,1))
    ideal=float(similarity(pred2[0],truth)-similarity(pred2[1],truth));means=[]
    for kk in [1,2,3]:
        scores=[]
        for aa in itertools.combinations(range(6),kk):
            for bb in itertools.combinations([j for j in range(6) if j not in aa],kk):
                scores.append(score_four(pred2[None],truth[None],ctl[list(aa)].mean(0)[None],ctl[list(bb)].mean(0)[None])[0,0])
        ss=np.array(scores);d=ss[:,0]-ss[:,1]
        means.append([float(d[:,:2].mean()),float(d[:,2:].mean())])
    v=np.array(means)
    if abs(ideal)>.03 and np.any(v[:,1]*ideal<0) and np.prod(np.diff(v[:,1]))<0:
        counter={'seed':8000+iteration,'pool':ctl.tolist(),'predictions':pred2.tolist(),'truth':truth.tolist(),'ideal_Pearson_advantage':ideal,'k':[1,2,3],'shared_nonshared_mean_advantages':means,'selection':'first exhaustive-draw example with wrong nonshared sign and nonmonotone nonshared advantage'};break
check('finite_pool_counterexample_found',counter is not None)
out=ROOT/'results/method_checks';out.mkdir(parents=True,exist_ok=True)
(out/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
(out/'counterexample.json').write_text(json.dumps(counter,indent=2)+'\n')
print(json.dumps({'checks_passed':len(checks),'counterexample':counter},indent=2))
