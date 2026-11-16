"""Numerical primitives shared by production and unit tests."""
from pathlib import Path
from contextlib import contextmanager
import datetime, hashlib, json, os, socket
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()

def save_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def save_npz(path, **arrays):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**arrays)
    tmp.replace(path)

@contextmanager
def writer_lock(directory, signature):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    lock=directory/'writer.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as f:
        json.dump({'pid':os.getpid(),'host':socket.gethostname(),'signature':signature,
                   'started':datetime.datetime.now(datetime.timezone.utc).isoformat()},f)
    try: yield
    finally: lock.unlink()

def normalize(x,total=10000):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or not np.isfinite(x).all() or (x<0).any() or (x!=np.floor(x)).any():
        raise ValueError('invalid nonnegative finite integer count matrix')
    lib=x.sum(axis=1)
    if (lib<=0).any(): raise ValueError('zero library size')
    return np.log1p(x*(total/lib)[:,None])

def select_genes(sums,sumsq,n,ids,k):
    if n<2: raise ValueError('too few training cells')
    v=np.maximum((sumsq-sums*sums/n)/(n-1),0)
    ranked=sorted(range(len(ids)),key=lambda i:(-v[i],str(ids[i])))
    chosen=[i for i in ranked if v[i]>0][:k]
    if len(chosen)!=k: raise ValueError('insufficient positive variance genes')
    return np.array(sorted(chosen),dtype=int),v

def metric(x,y,kind,norm_tol=1e-12,score_tol=1e-12):
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float)
    if x.shape!=y.shape or x.ndim!=2: raise ValueError('unaligned metric inputs')
    if kind=='pearson': x=x-x.mean(1,keepdims=True);y=y-y.mean(1,keepdims=True)
    elif kind!='cosine': raise ValueError('unknown metric')
    nx=np.linalg.norm(x,axis=1);ny=np.linalg.norm(y,axis=1)
    good=np.isfinite(x).all(1)&np.isfinite(y).all(1)&(nx>norm_tol)&(ny>norm_tol)
    out=np.full(len(x),np.nan)
    out[good]=np.einsum('ij,ij->i',x[good]/nx[good,None],y[good]/ny[good,None])
    if (np.abs(out[good])>1+score_tol).any(): raise ValueError('metric outside legal range')
    out[good]=np.clip(out[good],-1,1)
    return out

def sample_indices(pool_indices,k,base_seed,pool_index,draw):
    """Each supplied stratum is already in canonical cell-ID order."""
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([base_seed,pool_index,k,draw])))
    A=[];B=[]
    for ix in pool_indices:
        if len(ix)<2*k: raise ValueError('unsupported reference quota')
        sampled=rng.choice(np.asarray(ix),2*k,replace=False)
        A.append(sampled[:k]);B.append(sampled[k:])
    return np.asarray(A),np.asarray(B)

def four_scores(p1,p0,y,ca,cb,norm_tol=1e-12,score_tol=1e-12):
    # target × metric(Pearson,cosine) × model(p1,p0) × combo(AA,BB,AB,BA)
    out=np.empty((len(y),2,2,4))
    for m,kind in enumerate(['pearson','cosine']):
        for i,p in enumerate([p1,p0]):
            for j,(u,v) in enumerate([(ca,ca),(cb,cb),(ca,cb),(cb,ca)]):
                out[:,m,i,j]=metric(p-u,y-v,kind,norm_tol,score_tol)
    return out

def advantages(scores):
    shared=scores[...,0:2].mean(-1)
    nonshared=scores[...,2:4].mean(-1)
    # ... × metric × model -> ... × metric × arm
    return np.stack([shared[...,0]-shared[...,1],nonshared[...,0]-nonshared[...,1]],axis=-1)

def pilot_order(targets,n):
    return sorted(targets,key=lambda t:hashlib.sha256(('v04-pilot:'+t).encode()).hexdigest())[:n]

def summarize(scores,min_targets=20,min_coverage=.9):
    # pool × draw × target × metric × model × combo
    common=np.isfinite(scores).all(axis=(0,1,3,4,5))
    n=len(common);n_ok=int(common.sum())
    result={'n_selected':n,'n_common':n_ok,'common_coverage':n_ok/n,
            'gate':'PASS' if n_ok>=min_targets and n_ok/n>=min_coverage else 'STOP_CURRENT',
            'score_failure_count':int((~np.isfinite(scores)).sum()),
            'common_target_mask':common.tolist(), 'summaries':[],
            'scope':'pilot_execution_only_not_scientific_inference'}
    if result['gate']!='PASS': return result
    a=advantages(scores[:,:,common]);delta=a[...,1]-a[...,0]
    means=delta.mean(2)
    for pool in range(2):
        for met in range(2):
            vals=means[pool,:,met]
            result['summaries'].append({'pool':['R1','R2'][pool],'metric':['pearson','cosine'][met],
                'conditional_mean_delta':float(vals.mean()),
                'draw_quantiles_descriptive_only':np.quantile(vals,[.025,.975]).tolist(),
                'mcse':float(vals.std(ddof=1)/np.sqrt(len(vals))) if common.all() and len(vals)>1 else None,
                'postselection_exploratory':bool(not common.all())})
    return result
