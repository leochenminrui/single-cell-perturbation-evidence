"""Sequential out-of-core preprocessing and bounded deterministic pilot only."""
from pathlib import Path
import argparse, datetime, hashlib, importlib.metadata, json, sys
import numpy as np
import scipy.sparse as sp
import anndata as ad
from core import (sha,save_json,save_npz,writer_lock,normalize,select_genes,
                  sample_indices,four_scores,summarize,pilot_order)

ROOT=Path(__file__).resolve().parents[1]
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()

def verify():
    cfg=json.loads((ROOT/'config.json').read_text());f=json.loads((ROOT/'freeze.json').read_text())
    for fn,key in [('config.json','config_sha256'),('PROTOCOL_V04_CN.md','protocol_sha256'),('PILOT_RELEASE.json','pilot_release_sha256')]:
        if sha(ROOT/fn)!=f[key]: raise ValueError('Frozen file drift: '+fn)
    if sha(ROOT/cfg['partition'])!=f['partition_sha256']: raise ValueError('partition drift')
    if sha(ROOT/cfg['source'])!=cfg['source_sha256']: raise ValueError('source drift')
    sig=hashlib.sha256((''.join(sha(ROOT/p) for p in ['freeze.json','config.json','scripts/core.py','scripts/run_pilot.py'])).encode()).hexdigest()
    return cfg,f,sig

def incidence_sum(values,group,ngroups):
    valid=group>=0
    mat=sp.csr_matrix((np.ones(valid.sum()),(group[valid],np.flatnonzero(valid))),shape=(ngroups,len(group)))
    return np.asarray(mat@values)

def metadata(a,p,cfg):
    obs=a.obs;ids=np.asarray(obs.index,dtype=str);genes=np.asarray(a.var_names,dtype=str)
    if not obs.index.is_unique or not a.var_names.is_unique:raise ValueError('duplicate keys')
    if obs[['batch','perturbation','nperts']].isna().any().any() or any(not x.strip() for x in ids) or any(not x.strip() for x in genes):raise ValueError('missing/empty keys')
    lab=obs.perturbation.astype(str).to_numpy();bs=obs.batch.astype(str).to_numpy();npers=np.asarray(obs.nperts,dtype=float)
    if not np.isfinite(npers).all() or (npers<0).any() or (npers!=np.floor(npers)).any():raise ValueError('invalid nperts')
    if np.any((lab=='control')!=(npers==0)):raise ValueError('control disagreement')
    if any(not x.strip() for x in lab) or any(not x.strip() for x in bs):raise ValueError('empty labels')
    if not np.array_equal(np.array([s.rsplit('-',1)[-1] for s in ids]),bs):raise ValueError('gem group suffix mismatch')
    bvals=sorted(set(bs),key=int)
    if set(bvals)!=set(map(str,range(1,57))):raise ValueError('unexpected technical strata')
    bg=np.array([bvals.index(b) for b in bs]);byid={s:i for i,s in enumerate(ids)}
    train=p['train_perturbations'];test=p['test_perturbations']
    if set(train)&set(test) or set(train)|set(test)!=set(lab[npers==1]):raise ValueError('perturbation partition invalid')
    trpert=(npers==1)&np.isin(lab,train);trctrl=np.zeros(len(ids),bool)
    pools={pool:[] for pool in ['R1','R2']};allrows=[]
    for b in bvals:
        if set(p['controls_by_batch'][b])!=set(['prediction_training','R1','R2']):raise ValueError('pool schema')
        for name in ['prediction_training','R1','R2']:
            rows=np.array([byid[s] for s in sorted(p['controls_by_batch'][b][name])],int)
            if not np.all((lab[rows]=='control')&(bs[rows]==b)):raise ValueError('partition cell mismatch')
            allrows.extend(rows.tolist())
            if name=='prediction_training':trctrl[rows]=True
            else:pools[name].append(rows)
    if len(allrows)!=len(set(allrows)) or set(allrows)!=set(np.flatnonzero(lab=='control')):raise ValueError('control overlap/loss')
    support1=np.bincount(bg[trpert],minlength=len(bvals));support0=np.bincount(bg[trctrl],minlength=len(bvals))
    eligibility=[];target_rows=[];counts=[];names=[]
    for t in test:
        rows=np.flatnonzero((lab==t)&(npers==1));cnt=np.bincount(bg[rows],minlength=len(bvals))
        reason='fewer_than_20_total_cells' if len(rows)<cfg['min_target_cells'] else ('unsupported_positive_weight_training_stratum' if np.any((cnt>0)&((support1==0)|(support0==0))) else None)
        eligibility.append({'target':t,'n_cells':len(rows),'first_exclusion_reason':reason})
        if reason is None:names.append(t);target_rows.append(rows);counts.append(cnt)
    if len(names)<cfg['min_targets']:raise ValueError('too few eligible targets')
    counts=np.array(counts);w=counts/counts.sum(1,keepdims=True);tg=np.full(len(ids),-1,dtype=int)
    for i,rows in enumerate(target_rows):tg[rows]=i
    refrows=np.array(sorted(set(np.concatenate([*pools['R1'],*pools['R2']]).tolist())),int)
    refmap=np.full(len(ids),-1,int);refmap[refrows]=np.arange(len(refrows))
    localpools={name:[[int(refmap[r]) for r in rows] for rows in pp] for name,pp in pools.items()}
    budgets={str(k):all(len(rows)>=2*k for pp in pools.values() for rows in pp) for k in [cfg['primary_k'],*cfg['sensitivity_k']]}
    if not budgets[str(cfg['primary_k'])]:raise ValueError('primary quota unsupported')
    return {'ids':ids,'genes':genes,'bg':bg,'bvals':bvals,'trpert':trpert,'trctrl':trctrl,
            'support1':support1,'support0':support0,'names':names,'counts':counts,'weights':w,
            'tg':tg,'refrows':refrows,'refmap':refmap,'pools':localpools,'eligibility':eligibility,'budgets':budgets}

def prepare(cfg,f,sig):
    out=ROOT/'prepared';out.mkdir(exist_ok=True);manifest=out/'manifest.json'
    if manifest.exists():
        m=json.loads(manifest.read_text())
        if m['signature']!=sig or any(sha(out/k)!=h for k,h in m['hashes'].items()):raise ValueError('prepared cache mismatch')
        print('Verified completed preprocessing; not recomputed',flush=True);return
    a=ad.read_h5ad(ROOT/cfg['source'],backed='r')
    try:
        p=json.loads((ROOT/cfg['partition']).read_text());d=metadata(a,p,cfg)
        save_json(out/'eligibility.json',{'candidates':len(d['names']),'all_test_targets':d['eligibility'],'budget_support':d['budgets']})
        save_json(out/'pilot_selection.json',{'rule':cfg['pilot_target_order'],'targets':pilot_order(d['names'],cfg['pilot_targets']),'selection_before_expression_scores':True})
        # Pass 1 checks all rows; only training cells enter variance fitting.
        sums=np.zeros(a.n_vars);ss=np.zeros(a.n_vars);n=0
        step=cfg['chunk_rows'];selected_train=d['trpert']|d['trctrl']
        for st in range(0,a.n_obs,step):
            en=min(st+step,a.n_obs);z=normalize(a.X[st:en,:],cfg['normalization_total'])
            v=z[selected_train[st:en]];sums+=v.sum(0);ss+=np.einsum('ij,ij->j',v,v);n+=len(v)
            if st%(step*20)==0:
                save_json(out/'progress.json',{'status':'running','pass':1,'rows':en,'total':a.n_obs});print(f'variance {en}/{a.n_obs}',flush=True)
        panel,var=select_genes(sums,ss,n,d['genes'],cfg['n_genes'])
        save_json(out/'gene_panel.json',{'input_gene_count':a.n_vars,'training_cell_count':n,'selected_gene_ids':d['genes'][panel].tolist(),'indices':panel.tolist(),'variance':var[panel].tolist()})
        g=len(panel);nb=len(d['bvals']);nt=len(d['names'])
        p1sum=np.zeros((nb,g));p0sum=np.zeros((nb,g));ysum=np.zeros((nt,g));refs=np.empty((len(d['refrows']),g))
        # Pass 2: sequential read prevents repeated decompression for random cell selections.
        for st in range(0,a.n_obs,step):
            en=min(st+step,a.n_obs);z=normalize(a.X[st:en,:],cfg['normalization_total'])[:,panel];bg=d['bg'][st:en]
            p1sum+=incidence_sum(z,np.where(d['trpert'][st:en],bg,-1),nb)
            p0sum+=incidence_sum(z,np.where(d['trctrl'][st:en],bg,-1),nb)
            ysum+=incidence_sum(z,d['tg'][st:en],nt)
            rm=d['refmap'][st:en];ok=rm>=0;refs[rm[ok]]=z[ok]
            if st%(step*20)==0:
                save_json(out/'progress.json',{'status':'running','pass':2,'rows':en,'total':a.n_obs});print(f'means {en}/{a.n_obs}',flush=True)
        p1b=np.divide(p1sum,d['support1'][:,None],out=np.zeros_like(p1sum),where=d['support1'][:,None]>0)
        p0b=np.divide(p0sum,d['support0'][:,None],out=np.zeros_like(p0sum),where=d['support0'][:,None]>0)
        y=ysum/d['counts'].sum(1,keepdims=True);p1=d['weights']@p1b;p0=d['weights']@p0b
        if not all(np.isfinite(x).all() for x in [y,p1,p0,refs]):raise ValueError('nonfinite prepared means')
        save_npz(out/'arrays.npz',y=y,p1=p1,p0=p0,weights=d['weights'],refs=refs,counts=d['counts'])
        save_json(out/'keys.json',{'targets':d['names'],'strata':d['bvals'],'genes':d['genes'][panel].tolist(),
                  'reference_cell_ids':d['ids'][d['refrows']].tolist(),'pools':d['pools'],
                  'training_perturbed_per_stratum':d['support1'].tolist(),'training_controls_per_stratum':d['support0'].tolist()})
        files=['arrays.npz','keys.json','gene_panel.json','eligibility.json','pilot_selection.json']
        save_json(manifest,{'signature':sig,'freeze_sha256':sha(ROOT/'freeze.json'),'completed_at':utc(),
                           'n_eligible':nt,'hashes':{name:sha(out/name) for name in files},'effects_computed':False})
        save_json(out/'progress.json',{'status':'complete','rows':a.n_obs,'total':a.n_obs,'passes':2})
    finally:a.file.close()

def check_tests():
    t=json.loads((ROOT/'unit_tests.json').read_text())
    if not t['passed'] or t['core_sha256']!=sha(ROOT/'scripts/core.py') or t['runner_sha256']!=sha(ROOT/'scripts/run_pilot.py'):raise ValueError('production-linked tests missing or stale')

def pilot(cfg,f,sig,directory):
    check_tests();m=json.loads((ROOT/'prepared/manifest.json').read_text())
    if m['signature']!=sig:raise ValueError('prepared signature drift')
    for name,h in m['hashes'].items():
        if sha(ROOT/'prepared'/name)!=h:raise ValueError('prepared artifact drift')
    keys=json.loads((ROOT/'prepared/keys.json').read_text());data=np.load(ROOT/'prepared/arrays.npz',allow_pickle=False)
    chosen=json.loads((ROOT/'prepared/pilot_selection.json').read_text())['targets'];ti=[keys['targets'].index(t) for t in chosen]
    w=data['weights'][ti];p1=data['p1'][ti];p0=data['p0'][ti];y=data['y'][ti];refs=data['refs']
    directory.mkdir(exist_ok=True);k=cfg['primary_k'];all_scores=[];sampling=[]
    signature=hashlib.sha256((sig+sha(ROOT/'prepared/manifest.json')).encode()).hexdigest()
    for pi,pool in enumerate(['R1','R2']):
        values=[]
        for draw in range(cfg['pilot_draws']):
            spath=directory/f'{pool}_draw{draw:03d}.npz';jpath=spath.with_suffix('.json')
            if spath.exists() and jpath.exists():
                record=json.loads(jpath.read_text())
                if record['signature']!=signature or sha(spath)!=record['scores_sha256']:raise ValueError('draw checkpoint mismatch')
                scores=np.load(spath)['scores']
            else:
                A,B=sample_indices(keys['pools'][pool],k,cfg['base_seed'],pi+1,draw)
                ca=w@refs[A].mean(1);cb=w@refs[B].mean(1)
                scores=four_scores(p1,p0,y,ca,cb,cfg['norm_tolerance'],cfg['score_tolerance'])
                save_npz(spath,scores=scores)
                record={'signature':signature,'pool':pool,'draw':draw,'k':k,'scores_sha256':sha(spath),
                        'A_cell_ids':[[keys['reference_cell_ids'][x] for x in row] for row in A],
                        'B_cell_ids':[[keys['reference_cell_ids'][x] for x in row] for row in B]}
                save_json(jpath,record)
            values.append(scores);sampling.append(record)
            save_json(directory/'progress.json',{'status':'running','completed_draws':len(sampling),'expected_draws':2*cfg['pilot_draws'],'signature':signature})
        all_scores.append(values)
    all_scores=np.asarray(all_scores);summary=summarize(all_scores,cfg['min_targets'],cfg['common_coverage_min'])
    failures=[]
    for pi,di,t,met,i,c in np.argwhere(~np.isfinite(all_scores)):
        failures.append({'pool':['R1','R2'][pi],'draw':int(di),'target':chosen[t],'metric':['pearson','cosine'][met],
                         'model':['p1','p0'][i],'combo':['AA','BB','AB','BA'][c],'reason':'nonfinite_or_norm_below_frozen_tolerance'})
    summary.update({'completed_at':utc(),'signature':signature,'targets':chosen,'k':k,'draws_per_pool':cfg['pilot_draws'],
                    'formula':'mean_target[(N1-N0)-(S1-S0)]','formal_result':False,'score_shape':list(all_scores.shape)})
    save_npz(directory/'scores.npz',scores=all_scores);save_json(directory/'summary.json',summary)
    save_json(directory/'failures.json',failures);save_json(directory/'sampling.json',sampling)
    save_json(directory/'progress.json',{'status':'complete','completed_draws':len(sampling),'expected_draws':2*cfg['pilot_draws'],'signature':signature})
    print(json.dumps({key:summary[key] for key in ['gate','n_selected','n_common','common_coverage','score_failure_count']}),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','pilot']);ap.add_argument('--out',default='pilot');args=ap.parse_args()
    cfg,f,sig=verify()
    with writer_lock(ROOT,sig):
        save_json(ROOT/'runtime.json',{'python':sys.executable,'version':sys.version,'started_at':utc(),
                    'packages':{n:importlib.metadata.version(n) for n in ['numpy','scipy','anndata','h5py','pandas']}})
        if args.stage=='prepare':check_tests();prepare(cfg,f,sig)
        else:pilot(cfg,f,sig,ROOT/args.out)

if __name__=='__main__':main()
