"""Formal frozen v0.4 run: all 547 eligible targets, k=4, 200 draws per pool."""
from pathlib import Path
import argparse, datetime, hashlib, importlib.metadata, json, sys
import numpy as np
from core import sha, save_json, save_npz, writer_lock, sample_indices, four_scores, summarize

ROOT=Path(__file__).resolve().parents[1]

def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()

def frozen_signature():
    cfg=json.loads((ROOT/'config.json').read_text()); fr=json.loads((ROOT/'freeze.json').read_text())
    for fn,key in [('config.json','config_sha256'),('PROTOCOL_V04_CN.md','protocol_sha256'),('PILOT_RELEASE.json','pilot_release_sha256')]:
        if sha(ROOT/fn)!=fr[key]: raise ValueError('frozen file drift: '+fn)
    for fn,key in [('prepared/manifest.json',None),('prepared/arrays.npz',None),('prepared/keys.json',None),('prepared/gene_panel.json',None),('prepared/eligibility.json',None),('prepared/pilot_selection.json',None)]:
        if not (ROOT/fn).is_file(): raise FileNotFoundError(ROOT/fn)
    m=json.loads((ROOT/'prepared/manifest.json').read_text())
    if m['freeze_sha256']!=sha(ROOT/'freeze.json') or m['signature']!=sha_prepared_signature(): raise ValueError('prepared manifest is not bound to current freeze/code')
    for name,h in m['hashes'].items():
        if sha(ROOT/'prepared'/name)!=h: raise ValueError('prepared artifact drift: '+name)
    if m['n_eligible']!=547: raise ValueError('formal denominator is not the frozen 547')
    script_hash=sha(Path(__file__))
    sig=hashlib.sha256((sha(ROOT/'freeze.json')+sha(ROOT/'config.json')+sha(ROOT/'prepared/manifest.json')+script_hash).encode()).hexdigest()
    return cfg,fr,m,sig

def sha_prepared_signature():
    # Exact signature used by the preparation/pilot implementation.
    return hashlib.sha256((''.join(sha(ROOT/p) for p in ['freeze.json','config.json','scripts/core.py','scripts/run_pilot.py'])).encode()).hexdigest()

def verify_checkpoint(out, signature, pool, draw):
    spath=out/f'{pool}_draw{draw:03d}.npz';jpath=spath.with_suffix('.json')
    if not (spath.exists() and jpath.exists()): return None
    rec=json.loads(jpath.read_text())
    if rec.get('signature')!=signature or rec.get('pool')!=pool or rec.get('draw')!=draw or rec.get('scores_sha256')!=sha(spath): raise ValueError(f'checkpoint mismatch {pool} {draw}')
    return np.load(spath,allow_pickle=False)['scores']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT/'formal_200');args=ap.parse_args(); out=args.out if args.out.is_absolute() else ROOT/args.out
    cfg,fr,manifest,sig=frozen_signature(); out.mkdir(parents=True,exist_ok=True)
    with writer_lock(out,sig):
        save_json(out/'run_info.json',{'status':'running','started_at':utc(),'signature':sig,'protocol':'v0.4',
          'targets':manifest['n_eligible'],'k':cfg['primary_k'],'draws_per_pool':cfg['formal_draws'],'pools':['R1','R2'],
          'formal_analysis_authorized_by_user':True,'sensitivity_budgets_not_run':True,
          'python':sys.executable,'python_version':sys.version,'packages':{x:importlib.metadata.version(x) for x in ['numpy','scipy','anndata','h5py','pandas']}})
        keys=json.loads((ROOT/'prepared/keys.json').read_text()); data=np.load(ROOT/'prepared/arrays.npz',allow_pickle=False)
        targets=keys['targets']; n=len(targets); w=data['weights']; p1=data['p1'];p0=data['p0'];y=data['y'];refs=data['refs']; k=cfg['primary_k']; draws=cfg['formal_draws']
        all_scores=[]; sampling=[]
        for pi,pool in enumerate(['R1','R2']):
            pool_scores=[]
            for draw in range(draws):
                existing=verify_checkpoint(out,sig,pool,draw)
                if existing is not None:
                    scores=existing
                    rec=json.loads((out/f'{pool}_draw{draw:03d}.json').read_text())
                else:
                    A,B=sample_indices(keys['pools'][pool],k,cfg['base_seed'],pi+1,draw)
                    if any(set(A[i])&set(B[i]) for i in range(len(A))): raise ValueError('sampler overlap')
                    ca=w@refs[A].mean(1); cb=w@refs[B].mean(1)
                    scores=four_scores(p1,p0,y,ca,cb,cfg['norm_tolerance'],cfg['score_tolerance'])
                    if scores.shape!=(n,2,2,4): raise ValueError('unexpected score shape')
                    save_npz(out/f'{pool}_draw{draw:03d}.npz',scores=scores)
                    rec={'signature':sig,'pool':pool,'draw':draw,'k':k,'targets_sha256':hashlib.sha256('\n'.join(targets).encode()).hexdigest(),
                         'scores_sha256':sha(out/f'{pool}_draw{draw:03d}.npz'),
                         'A_cell_indices':A.tolist(),'B_cell_indices':B.tolist(),
                         'A_cell_ids':[[keys['reference_cell_ids'][x] for x in row] for row in A],
                         'B_cell_ids':[[keys['reference_cell_ids'][x] for x in row] for row in B]}
                    save_json(out/f'{pool}_draw{draw:03d}.json',rec)
                pool_scores.append(scores); sampling.append(rec)
                save_json(out/'progress.json',{'status':'running','pool':pool,'pool_index':pi,'completed_in_pool':draw+1,'total_per_pool':draws,'completed_total':len(sampling),'expected_total':2*draws,'signature':sig})
            all_scores.append(pool_scores)
        all_scores=np.asarray(all_scores)
        if all_scores.shape!=(2,draws,n,2,2,4): raise ValueError('aggregate score shape mismatch')
        if not np.isfinite(all_scores).all():
            bad=int((~np.isfinite(all_scores)).sum()); save_json(out/'failures.json',{'count':bad,'status':'STOP_CURRENT'}); raise RuntimeError(f'formal run has {bad} nonfinite scores')
        summary=summarize(all_scores,min_targets=cfg['min_targets'],min_coverage=cfg['common_coverage_min'])
        summary.update({'protocol':'v0.4','formal':True,'signature':sig,'targets':targets,'n_targets':n,'k':k,'draws_per_pool':draws,
                        'score_shape':list(all_scores.shape),'formal_result_is_not_biological_replication':True,
                        'sensitivity_budgets_run':False,'failure_count':0,'completed_at':utc()})
        save_npz(out/'scores.npz',scores=all_scores);save_json(out/'sampling.json',sampling);save_json(out/'failures.json',[]);save_json(out/'summary.json',summary)
        save_json(out/'run_info.json',{'status':'complete','completed_at':utc(),'signature':sig,'protocol':'v0.4',
          'targets':n,'k':k,'draws_per_pool':draws,'pools':['R1','R2'],'formal_analysis_authorized_by_user':True,
          'sensitivity_budgets_not_run':True,'score_shape':list(all_scores.shape)})
        save_json(out/'progress.json',{'status':'complete','completed_total':len(sampling),'expected_total':2*draws,'signature':sig})
        print(json.dumps({'status':'complete','targets':n,'draws_per_pool':draws,'shape':list(all_scores.shape),'coverage':summary['common_coverage'],'failures':summary['score_failure_count']}),flush=True)

if __name__=='__main__': main()
