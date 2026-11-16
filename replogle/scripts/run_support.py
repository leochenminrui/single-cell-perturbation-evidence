"""Frozen k=2/8/16/20 sensitivity runs; unchanged primary k=4 artifacts."""
from pathlib import Path
import datetime,hashlib,json
import numpy as np
from core import sha,save_json,save_npz,writer_lock,sample_indices,four_scores,summarize
from run_formal import frozen_signature
R=Path(__file__).resolve().parents[1]

def execute(cfg,keys,data,out,sig,k):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);n=len(keys['targets']);draws=cfg['formal_draws']
    with writer_lock(out,sig):
        pools=keys['pools'];scores_all=[];records=[]
        for pi,pool in enumerate(['R1','R2']):
            if any(len(x)<2*k for x in pools[pool]):
                save_json(out/'summary.json',{'gate':'NOT_ESTIMABLE','reason':'reference_quota','k':k,'signature':sig});return
            ss=[]
            for d in range(draws):
                sf=out/f'{pool}_{d:03d}.npz';jf=sf.with_suffix('.json')
                if sf.exists() and jf.exists():
                    rec=json.loads(jf.read_text())
                    if rec['signature']!=sig or rec['pool']!=pool or rec['draw']!=d or rec['k']!=k or sha(sf)!=rec['score_hash']:raise ValueError('checkpoint drift')
                    s=np.load(sf)['scores']
                else:
                    A,B=sample_indices(pools[pool],k,cfg['base_seed'],pi+1,d)
                    ca=data['weights']@data['refs'][A].mean(1);cb=data['weights']@data['refs'][B].mean(1)
                    s=four_scores(data['p1'],data['p0'],data['y'],ca,cb,cfg['norm_tolerance'],cfg['score_tolerance'])
                    save_npz(sf,scores=s)
                    rec={'signature':sig,'pool':pool,'draw':d,'k':k,'score_hash':sha(sf),
                         'A_cell_ids':[[keys['reference_cell_ids'][i] for i in row] for row in A],
                         'B_cell_ids':[[keys['reference_cell_ids'][i] for i in row] for row in B]}
                    save_json(jf,rec)
                if s.shape!=(n,2,2,4):raise ValueError('checkpoint shape mismatch')
                ss.append(s);records.append(rec)
                save_json(out/'progress.json',{'status':'running','completed':len(records),'expected':2*draws,'signature':sig,'k':k})
            scores_all.append(ss)
        a=np.asarray(scores_all);s=summarize(a,cfg['min_targets'],cfg['common_coverage_min'])
        s.update({'scope':'formal_fixed_dataset_conditional_reanalysis','targets':keys['targets'],'k':k,
                  'draws_per_pool':draws,'signature':sig,'completed_at':datetime.datetime.now(datetime.timezone.utc).isoformat()})
        fails=[{'pool':['R1','R2'][pi],'draw':int(d),'target':keys['targets'][t],'metric':['pearson','cosine'][m],
                'model':['p1','p0'][i],'combo':['AA','BB','AB','BA'][c],'reason':'invalid_norm_or_nonfinite'}
               for pi,d,t,m,i,c in np.argwhere(~np.isfinite(a))]
        save_npz(out/'scores.npz',scores=a);save_json(out/'summary.json',s);save_json(out/'sampling.json',records);save_json(out/'failures.json',fails)
        # Validate final shard concatenation and count before clearing the lock.
        assert len(records)==2*draws and a.shape==(2,draws,n,2,2,4)
        assert np.array_equal(np.load(out/'scores.npz')['scores'],a,equal_nan=True)
        save_json(out/'progress.json',{'status':'complete','completed':len(records),'expected':2*draws,'signature':sig,'k':k})
        print(json.dumps({'k':k,'gate':s['gate'],'coverage':s['common_coverage'],'score_failures':s['score_failure_count']}),flush=True)

def main():
    cfg,fr,m,primarysig=frozen_signature();keys=json.loads((R/'prepared/keys.json').read_text());data=np.load(R/'prepared/arrays.npz')
    binding=sha(Path(__file__))+sha(R/'scripts/core.py')+sha(R/'prepared/manifest.json')+sha(R/'config.json')
    t=json.loads((R/'support_tests.json').read_text())
    if not t['passed'] or t['script_sha256']!=sha(Path(__file__)):raise ValueError('support tests absent or stale')
    for k in cfg['sensitivity_k']:
        sig=hashlib.sha256((binding+str(k)).encode()).hexdigest()
        execute(cfg,keys,data,R/'formal_support'/f'k{k:02d}',sig,k)

if __name__=='__main__':main()
