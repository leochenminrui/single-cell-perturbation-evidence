"""Fresh fixed-input replay of all historical draws; optional raw preprocessing replay."""
from pathlib import Path
from datetime import datetime,timezone
import argparse, hashlib, importlib.util, json, shutil, sys
import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'replogle'
sys.path.insert(0,str(OLD/'scripts'))
from core import sample_indices,four_scores,advantages,sha,save_json,save_npz

def raw_replay():
    import run_pilot
    cfg=json.loads((OLD/'config.json').read_text())
    raw=ROOT/'data/ReplogleWeissman2022_rpe1.h5ad'
    assert sha(raw)==cfg['source_sha256']
    out=ROOT/'results/rpe1_raw_replay';out.mkdir(exist_ok=True)
    shutil.copy2(OLD/'freeze.json',out/'freeze.json')
    cfg.update(source=str(raw),partition=str(ROOT.parent/'replogle_qc/qc/control_partition_and_perturbation_split.json'))
    run_pilot.ROOT=out
    sig=hashlib.sha256((sha(raw)+sha(OLD/'scripts/run_pilot.py')).encode()).hexdigest()
    run_pilot.prepare(cfg,{},sig)
    a=np.load(out/'prepared/arrays.npz');b=np.load(OLD/'prepared/arrays.npz')
    residuals={k:float(np.max(np.abs(a[k]-b[k]))) for k in a.files}
    assert max(residuals.values())<1e-10,residuals
    ka=json.loads((out/'prepared/keys.json').read_text());kb=json.loads((OLD/'prepared/keys.json').read_text())
    assert ka==kb
    ga=json.loads((out/'prepared/gene_panel.json').read_text());gb=json.loads((OLD/'prepared/gene_panel.json').read_text())
    assert ga['selected_gene_ids']==gb['selected_gene_ids'] and ga['indices']==gb['indices']
    save_json(out/'verification.json',{'status':'passed','raw_sha256':sha(raw),
        'keys_identical':True,'gene_order_identical':True,'max_abs_array_differences':residuals,
        'executed_utc':datetime.now(timezone.utc).isoformat()})
    print('Raw-cell preprocessing replay passed',residuals,flush=True)

def fixed_replay():
    cfg=json.loads((OLD/'config.json').read_text());keys=json.loads((OLD/'prepared/keys.json').read_text())
    manifest=json.loads((OLD/'prepared/manifest.json').read_text())
    for name,expected in manifest['hashes'].items():assert sha(OLD/'prepared'/name)==expected
    data=np.load(OLD/'prepared/arrays.npz');out=ROOT/'results/rpe1_replay';out.mkdir(exist_ok=True)
    assert len(keys['genes'])==2000 and len(set(keys['genes']))==2000
    assert np.allclose(data['weights'].sum(1),1)
    assert np.array_equal(data['counts']/data['counts'].sum(1,keepdims=True),data['weights'])
    report={'prepared_input_verified':True,'targets':len(keys['targets']),'genes':len(keys['genes']),
            'technical_strata':len(keys['strata']),'budgets':[]}
    for k in [2,4,8,16,20]:
        original=OLD/('formal_200' if k==4 else f'formal_support/k{k:02d}')
        old=np.load(original/'scores.npz')['scores']
        fresh=np.empty_like(old);samples=[];worst=0.
        for pi,pool in enumerate(['R1','R2']):
            pool_samples=[]
            for draw in range(cfg['formal_draws']):
                A,B=sample_indices(keys['pools'][pool],k,cfg['base_seed'],pi+1,draw)
                filename=f'{pool}_draw{draw:03d}.json' if k==4 else f'{pool}_{draw:03d}.json'
                saved=json.loads((original/filename).read_text())
                if 'A_cell_indices' in saved:
                    assert A.tolist()==saved['A_cell_indices'] and B.tolist()==saved['B_cell_indices']
                assert [[keys['reference_cell_ids'][j] for j in row] for row in A]==saved['A_cell_ids']
                assert [[keys['reference_cell_ids'][j] for j in row] for row in B]==saved['B_cell_ids']
                ca=data['weights']@data['refs'][A].mean(1);cb=data['weights']@data['refs'][B].mean(1)
                score=four_scores(data['p1'],data['p0'],data['y'],ca,cb)
                fresh[pi,draw]=score;pool_samples.append(np.stack([A,B]))
                worst=max(worst,float(np.max(np.abs(score-old[pi,draw]))))
            samples.append(pool_samples)
            print(f'k={k} {pool}: 200 fresh draws; maximum score discrepancy {worst:.3g}',flush=True)
        assert worst<1e-10 and np.isfinite(fresh).all()
        save_npz(out/f'scores_k{k:02d}.npz',scores=fresh,reference_indices=np.asarray(samples))
        summary={'k':k,'max_abs_score_difference':worst,'sampling_identities_identical':True,'pools':[]}
        for pi,pool in enumerate(['R1','R2']):
            score=fresh[pi,:, :,0];shared=score[...,0:2].mean(-1);non=score[...,2:4].mean(-1)
            delta=(non[...,0]-non[...,1])-(shared[...,0]-shared[...,1])
            summary['pools'].append({'pool':pool,'shared_p1_p0':shared.mean((0,1)).tolist(),
               'nonshared_p1_p0':non.mean((0,1)).tolist(),'mean_delta':float(delta.mean()),
               'reference_quantiles':np.quantile(delta.mean(1),[.025,.975]).tolist(),
               'mcse':float(delta.mean(1).std(ddof=1)/np.sqrt(len(delta)))})
        if k==4:
            adv=advantages(fresh).mean(1)[:,:,0,:]
            paths=(adv[:,:,0]<-.01)&(adv[:,:,1]>.01)
            summary['p0_to_p1_both_pools_at_0_01']=int(np.logical_and(*paths).sum())
            assert summary['p0_to_p1_both_pools_at_0_01']==86
        report['budgets'].append(summary)
        save_json(out/'verification.json',report)
    save_json(out/'keys.json',keys)
    report['executed_utc']=datetime.now(timezone.utc).isoformat()
    save_json(out/'verification.json',report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',action='store_true');a=p.parse_args()
    with threadpool_limits(limits=4):
        raw_replay() if a.raw else fixed_replay()
