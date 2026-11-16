from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import beta
from paired_reference import identity_retrieval
R=Path(__file__).resolve().parents[1]
for phase in ['development','confirmation']:
    out=R/'results/simulation'/phase;x=pd.read_csv(out/'all_results.csv')
    x['opposite_sign_error']=(np.sign(x.estimated_advantage)!=np.sign(x.ideal_advantage))
    x['false_decisive_or_wrong']=x.mean_wrong_direction
    x['joint_false_decisive_or_wrong']=x.joint_wrong_direction
    x['joint_opposite_sign_error']=(x.joint_stable_direction!=0)&(x.joint_stable_direction!=np.sign(x.ideal_advantage))
    x['false_resolution_of_ideal_tie']=(x.ideal_direction==0)&x.resolved
    x.to_csv(out/'all_results.csv',index=False)
    summary=x.groupby(['scenario','k','metric','arm']).agg(realizations=('replicate','size'),mean_advantage=('estimated_advantage','mean'),mean_ideal=('ideal_advantage','mean'),bias=('bias','mean'),opposite_sign_rate=('opposite_sign_error','mean'),false_decisive_rate=('false_decisive_or_wrong','mean'),resolved_fraction=('resolved','mean'),joint_false_decisive_rate=('joint_false_decisive_or_wrong','mean'),joint_opposite_sign_rate=('joint_opposite_sign_error','mean'),ideal_interval_coverage=('reference_interval_covers_ideal','mean')).reset_index()
    summary.to_csv(out/'pooled_summary.csv',index=False)
    decided=x[(x.arm=='shared')&x.resolved].copy();n=1000
    successes=np.round(decided.heldout_joint_probability*n).astype(int)
    decided['heldout_probability_upper95']=np.where(successes==n,1,beta.ppf(.975,successes+1,n-successes))
    decided['heldout_probability_lower95']=np.where(successes==0,0,beta.ppf(.025,successes,n-successes+1))
    decided.to_csv(out/'conditional_calibration.csv',index=False)
    identity=[]
    for f in sorted(out.glob('draws_setting*_rep*.npz')):
        setting=int(f.stem.split('setting')[1].split('_')[0]);rep=int(f.stem.split('rep')[1]);a=np.load(f)
        if setting>=8:continue # common-only scenario, all settings and realizations
        for m in [0,1]:
            stats=identity_retrieval(a['predictions'][:,m],a['true_response'],200,4242+rep)
            identity.append(dict(setting=setting,replicate=rep,model='specific_predictor' if m==0 else 'common_only',**stats))
    pd.DataFrame(identity).to_csv(out/'identity_negative_controls.csv',index=False)
    details={'phase':phase,'realizations':int(x[['setting','replicate']].drop_duplicates().shape[0]),'certified_metric_budget_comparisons':len(decided),'heldout_frequency_minimum':float(decided.heldout_joint_probability.min()),'heldout_upper95_below_0_95':int((decided.heldout_probability_upper95<.95).sum()),'near_tie_false_resolution':x[(x.metric=='pearson')&(x.arm=='shared')&(x.scenario=='near_tie')].groupby('k').false_resolution_of_ideal_tie.sum().to_dict(),'common_only_accuracy':float(pd.DataFrame(identity).query('model=="common_only"').accuracy.mean())}
    (out/'interpretation_checks.json').write_text(json.dumps(details,indent=2)+'\n');print(json.dumps(details))
