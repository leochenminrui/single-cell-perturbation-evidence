"""Fixed-target information ablation and matched-cell response distinguishability.

Specification: evidence/measurement_value/endpoint_comparisons/analysis_plan.json.
These analyses are post hoc to the saved primary study, specified before their
own execution. Technical random splits are not independent experiments.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, platform
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/measurement_value/endpoint_comparisons'
EVID = ROOT / 'evidence/measurement_value/endpoint_comparisons'
PLAN = json.loads((EVID / 'analysis_plan.json').read_text())
SEED = PLAN['seed']
FILES = {'norman': 'NormanWeissman2019_filtered.h5ad', 'tian': 'TianKampmann2021_CRISPRa.h5ad'}


def now(): return datetime.now(timezone.utc).isoformat()
def dump(path, value): path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def source(dataset, data_dir):
    path = data_dir / FILES[dataset]
    keys = json.loads((ROOT / 'results/external_primary' / dataset / 'keys.json').read_text())
    assert sha(path) == keys['source_sha256'], 'Raw source has changed'
    a = ad.read_h5ad(path)
    x = a.X.tocsr().astype(np.float64)
    assert np.all(x.data >= 0) and np.allclose(x.data, np.round(x.data))
    libraries = np.asarray(x.sum(1)).ravel()
    assert np.all(libraries > 0)
    x = (sp.diags(10000 / libraries) @ x).tocsr()
    x.data = np.log1p(x.data)
    obs, var = a.obs.copy(), a.var.copy()
    del a
    return x, obs, var, keys


def similarity(x, y):
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / denom) if denom > 1e-12 else np.nan


def retrieval(query, reference):
    # Algebraic computation avoids n*n*g temporary arrays.
    dist = (np.sum(query ** 2, 1)[:, None] + np.sum(reference ** 2, 1)[None, :] - 2 * query @ reference.T) / query.shape[1]
    ties = np.isclose(dist, dist.min(1, keepdims=True), atol=1e-12, rtol=1e-10)
    credit = ties / ties.sum(1, keepdims=True)
    return dist, credit


def allocation(counts, n):
    capacity = counts // 2
    # Largest remainder allocation subject to half-sample capacity.
    desired = n * counts / counts.sum()
    alloc = np.minimum(np.floor(desired).astype(int), capacity)
    while alloc.sum() < n:
        residual = desired - alloc
        residual[alloc >= capacity] = -np.inf
        alloc[int(np.argmax(residual))] += 1
    assert alloc.sum() == n and np.all(2 * alloc <= counts)
    return alloc


def distinguishability(dataset, x, obs, var, keys):
    folder = OUT / dataset; folder.mkdir(parents=True, exist_ok=True)
    targets, strata = keys['test'], keys['strata']
    stratum_col = 'gemgroup' if dataset == 'norman' else 'batch'
    labels, stratum = obs.perturbation.astype(str).to_numpy(), obs[stratum_col].astype(str).to_numpy()
    names = obs.index.astype(str).to_numpy()
    gene_indices = var.index.get_indexer(keys['genes']); assert np.all(gene_indices >= 0)
    panel = x[:, gene_indices]
    cell_map = {name: i for i, name in enumerate(names)}
    # Frozen training controls only; no scoring/audit control cells enter these means.
    controls = np.stack([np.asarray(panel[[cell_map[c] for c in keys['control_partition'][s]['training']]].mean(0)).ravel() for s in strata])
    groups = [[np.flatnonzero((labels == t) & (stratum == s)) for s in strata] for t in targets]
    counts = np.array([[len(v) for v in g] for g in groups])
    n = int(np.min((counts // 2).sum(1)))
    allocations = np.stack([allocation(c, n) for c in counts])
    weights = allocations / n
    control = weights @ controls
    fixed = np.load(ROOT / 'results/external_primary' / dataset / 'fixed_predictions_g2000.npz')
    schema = json.loads((ROOT / 'results/external_primary' / dataset / 'score_schema.json').read_text())
    pred = fixed['predictions'] - fixed['training_control_reference'][:, None, :]
    # Reconstruct original observations to validate raw transformations and cell identities.
    full = np.stack([np.asarray(panel[np.flatnonzero(labels == t)].mean(0)).ravel() for t in targets])
    assert np.allclose(full, fixed['observations'], atol=1e-12, rtol=1e-10)
    selected = np.unique(np.concatenate([v for g in groups for v in g]))
    local_map = {int(row): i for i, row in enumerate(selected)}
    z = panel[selected].toarray()
    rng = np.random.default_rng(SEED + (dataset == 'tian'))
    permutations = np.asarray([rng.permutation(len(targets)) for _ in range(1000)])
    draw_indices = np.empty((200, 2, len(targets), n), dtype=np.int32)
    centroids = np.empty((200, 2, len(targets), len(gene_indices)), dtype=np.float32)
    rows, target_rows = [], []
    for draw in range(200):
        for ti, group in enumerate(groups):
            halves = [[], []]
            for si, members in enumerate(group):
                take = int(allocations[ti, si]); shuffled = rng.permutation(members)
                halves[0].extend(shuffled[:take]); halves[1].extend(shuffled[take:2*take])
            assert len(set(halves[0]) & set(halves[1])) == 0
            for half in range(2):
                draw_indices[draw, half, ti] = halves[half]
                centroids[draw, half, ti] = z[[local_map[int(i)] for i in halves[half]]].mean(0) - control[ti]
        reference = centroids[draw, 1].astype(float)
        queries = [('observed_split', centroids[draw, 0].astype(float))]
        queries += [(m, pred[:, schema['models'].index(m)]) for m in ['ridge', 'knn']]
        for model, query in queries:
            dist, credit = retrieval(query, reference)
            null = credit[np.arange(len(targets))[None, :], permutations].mean(1)
            accuracy = float(np.diag(credit).mean())
            rows.append(dict(dataset=dataset, draw=draw, model=model, accuracy=accuracy, n_targets=len(targets), cells_per_half=n,
                             random_label_mean=float(null.mean()), random_label_q025=float(np.quantile(null, .025)),
                             random_label_q975=float(np.quantile(null, .975))))
            for ti, target in enumerate(targets):
                target_rows.append(dict(dataset=dataset, draw=draw, model=model, target=target,
                                       correct_credit=float(credit[ti, ti]), predicted_target=';'.join(np.asarray(targets)[credit[ti] > 0]),
                                       true_distance=float(dist[ti, ti]), minimum_distance=float(dist[ti].min())))
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / 'matched_retrieval_draws.csv', index=False)
    pd.DataFrame(target_rows).to_csv(folder / 'matched_retrieval_targets.csv', index=False)
    summary = []
    for model, f in frame.groupby('model', sort=False):
        summary.append(dict(dataset=dataset, model=model, n_targets=len(targets), cells_per_half=n, draws=200,
                            accuracy_mean=float(f.accuracy.mean()), accuracy_q025=float(f.accuracy.quantile(.025)),
                            accuracy_q975=float(f.accuracy.quantile(.975)), chance=1/len(targets),
                            random_label_mean=float(f.random_label_mean.mean())))
    pd.DataFrame(summary).to_csv(folder / 'matched_retrieval_summary.csv', index=False)
    np.savez_compressed(folder / 'split_cell_indices.npz', indices=draw_indices, permutations=permutations,
                        stratum_allocation=allocations, row_cell_ids=np.asarray(names,dtype=str), targets=np.asarray(targets), strata=np.asarray(strata))
    np.savez_compressed(folder / 'split_responses.npz', responses=centroids, training_control=control,
                        fixed_model_responses=pred, genes=np.asarray(keys['genes']))
    dump(folder / 'split_metadata.json', dict(dataset=dataset, completed_utc=now(), original_observation_max_error=float(np.max(abs(full-fixed['observations']))),
         source_sha256=keys['source_sha256'], n_targets=len(targets), cells_per_half=n, technical_stratum_column=stratum_col,
         observed_metadata_columns=list(obs.columns), independent_biological_replicate_id_available=False,
         replicate_inference='gemgroup/batch labels alone do not establish biological independence; analysis is within-stratum technical splitting',
         genes=keys['genes'], target_order=targets, strata=strata, target_stratum_counts=counts.tolist(), allocation=allocations.tolist(),
         uncertainty='200 conditional cell partitions, not biological replicates or biological upper bounds', plan_sha256=sha(EVID/'analysis_plan.json')))
    print(dataset, 'matched retrieval', summary, flush=True)


def ablation(x, obs, var, keys):
    folder = OUT / 'support_ablation'; folder.mkdir(parents=True, exist_ok=True)
    targets, train, val, strata = keys['test'], keys['train'], keys['validation'], keys['strata']
    training = train + val
    all_targets = training + targets
    constituents = sorted(t for t in train if '_' not in t)
    withheld_union = sorted(set(g for t in targets for g in t.split('_')))
    labels, stratum = obs.perturbation.astype(str).to_numpy(), obs.gemgroup.astype(str).to_numpy()
    names = obs.index.astype(str).to_numpy(); cell_map = {name:i for i,name in enumerate(names)}
    ctl_indices = [cell_map[c] for s in strata for c in keys['control_partition'][s]['training']]
    feature_identities = [t for t in train if t not in withheld_union]
    feature_mask = np.isin(labels, feature_identities); feature_mask[ctl_indices] = True
    assert not np.any(np.isin(labels[feature_mask], targets + withheld_union))
    tmp = x[feature_mask]
    mean = np.asarray(tmp.mean(0)).ravel()
    variance = np.maximum(np.asarray(tmp.power(2).mean(0)).ravel()-mean**2, 0)
    panel_index = np.array(sorted(sorted(range(len(var)), key=lambda j:(-variance[j], str(var.index[j])))[:2000]))
    panel = x[:, panel_index]; del tmp
    genes = var.index[panel_index].astype(str).tolist()
    controls = np.stack([np.asarray(panel[[cell_map[c] for c in keys['control_partition'][s]['training']]].mean(0)).ravel() for s in strata])
    response, weights, counts = {}, {}, {}
    singleton_by_stratum = {}
    for t in all_targets:
        ix = np.flatnonzero(labels == t)
        counts[t] = len(ix)
        c = np.array([np.sum(stratum[ix] == s) for s in strata])
        weights[t] = c/c.sum()
        response[t] = np.asarray(panel[ix].mean(0)).ravel() - weights[t] @ controls
        if t in constituents:
            ix_s = [np.flatnonzero((labels == t)&(stratum == s)) for s in strata]
            assert all(len(q) > 0 for q in ix_s), 'Missing singleton stratum requires explicit amendment'
            singleton_by_stratum[t] = np.stack([np.asarray(panel[q].mean(0)).ravel() for q in ix_s]) - controls
    features = np.array([[float(g in t.split('_')) for g in constituents] for t in all_targets])
    responses = np.stack([response[t] for t in all_targets])
    records, exposure, predictions, schemas = [], [], [], []
    for ti, target in enumerate(targets):
        components = target.split('_')
        expected = sum(weights[target] @ singleton_by_stratum[g] for g in components)
        y = response[target]
        alternatives = sorted(set(constituents)-set(components))
        # Match removal count exactly and cell loss as closely as a deterministic
        # greedy match permits. No expression or prediction score determines controls.
        matched = []
        for g in components:
            other = min((a for a in alternatives if a not in matched), key=lambda a:(abs(counts[a]-counts[g]),a))
            matched.append(other)
        arms = [('support_2', []), ('support_1_a', [components[0]]), ('support_1_b', [components[1]]),
                ('support_0', components), ('size_control_1_a', [matched[0]]), ('size_control_1_b', [matched[1]]),
                ('size_control_2', matched)]
        for arm, remove in arms:
            keep = [i for i,t in enumerate(training) if t not in remove]
            assert not set(targets)&set(training) and all(g not in np.asarray(training)[keep] for g in remove)
            model = Ridge(alpha=1., fit_intercept=True).fit(features[keep], responses[keep])
            ridge = model.predict(features[[len(training)+ti]])[0]
            available = [g for g in components if g not in remove]
            additive = sum((weights[target] @ singleton_by_stratum[g] for g in available), np.zeros(len(genes)))
            for m, prediction in [('ridge', ridge), ('available_component_additive', additive), ('zero_response', np.zeros(len(genes)))]:
                residual = y - expected; predicted_residual = prediction - expected
                mse = float(np.mean((prediction-y)**2)); residual_energy=float(np.mean(residual**2))
                records.append(dict(target=target, arm=arm, model=m, direct_components_available=len(available),
                      train_identities=len(keep), train_cells=sum(counts[training[i]] for i in keep),
                      removed_identities=';'.join(remove), joint_response_mse=mse,
                      joint_response_cosine=similarity(prediction,y), residual_energy=residual_energy,
                      residual_skill=1-mse/residual_energy if residual_energy>0 else np.nan,
                      residual_cosine=similarity(predicted_residual,residual)))
                predictions.append(prediction)
                schemas.append(dict(target=target,arm=arm,model=m))
            for g in components:
                retained_doubles = [training[i] for i in keep if '_' in training[i] and g in training[i].split('_')]
                exposure.append(dict(target=target,arm=arm,component=g,direct_singleton_available=g not in remove,
                                     other_training_doubles=len(retained_doubles),other_training_double_identities=';'.join(retained_doubles),
                                     completely_unseen_in_training=not(g not in remove or retained_doubles),
                                     feature_nonzero_train_rows=int(features[keep,constituents.index(g)].sum())))
    frame = pd.DataFrame(records); frame.to_csv(folder/'target_metrics.csv',index=False)
    pd.DataFrame(exposure).to_csv(folder/'component_exposure.csv',index=False)
    pd.DataFrame(schemas).to_csv(folder/'prediction_index.csv',index=False)
    expected = np.stack([sum(weights[t]@singleton_by_stratum[g] for g in t.split('_')) for t in targets])
    np.savez_compressed(folder/'predictions.npz',predictions=np.stack(predictions),observations=np.stack([response[t] for t in targets]),
                        full_measured_additive=expected,targets=np.asarray(targets),genes=np.asarray(genes),training_features=features[:len(training)],
                        training_responses=responses[:len(training)],test_features=features[len(training):],training_targets=np.asarray(training))
    collapsed = frame.copy()
    collapsed['condition']=collapsed.arm.replace({'support_1_a':'support_1','support_1_b':'support_1','size_control_1_a':'size_control_1','size_control_1_b':'size_control_1'})
    metrics=['joint_response_mse','joint_response_cosine','residual_energy','residual_cosine']
    collapsed=collapsed.groupby(['target','condition','model'],sort=False)[metrics].mean().reset_index()
    collapsed.to_csv(folder/'target_metrics_collapsed.csv',index=False)
    summaries=[]
    rng=np.random.default_rng(SEED); bootstrap=rng.integers(0,len(targets),(2000,len(targets)))
    for (condition,model), f in collapsed.groupby(['condition','model'],sort=False):
        f=f.set_index('target').loc[targets]
        mse=f.joint_response_mse.to_numpy(); energy=f.residual_energy.to_numpy()
        bs=mse[bootstrap].mean(1)
        skill=1-mse.mean()/energy.mean()
        bskill=1-mse[bootstrap].mean(1)/energy[bootstrap].mean(1)
        summaries.append(dict(condition=condition,model=model,n_targets=len(targets),mse_mean=float(mse.mean()),
                 mse_target_bootstrap_q025=float(np.quantile(bs,.025)),mse_target_bootstrap_q975=float(np.quantile(bs,.975)),
                 residual_skill=float(skill),residual_skill_target_bootstrap_q025=float(np.quantile(bskill,.025)),
                 residual_skill_target_bootstrap_q975=float(np.quantile(bskill,.975)),
                 joint_cosine_mean=float(f.joint_response_cosine.mean()),residual_cosine_mean=float(f.residual_cosine.mean())))
    pd.DataFrame(summaries).to_csv(folder/'summary.csv',index=False)
    effects=[]
    for model in collapsed.model.unique():
        f=collapsed[collapsed.model==model].pivot(index='target',columns='condition',values='joint_response_mse').loc[targets]
        for a,b in [('support_0','support_2'),('support_1','support_2'),('support_0','size_control_2'),('support_1','size_control_1')]:
            delta=(f[a]-f[b]).to_numpy(); boot=delta[bootstrap].mean(1)
            effects.append(dict(model=model,contrast=f'{a} minus {b}',n_targets=len(targets),mean_mse_difference=float(delta.mean()),
                 target_bootstrap_q025=float(np.quantile(boot,.025)),target_bootstrap_q975=float(np.quantile(boot,.975)),
                 targets_higher_mse=int((delta>1e-12).sum()),targets_lower_mse=int((delta< -1e-12).sum()),targets_equal=int((abs(delta)<=1e-12).sum())))
    pd.DataFrame(effects).to_csv(folder/'paired_effects.csv',index=False)
    np.savez_compressed(folder/'target_bootstrap_indices.npz',indices=bootstrap)
    dump(folder/'metadata.json',dict(completed_utc=now(),source_sha256=keys['source_sha256'],plan_sha256=sha(EVID/'analysis_plan.json'),
         fixed_targets=targets,feature_selection_training_identities=feature_identities,excluded_singleton_union=withheld_union,
         feature_selection_cells=int(feature_mask.sum()),training_control_cell_ids=[names[i] for i in ctl_indices],genes=genes,
         training_identities=training,training_identity_cell_counts={t:counts[t] for t in training},
         normalization='10000 total counts/cell followed by log1p before averaging',
         residual_definition='predicted and observed joint response minus full measured, stratum-matched sum of component responses',
         output_basis='None; direct response Ridge with alpha 1 and unscaled constituent one-hot inputs',
         interpretation='Direct singleton removal only, not removal of all component exposure. Other training double perturbations retained.',
         bootstrap_interpretation='Conditional target bootstrap; targets share constituents and one experiment, so intervals are descriptive, not independent-experiment confidence intervals.'))
    print('ablation',pd.DataFrame(summaries).to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--mode',choices=['all','distinguishability','ablation'],default='all');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    started=now()
    for dataset in (['norman','tian'] if args.mode!='ablation' else ['norman']):
        print('loading',dataset,flush=True)
        x,obs,var,keys=source(dataset,args.data_dir)
        if args.mode!='ablation': distinguishability(dataset,x,obs,var,keys)
        if dataset=='norman' and args.mode!='distinguishability':ablation(x,obs,var,keys)
        del x,obs,var
    dump(OUT/'execution.json',dict(started_utc=started,completed_utc=now(),mode=args.mode,python=platform.python_version(),
          code_sha256=sha(Path(__file__)),plan_sha256=sha(EVID/'analysis_plan.json'),
          reproduction='python review/scripts/analysis_extension_20261008.py --data-dir /path/to/verified/h5ad --mode all'))


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
