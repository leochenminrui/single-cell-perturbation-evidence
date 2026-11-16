"""Recompute October 9 summaries from saved predictions, not success flags.

This verifier does not replace the independent normal-equation refits or raw
h5ad replay. run_all.sh executes those saved-input refits before calling it;
raw-count checks are explicitly identified as preserved prior validations.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-10)


def verify(root):
    root = Path(root)
    folder = root / 'results/measurement_value/validation'
    old = root / 'results/measurement_value/endpoint_comparisons/support_ablation'
    plan_path = root / 'evidence/measurement_value/validation/analysis_plan.json'
    plan = json.loads(plan_path.read_text())
    assert plan['alphas'] == [0.1, 1, 10] and plan['primary_alpha'] == 1
    for path, expected in plan['inputs'].items():
        assert digest(root / path) == expected, path
    with np.load(old / 'predictions.npz') as source, np.load(folder / 'ridge_predictions.npz') as saved:
        target_order = list(source['targets'])
        assert len(target_order) == len(set(target_order)) == 27
        assert np.array_equal(saved['targets'], source['targets'])
        assert np.array_equal(saved['genes'], source['genes'])
        assert np.array_equal(saved['observations'], source['observations'])
        assert np.array_equal(saved['full_measured_additive'], source['full_measured_additive'])
        observations = source['observations'].copy()
        additive = source['full_measured_additive'].copy()
        predictions = saved['predictions'].copy()
    index = pd.read_csv(folder / 'ridge_prediction_index.csv')
    metrics = pd.read_csv(folder / 'ridge_target_arm_metrics.csv')
    keys = ['target', 'alpha', 'arm']
    assert not index.duplicated(keys).any()
    assert index[keys].equals(metrics[keys])
    expected_arms = {'support_2', 'support_1_a', 'support_1_b', 'support_0',
                     'size_control_1_a', 'size_control_1_b', 'size_control_2'}
    expected = {(t, a, k) for t in target_order for a in plan['alphas'] for k in expected_arms}
    assert set(index.itertuples(index=False, name=None)) == expected
    assert predictions.shape == (567, len(observations[0]))
    lookup = {t: j for j, t in enumerate(target_order)}
    selected = [lookup[t] for t in index.target]
    truth = observations[selected]
    baseline = additive[selected]
    mse = ((predictions - truth) ** 2).mean(axis=1)
    base_mse = ((baseline - truth) ** 2).mean(axis=1)
    residual_mse = (((predictions - baseline) - (truth - baseline)) ** 2).mean(axis=1)
    close(metrics.joint_response_mse, mse)
    close(metrics.measured_additive_mse, base_mse)
    close(metrics.skill_relative_to_measured_additive_baseline, 1 - mse / base_mse)
    close(mse, residual_mse)
    # Rebuild the 23-target scope from exposure only, not accuracy.
    exposure = pd.read_csv(old / 'component_exposure.csv')
    remaining = exposure[exposure.arm == 'support_0'].groupby('target').other_training_doubles.min()
    representable = [t for t in target_order if remaining[t] > 0]
    assert len(representable) == 23
    assert representable == json.loads((old / 'representable_scope.json').read_text())['targets']
    assert np.array_equal(metrics.exposure_representable, metrics.target.isin(representable))
    populations = {'all_27': target_order, 'exposure_defined_23': representable}
    computed = index.copy()
    computed['mse'] = mse
    computed['condition'] = computed.arm.replace({'support_1_a': 'support_1', 'support_1_b': 'support_1',
                                                  'size_control_1_a': 'size_control_1', 'size_control_1_b': 'size_control_1'})
    collapsed = computed.groupby(['target', 'alpha', 'condition']).mse.mean()
    recorded = pd.read_csv(folder / 'ridge_target_condition_metrics.csv').set_index(['target', 'alpha', 'condition'])
    assert set(collapsed.index) == set(recorded.index)
    close(collapsed, recorded.loc[collapsed.index, 'joint_response_mse'])
    effects = pd.read_csv(folder / 'paired_effects.csv')
    expected_effects = {(p, a, c) for p in populations for a in plan['alphas'] for c in
                        ['support_0 minus support_2', 'support_1 minus support_2',
                         'support_0 minus size_control_2', 'support_1 minus size_control_1']}
    assert set(effects[['population', 'alpha', 'contrast']].itertuples(index=False, name=None)) == expected_effects
    for row in effects.itertuples():
        target = populations[row.population]
        changed, reference = row.contrast.split(' minus ')
        x = np.array([collapsed[t, row.alpha, changed] for t in target])
        y = np.array([collapsed[t, row.alpha, reference] for t in target])
        assert row.n_targets == len(target)
        close([row.reference_mean_mse, row.changed_mean_mse, row.mean_mse_difference, row.percent_change],
              [y.mean(), x.mean(), (x-y).mean(), 100 * (x.mean()/y.mean()-1)])
        assert (row.higher, row.lower, row.equal) == (int(((x-y)>1e-12).sum()), int(((x-y)<-1e-12).sum()), int((abs(x-y)<=1e-12).sum()))
    omissions = pd.read_csv(folder / 'leave_component_out.csv')
    expected_omissions = {(p, a, g) for p, ts in populations.items() for a in plan['alphas']
                          for g in {g for t in ts for g in t.split('_')}}
    assert len(omissions) == 216 and not omissions.duplicated(['population','alpha','excluded_component']).any()
    assert set(omissions[['population','alpha','excluded_component']].itertuples(index=False,name=None)) == expected_omissions
    for row in omissions.itertuples():
        target = populations[row.population]
        omitted = [t for t in target if row.excluded_component in t.split('_')]
        retained = [t for t in target if t not in omitted]
        assert row.excluded_targets.split(';') == omitted
        assert row.retained_targets.split(';') == retained
        assert (row.n_excluded, row.n_retained) == (len(omitted), len(retained))
        x = np.array([collapsed[t, row.alpha, 'support_0'] for t in retained])
        y = np.array([collapsed[t, row.alpha, 'support_2'] for t in retained])
        close([row.two_support_mean_mse, row.zero_support_mean_mse, row.mean_mse_difference, row.percent_change],
              [y.mean(), x.mean(), (x-y).mean(), 100*(x.mean()/y.mean()-1)])
    pairs = pd.read_csv(folder / 'paired_target_differences.csv')
    assert len(pairs) == 81 and not pairs.duplicated(['target','alpha']).any()
    for row in pairs.itertuples():
        x, y = collapsed[row.target,row.alpha,'support_0'], collapsed[row.target,row.alpha,'support_2']
        close([row.two_support_mse,row.zero_support_mse,row.paired_mse_difference,row.percent_change], [y,x,x-y,100*(x/y-1)])
    display = pd.read_csv(folder / 'main_panel_d_target_order.csv')
    assert len(display) == 27 and set(display.target) == set(target_order)
    assert display.alpha.eq(1).all() and set(display['rank']) == set(range(1,28))
    close(display.paired_mse_difference, [collapsed[t,1,'support_0']-collapsed[t,1,'support_2'] for t in display.target])
    # Keep the provenance of expensive raw-count validation separate from fresh saved-input replay.
    raw = json.loads((folder / 'raw_training_boundary_validation.json').read_text())
    meta = json.loads((old / 'metadata.json').read_text())
    assert raw['source_sha256'] == meta['source_sha256']
    assert raw['feature_panel_recovered_exactly'] and raw['no_test_or_removed_component_singleton_in_feature_selection']
    assert raw['response_max_absolute_error'] < 1e-11
    reference = json.loads((folder / 'reference_replay_validation.json').read_text())
    rpe = json.loads((folder / 'rpe1_reference_replay_validation.json').read_text())
    assert all(v['score_max_absolute_error'] < 1e-12 for v in reference.values())
    assert rpe['score_max_absolute_error'] < 1e-12 and rpe['biological_replicate_inference'] is False
    executions = {}
    for mode in ['sensitivity','reference','all']:
        path = folder / ('execution_' + mode + '.json')
        if path.exists():
            record = json.loads(path.read_text())
            assert record['analysis_plan_sha256'] == digest(plan_path)
            current_script = record['script_sha256'] == digest(root/'scripts/validate_analysis_20261009.py')
            if mode in ['sensitivity', 'reference']:
                assert current_script, 'Re-execute saved-input replay after changing its implementation'
            assert datetime.fromisoformat(record['completed_utc']) > datetime.fromisoformat(plan['recorded_utc'])
            executions[mode] = dict(completed_utc=record['completed_utc'], script_sha256=record['script_sha256'], matches_current_script=current_script)
    primary = effects[(effects.alpha == 1) & (effects.contrast == 'support_0 minus support_2')]
    return dict(verified_utc=datetime.now(timezone.utc).isoformat(),
                saved_prediction_rows_recomputed=len(index), all_target_arm_penalty_combinations_present=True,
                target_populations={k:len(v) for k,v in populations.items()},
                all_component_omissions_recomputed=len(omissions), all_paired_target_differences_recomputed=len(pairs),
                main_figure_displays_all_27_targets=True,
                primary_percent_changes=dict(zip(primary.population, primary.percent_change)),
                joint_additive_residual_squared_error_max_difference=float(abs(mse-residual_mse).max()),
                frozen_input_hashes_verified=len(plan['inputs']),
                saved_input_refit_execution_utc=executions,
                prior_raw_count_validation=dict(reexecuted_by_this_verifier=False, raw_cells=raw['all_original_raw_cells_visited'],
                    training_feature_cells=raw['feature_cells'], response_rows=raw['training_and_test_response_rows_recovered'],
                    response_max_absolute_error=raw['response_max_absolute_error']),
                raw_replay_command='python review/scripts/validate_analysis_20261009.py --data-dir /absolute/path/to/h5ad --mode raw')


if __name__ == '__main__':
    print(json.dumps(verify(Path(__file__).resolve().parents[1]), indent=2))
