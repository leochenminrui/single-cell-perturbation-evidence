#!/usr/bin/env python3
"""Read-only consistency checks for the saved review and reanalysis results.

Uses only Python's standard library and the small CSV/JSON inputs listed in the
JSON report. It does not load numerical arrays, refit models, regenerate results,
or certify omitted raw-data replay. Output goes to stdout; exit status is 0 only
when all checks pass. Example:
  python3 verify_compact_results.py --root /path/to/extracted/repository
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import fmean


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def near(actual, expected, label, *, absolute=2e-12, relative=1e-9):
    actual, expected = float(actual), float(expected)
    require(math.isfinite(actual) and math.isfinite(expected), label + ': nonfinite')
    require(math.isclose(actual, expected, rel_tol=relative, abs_tol=absolute),
            f'{label}: {actual} != {expected}')


def truth(value):
    require(value in ('True', 'False', True, False), f'Invalid boolean: {value!r}')
    return value is True or value == 'True'


def one(rows, **fields):
    matches = [r for r in rows if all(r[k] == v for k, v in fields.items())]
    require(len(matches) == 1, f'Expected one row for {fields}; found {len(matches)}')
    return matches[0]


def quantile(values, probability):
    """Linear empirical quantile, matching pandas/numpy's saved summaries."""
    values = sorted(values)
    position = (len(values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (position - lower) * (values[upper] - values[lower])


class Verification:
    def __init__(self, root):
        self.root = root
        self.review = root / 'review'
        self.inputs = set()
        self.checks = []

    def path(self, relative):
        self.inputs.add('review/' + relative)
        return self.review / relative

    def csv(self, relative):
        with self.path(relative).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    def json(self, relative):
        return json.loads(self.path(relative).read_text(encoding='utf-8'))

    def check(self, name, function):
        try:
            self.checks.append(dict(check=name, passed=True, details=function()))
        except Exception as error:
            self.checks.append(dict(check=name, passed=False,
                                    error=f'{type(error).__name__}: {error}'))

    def counts(self):
        directory = 'results/systematic_review/'
        studies = self.csv(directory + 'studies_current.csv')
        reports = self.csv(directory + 'reports_current.csv')
        tasks = self.csv(directory + 'mechanisms_current.csv')
        metrics = self.csv(directory + 'comparisons_current.csv')
        effects = self.csv(directory + 'recovered_effects_current.csv')
        key = lambda row: (row['Study_ID'], row['Independence_mechanism'])
        fixed = {key(r) for r in tasks if r['Design_class'] == 'Fixed targets; information changed'}
        by_id = {r['Direction_ID']: r for r in metrics}
        require(len(by_id) == len(metrics), 'Duplicate metric IDs')
        require(len({key(r) for r in tasks}) == len(tasks), 'Duplicate task IDs')
        require({key(r) for r in metrics} == {key(r) for r in tasks}, 'Task/metric parent mismatch')
        require(len({r['Study_ID'] for r in studies}) == len(studies), 'Duplicate studies')
        report_key = next(k for k in ('Report_ID', 'report_id', 'record_key') if k in reports[0])
        require(len({r[report_key] for r in reports}) == len(reports), 'Duplicate reports')
        native = {key(by_id[r['Direction_ID']]) for r in effects
                  if r['Reference_value'] and r['Comparison_value']
                  and key(by_id[r['Direction_ID']]) in fixed}
        partial = {k for k in fixed if k[0] == 'SUP0294' and 'FIXED_DONOR_CYTOKINES' in k[1]}
        require(len(partial) == 1 and not partial & native, 'CellFlow partial recovery became an original pair')
        actual = dict(studies=len(studies), reports=len(reports),
                      comparison_studies=len({r['Study_ID'] for r in metrics}),
                      tasks=len(tasks), metrics=len(metrics), fixed_target_tasks=len(fixed),
                      original_numeric_pair_tasks=len(native), including_partial_numeric_tasks=len(native | partial))
        expected = dict(studies=230, reports=246, comparison_studies=196, tasks=481,
                        metrics=1031, fixed_target_tasks=79, original_numeric_pair_tasks=23,
                        including_partial_numeric_tasks=24)
        require(actual == expected, f'Current scientific counts: {actual}')
        stored = self.json(directory + 'current_counts.json')
        for key_name, stored_name in [('studies', 'studies'), ('reports', 'reports'),
                                     ('comparison_studies', 'comparison_studies'),
                                     ('tasks', 'mechanisms'), ('metrics', 'metric_rows')]:
            require(actual[key_name] == stored[stored_name], f'Stale count: {stored_name}')
        scopes = self.json('evidence/literature_synthesis/source_scope/integrated_scopes.json')
        complete = sum(bool(r['integrated_scope_complete']) for r in scopes)
        require((len(scopes), complete, len(scopes) - complete) == (35, 24, 11), 'Scope completion counts')
        require(not one(scopes, scope_id='CT-B5')['integrated_scope_complete'], 'chemCPA scope falsely completed')
        return dict(**actual, source_scopes=len(scopes), completed_scopes=complete, unresolved_scopes=11)

    def strict_chem_cpa(self):
        claim = one(self.csv('results/literature_synthesis/core_claims/core_claim_judgments.csv'), Claim_ID='CORE_COMPONENT')
        sensitivity = one(self.csv('results/systematic_review/quality_sensitivity_current.csv'), Claim_ID='CORE_COMPONENT')
        record = json.loads(claim['Full_sensitivity_record'])
        require(record == json.loads(sensitivity['Full_sensitivity_record']), 'C17/C32 sensitivity record mismatch')
        # Direct indexing distinguishes the intentionally empty strict set from a missing field.
        require(record['strict_completion_retained_candidate_ids'] == [], 'Strict set not empty')
        require(record['integrated_strict_retained_candidate_ids'] == [], 'Integrated strict set not empty')
        require(record['integrated_strict_retained_candidate_count'] == 0, 'Integrated strict count not zero')
        require(claim['Strict_retained_candidate_IDs'] == sensitivity['Retained_candidate_IDs'] == '', 'Strict candidate list mismatch')
        require(int(claim['Strict_retained_candidate_count']) == int(sensitivity['Retained_candidate_locations']) == 0, 'C17/C32 strict count mismatch')
        strict = record['after_strict_completion_filter']
        require(strict == record['integrated_strict_conclusion'] == claim['Restricted_core_conclusion'] == sensitivity['Interpretation'], 'Strict conclusion/source mismatch')
        require(strict != record['after_scope_filter'], 'Strict conclusion fell back to descriptive scope')
        require(len(record['matched_target_retained_candidate_ids']) == 2, 'Descriptive endpoint candidates lost')
        for row in (claim, sensitivity):
            require(row['Strict_candidate_source_field'] == 'strict_completion_retained_candidate_ids', 'Wrong candidate tier')
            require(row['Strict_conclusion_source_field'] == 'after_strict_completion_filter', 'Wrong conclusion tier')
        effects = self.csv('results/systematic_review/recovered_effects_current.csv')
        values = {}
        for endpoint, first, second in [('r2all', .92, .77), ('r2de', .85, .38)]:
            row = one(effects, Direction_ID='REV8-B5-DIRECT_SINGLE_SUPPORT-' + endpoint)
            near(row['Reference_value'], first, endpoint + ' reference')
            near(row['Comparison_value'], second, endpoint + ' comparison')
            near(row['Delta_comparison_minus_reference'], second - first, endpoint + ' difference')
            values[endpoint] = [first, second]
        return dict(strict_candidates=0, descriptive_endpoint_candidates=2, reported_values=values,
                    strict_conclusion_bound_to='after_strict_completion_filter')

    def norman(self):
        prefix = 'results/measurement_value/endpoint_comparisons/support_ablation/'
        scope = self.json(prefix + 'representable_scope.json')
        metadata = self.json(prefix + 'metadata.json')
        original = set(metadata['fixed_targets'])
        represented, excluded = set(scope['targets']), set(scope['excluded'])
        require((len(original), len(represented), len(excluded)) == (27, 23, 4), 'Norman populations changed')
        require(not represented & excluded and represented | excluded == original, 'Norman 27/23 partition')
        require(set(self.json('results/external_primary/norman/keys.json')['test']) == original, 'Original fixed Norman targets changed')
        validation = self.csv('results/measurement_value/validation/population_condition_summary.csv')
        outputs = {}
        for population, detail_name, summary_name, effects_name, targets in [
            ('all_27', 'target_metrics_collapsed.csv', 'summary.csv', 'paired_effects.csv', original),
            ('exposure_defined_23', 'representable_target_metrics.csv', 'representable_summary.csv', 'representable_paired_effects.csv', represented)]:
            details = self.csv(prefix + detail_name)
            summaries = self.csv(prefix + summary_name)
            effects = self.csv(prefix + effects_name)
            require(set(r['target'] for r in details) == targets, population + ' target coverage')
            by_arm = {}
            for summary in summaries:
                selected = [r for r in details if r['condition'] == summary['condition'] and r['model'] == summary['model']]
                require(len(selected) == len(targets) and len({r['target'] for r in selected}) == len(targets), population + ' arm coverage')
                mean = fmean(float(r['joint_response_mse']) for r in selected)
                near(mean, summary['mse_mean'], population + ' saved mean')
                require(int(summary['n_targets']) == len(targets), population + ' summary denominator')
                if summary['model'] == 'ridge':
                    by_arm[summary['condition']] = {r['target']: float(r['joint_response_mse']) for r in selected}
                    val = one(validation, population=population, alpha='1.0', condition=summary['condition'])
                    near(mean, val['mse_mean'], population + ' independent alpha1 summary')
            differences = [by_arm['support_0'][t] - by_arm['support_2'][t] for t in sorted(targets)]
            effect = one(effects, model='ridge', contrast='support_0 minus support_2')
            near(fmean(differences), effect['mean_mse_difference'], population + ' paired difference')
            higher, lower = sum(d > 1e-12 for d in differences), sum(d < -1e-12 for d in differences)
            require((higher, lower) == ((18, 9) if population == 'all_27' else (15, 8)), population + ' opposing target results')
            require((int(effect['targets_higher_mse']), int(effect['targets_lower_mse'])) == (higher, lower), population + ' paired direction totals')
            increase = 100 * fmean(differences) / fmean(by_arm['support_2'].values())
            require(round(increase, 1) == (20.2 if population == 'all_27' else 17.9), population + ' reported percent increase')
            outputs[population] = dict(targets=len(targets), support_2_mse=fmean(by_arm['support_2'].values()),
                                       support_0_mse=fmean(by_arm['support_0'].values()), percent_increase=increase,
                                       higher_error_targets=higher, lower_error_targets=lower)
        config = self.json('config/external_validation.json')
        require(config['response_components'] == 20, 'Original Ridge response PCA dimension')
        selected = {}
        for dataset, expected_alpha in [('norman', 10), ('tian', 100)]:
            fits = self.json(f'results/external_primary/{dataset}/fitting.json')
            for panel in (1000, 2000):
                rows = [r for r in fits if r['model'] == 'ridge' and r['panel'] == panel]
                choice = one([r for r in rows if 'selected' in r])['selected']['alpha']
                minimum = min((r for r in rows if 'validation_mse' in r), key=lambda r: r['validation_mse'])['params']['alpha']
                require(choice == minimum == expected_alpha, 'Original validation-selected Ridge alpha')
                selected[f'{dataset}_g{panel}'] = choice
        outputs['ridge_design_records'] = dict(original_response_pca_components=20,
                                               original_selected_alpha=selected,
                                               separate_ablation_output_basis=metadata['output_basis'])
        require('alpha 1' in metadata['output_basis'] and 'None' in metadata['output_basis'], 'Separate direct-response Ridge basis record')
        return outputs

    def acquisition(self):
        prefix = 'results/acquisition_policy/evaluation/'
        choices = self.csv(prefix + 'choices_before_outcomes.csv')
        complete = self.csv(prefix + 'complete_target_table.csv')
        outcomes = self.csv(prefix + 'target_decision_outcomes.csv')
        summaries = self.csv(prefix + 'policy_summary.csv')
        contrasts = self.csv(prefix + 'policy_contrasts.csv')
        random = self.csv(prefix + 'random_reference.csv')
        require(len(choices) == len(complete) == 27 and len(outcomes) == 81, 'Acquisition target/policy counts')
        require(len({(r['target'], r['policy']) for r in outcomes}) == 81, 'Duplicate acquisition outcome')
        require({r['target'] for r in choices} == {r['target'] for r in complete}, 'Choice/complete-table targets')
        primary = [r for r in choices if truth(r['exposure_representable'])]
        agree = sum(r['variance_choice'] == r['coverage_choice'] for r in primary)
        require(len(primary) == 23 and agree == 22, 'Coverage 22/23 choices')
        for summary in summaries:
            rows = [r for r in outcomes if r['policy'] == summary['policy'] and
                    (summary['population'] == 'all_27' or truth(r['exposure_representable']))]
            require(len(rows) == int(summary['n_targets']), 'Policy summary denominator')
            near(fmean(float(r['mse']) for r in rows), summary['mean_mse'], 'Policy mean')
        selected = [r for r in outcomes if r['policy'] == 'target_design_variance' and truth(r['exposure_representable'])]
        require(len(selected) == 23, 'Primary variance policy count')
        for row in selected:
            near((float(row['component_a_mse']) + float(row['component_b_mse'])) / 2,
                 row['exact_random_expected_mse'], 'Exact two-action random expectation')
        policy_mean = fmean(float(r['mse']) for r in selected)
        random_mean = fmean(float(r['exact_random_expected_mse']) for r in selected)
        near(random_mean, one(random, population='exposure_defined_23')['exact_expected_mse'], 'Stored random mean')
        contrast = one(contrasts, population='exposure_defined_23', reference='random')
        difference = policy_mean - random_mean
        percent = 100 * difference / random_mean
        near(difference, contrast['mean_mse_difference'], 'Policy/random difference')
        near(percent, contrast['percent_difference'], 'Policy/random percent difference')
        require(round(policy_mean, 6) == .003831 and round(random_mean, 6) == .004013, 'Published policy means')
        require(round(percent, 2) == -4.53 and round(difference * 1e4, 2) == -1.82, 'Published policy contrast')
        lower = float(contrast['descriptive_target_bootstrap_q025'])
        upper = float(contrast['descriptive_target_bootstrap_q975'])
        require(lower < 0 < upper and (round(lower * 1e4, 2), round(upper * 1e4, 2)) == (-4.18, .25), 'Published interval must span zero')
        better = sum(float(r['mse']) < float(r['exact_random_expected_mse']) for r in selected)
        worse = sum(float(r['mse']) > float(r['exact_random_expected_mse']) for r in selected)
        require((better, worse) == (int(contrast['better_targets']), int(contrast['worse_targets'])) == (12, 11), 'Uneven policy outcomes')
        return dict(targets=27, primary_targets=23, choices_matching_coverage=agree,
                    policy_mse=policy_mean, exact_random_mse=random_mean,
                    mean_difference=difference, percent_difference=percent,
                    stored_target_resampling_interval=[lower, upper], better_targets=better, worse_targets=worse,
                    interval_verification='Stored bounds and published rounding; bootstrap draws not recomputed')

    def retrieval(self):
        checked = 0
        for dataset, n_targets in [('norman', 27), ('tian', 20)]:
            for prefix, draws_file, summary_file, keys in [
                (f'results/measurement_value/endpoint_comparisons/{dataset}/', 'matched_retrieval_draws.csv', 'matched_retrieval_summary.csv', ('model',)),
                (f'results/measurement_value/batch_retrieval/{dataset}/', 'reciprocal_averaged_draws.csv', 'summary.csv', ('condition', 'model'))]:
                draws = self.csv(prefix + draws_file)
                summaries = self.csv(prefix + summary_file)
                if keys == ('condition', 'model'):
                    # The batch summary retains the earlier, larger cell-budget
                    # reference; its draws live with that original analysis.
                    original = self.csv(f'results/measurement_value/endpoint_comparisons/{dataset}/matched_retrieval_draws.csv')
                    draws.extend(dict(r, condition='original_saved_budget') for r in original)
                groups = defaultdict(list)
                for row in draws:
                    groups[tuple(row[k] for k in keys)].append(row)
                require(len(summaries) == len(groups), 'Retrieval summary/group count')
                for summary in summaries:
                    group = groups[tuple(summary[k] for k in keys)]
                    values = [float(r['accuracy']) for r in group]
                    require(len(group) == len({r['draw'] for r in group}) == int(summary['draws']) == 200, 'Matched technical draw count')
                    require(int(summary['n_targets']) == n_targets, 'Retrieval target denominator')
                    near(summary['chance'], 1 / n_targets, 'Retrieval chance')
                    for field, actual in [('accuracy_mean', fmean(values)), ('accuracy_q025', quantile(values, .025)), ('accuracy_q975', quantile(values, .975))]:
                        near(actual, summary[field], 'Matched retrieval ' + field)
                    checked += 1
        return dict(summary_groups_checked=checked, draws_per_group=200,
                    interpretation='Conditional technical draws; no raw-cell replay or biological replication claim')

    def rpe1(self):
        prefix = 'results/rpe1_replay/'
        saved = self.json(prefix + 'verification.json')
        transitions = self.csv(prefix + 'transition_9cells_source.csv')
        require((saved['targets'], saved['genes'], saved['technical_strata']) == (547, 2000, 56), 'RPE1 design counts')
        require([r['k'] for r in saved['budgets']] == [2, 4, 8, 16, 20], 'RPE1 budgets')
        for budget in saved['budgets']:
            require({p['pool'] for p in budget['pools']} == {'R1', 'R2'}, 'RPE1 technical pools')
            for pool in budget['pools']:
                shared = pool['shared_p1_p0'][0] - pool['shared_p1_p0'][1]
                nonshared = pool['nonshared_p1_p0'][0] - pool['nonshared_p1_p0'][1]
                near(nonshared - shared, pool['mean_delta'], 'RPE1 paired advantage change')
                require(pool['reference_quantiles'][0] <= pool['mean_delta'] <= pool['reference_quantiles'][1] and pool['mcse'] > 0, 'RPE1 uncertainty bounds')
        groups = defaultdict(list)
        for row in transitions:
            groups[(row['k'], row['metric'], row['tolerance'])].append(row)
        for key, rows in groups.items():
            require(len(rows) == len({(r['shared'], r['nonshared']) for r in rows}) == 9, 'RPE1 transition grid')
            for pool in ('R1', 'R2'):
                require(sum(int(r[pool]) for r in rows) == 547, f'RPE1 transition total {key} {pool}')
        crossing = one(transitions, k='4', metric='pearson', tolerance='0.01', shared='p0', nonshared='p1')
        budget4 = one(saved['budgets'], k=4)
        require(int(crossing['same_path_both_pools']) == budget4['p0_to_p1_both_pools_at_0_01'] == 86, 'RPE1 86-target crossing intersection')
        require(int(crossing['same_path_both_pools']) <= min(int(crossing['R1']), int(crossing['R2'])), 'RPE1 crossing intersection exceeds a pool')
        differences = self.csv('results/measurement_value/validation/rpe1_reference_model_differences.csv')
        for pool in budget4['pools']:
            row = one(differences, technical_pool=pool['pool'], budget='4', metric='pearson')
            near(row['shared_paired_difference'], pool['shared_p1_p0'][0] - pool['shared_p1_p0'][1], 'Independent RPE1 shared summary')
            near(row['nonshared_paired_difference'], pool['nonshared_p1_p0'][0] - pool['nonshared_p1_p0'][1], 'Independent RPE1 nonshared summary')
            near(row['paired_difference_change'], pool['mean_delta'], 'Independent RPE1 change')
        return dict(targets=547, genes=2000, technical_strata=56, budgets=5, transition_groups=len(groups),
                    crossings_both_pools=86, crossings_by_pool={p: int(crossing[p]) for p in ('R1', 'R2')},
                    k4_advantage_changes={p['pool']: p['mean_delta'] for p in budget4['pools']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path, help='Repository root containing review/')
    arguments = parser.parse_args()
    verification = Verification(arguments.root.resolve())
    for name, function in [('review_counts_and_source_scopes', verification.counts),
                           ('strict_chemCPA_and_reported_values', verification.strict_chem_cpa),
                           ('Norman_populations_summaries_and_Ridge_designs', verification.norman),
                           ('acquisition_policy_saved_results', verification.acquisition),
                           ('matched_and_batch_retrieval_summaries', verification.retrieval),
                           ('RPE1_saved_summary_relationships', verification.rpe1)]:
        verification.check(name, function)
    passed = all(row['passed'] for row in verification.checks)
    report = dict(status='passed' if passed else 'failed',
                  checked_utc=datetime.now(timezone.utc).isoformat(), root=str(verification.root),
                  scope='Saved CSV/JSON consistency only; no arrays, model fitting, source audit, raw replay or bootstrap recomputation',
                  runtime_dependencies='Python 3 standard library only',
                  input_files=sorted(verification.inputs), checks=verification.checks,
                  files_written=0)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
