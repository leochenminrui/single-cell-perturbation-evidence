"""Post hoc retrieval diagnostics using saved fixed predictions only.

No fitting, gene selection, target selection, or primary analysis is changed.
The 1,000-gene and 2,000-gene panels use their respective saved fits; this is
panel-plus-saved-fit sensitivity, not rescoring one fit on nested gene subsets.
"""
from pathlib import Path
from math import comb
from itertools import combinations
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import scipy

from paired_reference import identity_retrieval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/measurement_value/identity_sensitivity'
SEED = 20261005
DRAWS = 10000
ATOL, RTOL = 1e-12, 1e-10
VARIANTS = [
    ('euclidean', False), ('cosine', False), ('pearson', False),
    ('cosine', True), ('pearson', True),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distances(pred, obs, metric, common_centroid=False):
    x, y = pred.copy(), obs.copy()
    if common_centroid:
        center = y.mean(0)
        x -= center
        y -= center
    if metric == 'euclidean':
        return np.mean((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    if metric == 'pearson':
        x -= x.mean(1, keepdims=True)
        y -= y.mean(1, keepdims=True)
    norms = np.linalg.norm(x, axis=1)[:, None] * np.linalg.norm(y, axis=1)[None, :]
    if np.any(norms <= ATOL):
        return None
    return 1 - (x @ y.T) / norms


def tie_matrix(distance):
    return np.isclose(distance, distance.min(1, keepdims=True), atol=ATOL, rtol=RTOL)


def exact_subset_expectation(distance, size):
    """Uniform distractor subsets; true identity always retained; exact tie credit."""
    n = len(distance)
    scores = []
    for i, row in enumerate(distance):
        tied = np.isclose(row, row[i], atol=ATOL, rtol=RTOL)
        better = (row < row[i]) & ~tied
        b, e = int(better.sum()), int(tied.sum()) - 1
        w = n - 1 - b - e
        total = 0.
        for a in range(max(0, size - 1 - w), min(e, size - 1) + 1):
            total += comb(e, a) * comb(w, size - 1 - a) / (a + 1)
        scores.append(total / comb(n - 1, size - 1))
    return np.asarray(scores)


def subset_draw_scores(distance, size, distractors):
    n = len(distance)
    accuracy = np.zeros(len(distractors))
    for i in range(n):
        chosen = distractors[:, i, :size - 1]
        values = np.column_stack((np.full(len(chosen), distance[i, i]), distance[i, chosen]))
        tied = np.isclose(values, values.min(1, keepdims=True), atol=ATOL, rtol=RTOL)
        accuracy += tied[:, 0] / tied.sum(1) / n
    return accuracy


def fmt_credit(value):
    return str(int(round(value))) if np.isclose(value, round(value)) else f'{value:.2f}'


def validate_exact_expectation():
    """Compare the closed form with exhaustive candidate subsets, including ties."""
    example = np.array([[2., 1., 2., 4., 5.], [0., 3., 2., 3., 5.],
                        [4., 4., 1., 5., 6.], [0., 1., 2., 6., 6.],
                        [2., 2., 2., 2., 2.]])
    maximum_error = 0.
    for size in range(1, len(example) + 1):
        exact = exact_subset_expectation(example, size)
        for i, row in enumerate(example):
            scores = []
            for subset in combinations([j for j in range(len(row)) if j != i], size - 1):
                values = row[[i, *subset]]
                ties = np.isclose(values, values.min(), atol=ATOL, rtol=RTOL)
                scores.append(ties[0] / ties.sum())
            error = abs(exact[i] - np.mean(scores))
            maximum_error = max(maximum_error, float(error))
            assert error < 1e-14
    return maximum_error


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    exhaustive_error = validate_exact_expectation()
    original = json.loads((ROOT / 'config/external_validation.json').read_text())
    source_paths = [ROOT / 'config/external_validation.json', Path(__file__), ROOT / 'scripts/paired_reference.py']
    reproduction, full_rows, subset_rows, target_rows, offset_rows, baseline_rows = [], [], [], [], [], []
    for dataset_index, dataset in enumerate(['norman', 'tian']):
        source = ROOT / 'results/external_primary' / dataset
        schema = json.loads((source / 'score_schema.json').read_text())
        models, targets = schema['models'], schema['targets']
        source_paths.extend([source / 'score_schema.json', source / 'keys.json'])
        n = len(targets)
        rng_perm = np.random.default_rng(SEED + dataset_index)
        permutations = np.asarray([rng_perm.permutation(n) for _ in range(DRAWS)])
        rng_subset = np.random.default_rng(SEED + 100 + dataset_index)
        uniforms = rng_subset.random((DRAWS, n, n))
        uniforms[:, np.arange(n), np.arange(n)] = np.inf
        distractors = np.argsort(uniforms, axis=2)[:, :, :n - 1]
        for size in [5, 10, n - 1, n]:
            baseline_rows.append(dict(dataset=dataset, candidate_count=size,
                uniform_random_query_accuracy=1 / size,
                always_one_label_full_set_accuracy=1 / n,
                majority_class_full_set_accuracy=1 / n,
                explanation='One query per response identity; full-set classes are balanced. The 1/n constant-label baseline applies to the full set, whereas 1/k is query-wise chance for k retained candidates.'))
        for genes in [1000, 2000]:
            pred_path = source / f'fixed_predictions_g{genes}.npz'
            identity_path = source / f'identity_retrieval_g{genes}.csv'
            source_paths.extend([pred_path, identity_path])
            fixed = np.load(pred_path)
            predictions = fixed['predictions'] - fixed['training_control_reference'][:, None, :]
            observations = fixed['observations'] - fixed['training_control_reference']
            assert predictions.shape == (n, len(models), genes)
            existing = pd.read_csv(identity_path).set_index('model')
            for model_index, model in enumerate(models):
                pred = predictions[:, model_index]
                primary = identity_retrieval(pred, observations, original['permutations'], original['seed'])
                for field, value in primary.items():
                    old = float(existing.loc[model, field])
                    assert np.isclose(value, old, atol=1e-14, rtol=1e-12), (dataset, genes, model, field, value, old)
                    reproduction.append(dict(dataset=dataset, genes=genes, model=model, field=field,
                        saved=old, reproduced=value, absolute_difference=abs(old-value)))
                d = distances(pred, observations, 'euclidean')
                # A common gene vector cancels; target-specific control removal does not.
                vectors = {'test_response_centroid': observations.mean(0),
                           'mean_training_control': fixed['training_control_reference'].mean(0)}
                for label, vector in vectors.items():
                    moved = distances(pred - vector, observations - vector, 'euclidean')
                    error = float(np.max(np.abs(d - moved)))
                    assert np.allclose(d, moved, rtol=1e-10, atol=1e-12)
                    assert np.array_equal(tie_matrix(d), tie_matrix(moved))
                    offset_rows.append(dict(dataset=dataset, genes=genes, model=model,
                        common_vector=label, maximum_absolute_distance_change=error,
                        nearest_neighbor_ties_identical=True,
                        target_specific_control_range=float(np.ptp(fixed['training_control_reference'], axis=0).max())))
                # Collapse all queries to one identical predicted response. Any such full-set
                # nearest-neighbor rule has exactly 1/n average accuracy, including fractional ties.
                collapsed = np.repeat(pred.mean(0)[None, :], n, axis=0)
                collapsed_ties = tie_matrix(distances(collapsed, observations, 'euclidean'))
                collapse_accuracy = np.trace(collapsed_ties / collapsed_ties.sum(1, keepdims=True)) / n
                assert np.isclose(collapse_accuracy, 1 / n, atol=1e-14)
                for metric, centered in VARIANTS:
                    key = dict(dataset=dataset, genes=genes, model=model, distance=metric,
                        common_test_centroid_removed=centered, candidate_count=n)
                    distance = distances(pred, observations, metric, centered)
                    if distance is None:
                        full_rows.append({**key, 'status': 'Undefined: zero-norm prediction or response',
                            'accuracy': np.nan, 'correct_credit': np.nan,
                            'chance': 1 / n, 'constant_response_euclidean_accuracy': collapse_accuracy})
                        continue
                    ties = tie_matrix(distance)
                    credit = ties / ties.sum(1, keepdims=True)
                    observed = np.diag(credit)
                    null = credit[np.arange(n)[None, :], permutations].mean(1)
                    full_rows.append({**key, 'status': 'Evaluable',
                        'accuracy': float(observed.mean()), 'correct_credit': float(observed.sum()),
                        'chance': 1 / n, 'constant_response_euclidean_accuracy': collapse_accuracy,
                        'permutation_draws': DRAWS, 'permutation_mean': float(null.mean()),
                        'permutation_q025': float(np.quantile(null, .025)),
                        'permutation_q975': float(np.quantile(null, .975)),
                        'permutation_p_descriptive': float((1 + (null >= observed.mean()).sum()) / (DRAWS + 1)),
                        'distinct_argmin_candidates': int(np.any(ties, axis=0).sum()),
                        'largest_candidate_prediction_fraction': float(credit.mean(0).max())})
                    for i, target in enumerate(targets):
                        target_rows.append({**key, 'query_target': target, 'correct_credit': observed[i],
                            'nearest_candidates': ';'.join(np.asarray(targets)[ties[i]]),
                            'nearest_tie_count': int(ties[i].sum()),
                            'true_candidate_distance': float(distance[i, i]),
                            'minimum_distance': float(distance[i].min())})
                    for size in [5, 10, n - 1, n]:
                        exact = exact_subset_expectation(distance, size)
                        sampled = subset_draw_scores(distance, size, distractors)
                        mcse = float(sampled.std(ddof=1) / np.sqrt(DRAWS))
                        assert abs(float(sampled.mean() - exact.mean())) <= max(8 * mcse, 1e-12)
                        subset_rows.append({**key, 'candidate_count': size,
                            'exact_expected_accuracy': float(exact.mean()),
                            'random_subset_mean_accuracy': float(sampled.mean()),
                            'random_subset_q025': float(np.quantile(sampled, .025)),
                            'random_subset_q975': float(np.quantile(sampled, .975)),
                            'random_subset_draws': DRAWS, 'mean_accuracy_mcse': mcse,
                            'chance': 1 / size,
                            'candidate_sampling': 'True candidate retained; k-1 distractors uniformly sampled without replacement separately for each fixed query; same sampled subsets reused across models, metrics and panels.'})
    frames = {'primary_reproduction': reproduction, 'full_candidate_results': full_rows,
              'candidate_subset_results': subset_rows, 'query_results': target_rows,
              'common_offset_invariance': offset_rows, 'baselines': baseline_rows}
    for name, rows in frames.items():
        pd.DataFrame(rows).to_csv(OUT / f'{name}.csv', index=False)
    full = pd.DataFrame(full_rows)
    table = [r'\begin{table}[htbp]', r'\centering\small',
        r'\caption{Post hoc response-identity retrieval sensitivities using saved fits and the complete candidate sets. Entries are correct matches (fractional ties allowed): ridge / nearest-neighbor regressor. Euc: mean squared Euclidean distance; Cos: one minus cosine similarity; Cor: one minus Pearson correlation; +C: subtract the common observed response centroid before computing the profile distance. Both vectors first have their own target-specific training-control offset removed.}',
        r'\label{tab:identity-sensitivity}', r'\begin{tabular}{llccccc}\toprule',
        r'Dataset & Genes & Euc & Cos & Cor & Cos+C & Cor+C\\\midrule']
    for dataset in ['norman', 'tian']:
        for genes in [1000, 2000]:
            entries = []
            for metric, centered in VARIANTS:
                chosen = full[(full.dataset == dataset) & (full.genes == genes) &
                    (full.distance == metric) & (full.common_test_centroid_removed == centered)].set_index('model')
                entries.append(' / '.join(fmt_credit(chosen.loc[m, 'correct_credit']) for m in ['ridge', 'knn']))
            table.append(f'{dataset.title()} ({27 if dataset == "norman" else 20}) & {genes:,} & ' + ' & '.join(entries) + r'\\')
    table.extend([r'\bottomrule\end{tabular}', r'\end{table}', ''])
    (OUT / 'identity_sensitivity_table.tex').write_text('\n'.join(table))
    manifest = dict(analysis_status='Post hoc reviewer-requested sensitivity; primary endpoints unchanged',
        seed=SEED, permutation_draws=DRAWS, candidate_subset_draws=DRAWS,
        original_reproduction_seed=original['seed'], original_reproduction_draws=original['permutations'],
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
        tie_atol=ATOL, tie_rtol=RTOL,
        seed_streams={'label_permutations': 'seed + dataset_index (Norman=0, Tian=1)',
            'candidate_subsets': 'seed + 100 + dataset_index'},
        uncertainty='Permutation ranges describe random reassignment of labels; candidate-subset ranges describe random distractor selection conditional on fixed queries. Neither is a biological confidence interval or independent-target inference. Full-set accuracy is exactly measured for these finite candidate sets.',
        gene_panel_scope='Each panel uses its existing panel-specific saved model fits. No retraining or new gene selection was performed; panel changes do not isolate gene number from its original saved fit.',
        primary_reproduction_maximum_absolute_difference=float(pd.DataFrame(reproduction).absolute_difference.max()),
        exact_subset_formula_exhaustive_tie_check_maximum_error=exhaustive_error,
        input_sha256={str(p.relative_to(ROOT)): sha(p) for p in source_paths},
        output_rows={key: len(value) for key, value in frames.items()})
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (OUT / 'METHODS_AND_RESULTS.md').write_text('''# Fixed-prediction response-identity sensitivities

These post hoc checks use the saved converged predictions for the existing 27 Norman and 20 Tian test identities. All primary Euclidean retrieval results and their original 200-permutation summaries are reproduced before sensitivity calculations. Each response vector first has its own target-specific, stratum-matched training-control mean removed. Euclidean matching uses mean squared gene-wise distance. Cosine matching uses one minus the normalized inner product; Pearson matching additionally centers each vector across genes. Profile distances are also evaluated after subtracting the same observed test-response centroid from every predicted and observed vector. This common subtraction changes profile geometry but cancels from Euclidean distance. Zero-norm profile comparisons are reported as undefined. The 1,000- and 2,000-gene results use their respective existing saved fits, so this panel comparison does not isolate gene number from the original model fit.

Candidate sensitivity retains each query's true identity and selects 4, 9, n-2 or n-1 distractors uniformly without replacement from its other n-1 candidates. The script computes exact expected accuracy from each query's rank and ties. It also samples 10,000 sets of query-specific distractors to describe candidate-composition variation; sampled sets are reused across models, metrics and panels. Their 2.5th--97.5th percentiles are conditional randomization ranges, not biological confidence intervals. Full-set label randomization uses 10,000 common permutations and descriptive plus-one upper-tail probabilities without multiplicity adjustment. Every identity contributes one query, giving balanced classes: uniform chance and any constant full-set label prediction equal 1/n. Identical mean-response predictions also give exactly 1/n under fractional tie credit. No target bootstrap or binomial confidence interval is presented because the fixed identities are neither an independent biological sample nor a random sample from a specified target population.

The machine-readable tables contain every model, panel and distance, including undefined and unfavorable outcomes. The primary candidate sets and the primary result remain unchanged. See identity_sensitivity_table.tex for the compact full-set table. Candidate-subset and permutation distributions answer separate conditional questions and must not be interpreted as cross-experiment generalization.
''')
    print(json.dumps({'out': str(OUT), 'rows': manifest['output_rows'],
        'primary_reproduction_max_difference': manifest['primary_reproduction_maximum_absolute_difference']}, indent=2))
    print(full[full.model.isin(['ridge', 'knn'])][['dataset', 'genes', 'model', 'distance', 'common_test_centroid_removed', 'correct_credit', 'permutation_q025', 'permutation_q975', 'permutation_p_descriptive']].to_string(index=False))


if __name__ == '__main__':
    main()
