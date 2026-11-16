"""Post hoc signed influence decomposition of the frozen singleton decision case.

Recompute losses from saved predictions without fitting or changing any policy.
All 23 exposure-defined primary targets remain in the reported estimand.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from review_art_style import publication_style, BLUE, CLAY, INK

R = Path(__file__).resolve().parents[1]
SOURCE = R / 'results/acquisition_policy/evaluation'
O = R / 'results/acquisition_policy/target_influence'
NAMED = ('ZC3HAV1_CEBPE', 'AHR_FEV')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    started = datetime.now(timezone.utc).isoformat()
    O.mkdir(parents=True, exist_ok=True)
    names = ['predictions_and_observations.npz', 'prediction_index.csv',
             'choices_before_outcomes.csv', 'all_available_action_outcomes.csv',
             'target_decision_outcomes.csv', 'policy_summary.csv',
             'selection_execution.json', 'evaluation_execution.json',
             'selection_inputs.npz']
    inputs = {str((SOURCE / n).relative_to(R)): sha(SOURCE / n) for n in names}
    original_plan = R / 'evidence/acquisition_policy/evaluation/analysis_plan.json'
    inputs[str(original_plan.relative_to(R))] = sha(original_plan)
    selection = json.loads((SOURCE / 'selection_execution.json').read_text())
    evaluation = json.loads((SOURCE / 'evaluation_execution.json').read_text())
    assert sha(original_plan) == selection['plan_sha256'] == evaluation['plan_sha256']
    assert sha(SOURCE / 'choices_before_outcomes.csv') == selection['choices_sha256']
    assert selection['choices_sha256'] == evaluation['choices_sha256']
    assert sha(SOURCE / 'selection_inputs.npz') == selection['selection_input_sha256']
    assert selection['completed_utc'] < evaluation['started_utc']
    assert selection['outcome_arrays_accessed'] == []

    choices = pd.read_csv(SOURCE / 'choices_before_outcomes.csv')
    index = pd.read_csv(SOURCE / 'prediction_index.csv').fillna('')
    saved_arms = pd.read_csv(SOURCE / 'all_available_action_outcomes.csv').fillna('')
    saved_policies = pd.read_csv(SOURCE / 'target_decision_outcomes.csv')
    with np.load(SOURCE / 'predictions_and_observations.npz') as z:
        predictions = z['predictions']
        observed = dict(zip(z['targets'], z['observations']))
        p = len(z['genes'])
    assert len(index) == len(predictions) == 108 and p == 2000
    index['mse_recomputed'] = [float(np.mean((pred-observed[t])**2))
                               for pred, t in zip(predictions, index.target)]
    merged = index.merge(saved_arms, on=['target', 'arm', 'acquired'],
                         validate='one_to_one')
    assert len(merged) == 108
    max_arm_error = float(np.max(np.abs(merged.mse_recomputed-merged.mse)))
    assert max_arm_error < 1e-15

    rows = []
    policy_rows = []
    for c in choices.itertuples(index=False):
        arms = merged[merged.target == c.target].set_index('arm')
        one = arms[arms.acquired.isin([c.component_a, c.component_b])].set_index('acquired')
        loss_a = float(one.loc[c.component_a, 'mse_recomputed'])
        loss_b = float(one.loc[c.component_b, 'mse_recomputed'])
        random_loss = (loss_a + loss_b) / 2
        variance_loss = float(one.loc[c.variance_choice, 'mse_recomputed'])
        coverage_loss = float(one.loc[c.coverage_choice, 'mse_recomputed'])
        assert arms.loc['support_0', 'train_identities'] == 207
        assert set(one.train_identities) == {208}
        assert arms.loc['support_2', 'train_identities'] == 209
        gain = random_loss-variance_loss
        rows.append(dict(
            target=c.target, primary_exposure_defined=bool(c.exposure_representable),
            component_a=c.component_a, component_b=c.component_b,
            variance_choice=c.variance_choice, coverage_choice=c.coverage_choice,
            choices_agree=c.variance_choice == c.coverage_choice,
            component_a_mse=loss_a, component_b_mse=loss_b,
            random_expected_mse=random_loss, variance_mse=variance_loss,
            coverage_mse=coverage_loss,
            no_acquisition_mse=float(arms.loc['support_0', 'mse_recomputed']),
            both_measured_mse=float(arms.loc['support_2', 'mse_recomputed']),
            random_minus_variance_mse=gain,
            variance_selects_lower_error=variance_loss < max(loss_a, loss_b),
            hindsight_best_mse=min(loss_a, loss_b),
            variance_regret=variance_loss-min(loss_a, loss_b),
            baseline_training_identities=207, after_one_training_identities=208,
            baseline_training_cells=int(arms.loc['support_0', 'train_cells']),
            component_a_cells=int(one.loc[c.component_a, 'acquired_cells']),
            component_b_cells=int(one.loc[c.component_b, 'acquired_cells']),
            variance_acquired_cells=int(one.loc[c.variance_choice, 'acquired_cells']),
            coverage_acquired_cells=int(one.loc[c.coverage_choice, 'acquired_cells']),
            variance_choice_gain=float(c.gain_a if c.variance_choice == c.component_a else c.gain_b),
            gain_a=float(c.gain_a), gain_b=float(c.gain_b),
            other_double_coverage_a=int(c.coverage_a), other_double_coverage_b=int(c.coverage_b)))
        for policy, loss in [('target_design_variance', variance_loss),
                             ('least_coverage', coverage_loss), ('random', random_loss)]:
            old = saved_policies[(saved_policies.target == c.target) & (saved_policies.policy == policy)]
            assert len(old) == 1 and abs(loss-float(old.mse.iloc[0])) < 1e-15
            policy_rows.append(dict(target=c.target, policy=policy,
                                    primary_exposure_defined=bool(c.exposure_representable),
                                    mse_recomputed=loss, saved_mse=float(old.mse.iloc[0]),
                                    absolute_recomputation_difference=abs(loss-float(old.mse.iloc[0]))))
    all_targets = pd.DataFrame(rows)
    primary = all_targets[all_targets.primary_exposure_defined].copy()
    assert len(primary) == 23 and len(all_targets) == 27
    assert not np.any(np.isclose(primary.component_a_mse, primary.component_b_mse, atol=1e-12, rtol=0))
    net = float(primary.random_minus_variance_mse.sum())
    pos = float(primary.loc[primary.random_minus_variance_mse > 0, 'random_minus_variance_mse'].sum())
    neg = float(primary.loc[primary.random_minus_variance_mse < 0, 'random_minus_variance_mse'].sum())
    assert abs(net-(pos+neg)) < 1e-15 and net > 0
    primary['contribution_to_mean_gain'] = primary.random_minus_variance_mse / len(primary)
    primary['signed_share_of_net_gain_percent'] = 100*primary.random_minus_variance_mse/net
    primary['named_pair_in_request'] = primary.target.isin(NAMED)
    primary['gain_rank_descending'] = primary.random_minus_variance_mse.rank(ascending=False, method='first').astype(int)
    primary['primary_denominator'] = 23
    assert np.isclose(primary.signed_share_of_net_gain_percent.sum(), 100)
    named = primary[primary.named_pair_in_request]
    assert set(named.target) == set(NAMED)
    named_gain = float(named.random_minus_variance_mse.sum())
    best = int(primary.variance_selects_lower_error.sum())
    agree = int(primary.choices_agree.sum())
    assert (best, agree) == (12, 22)
    means = {k: float(primary[k].mean()) for k in ['random_expected_mse', 'variance_mse', 'coverage_mse']}
    summary = dict(
        status='Post hoc influence decomposition; all 23 primary targets retained; no model refit or new policy selection.',
        primary_n=23, saved_total_n=27, experimental_source_count=1,
        mean_mse=means, net_summed_gain=net, mean_gain=net/23,
        percent_lower_mean_mse=100*(1-means['variance_mse']/means['random_expected_mse']),
        positive_gain_sum=pos, negative_gain_sum=neg,
        targets_with_positive_gain=int((primary.random_minus_variance_mse > 0).sum()),
        targets_with_negative_gain=int((primary.random_minus_variance_mse < 0).sum()),
        gain_quantiles={str(q): float(primary.random_minus_variance_mse.quantile(q)) for q in [0, .25, .5, .75, 1]},
        named_targets=list(NAMED), named_summed_gain=named_gain,
        named_share_of_signed_net_gain_percent=100*named_gain/net,
        named_share_of_positive_gains_only_percent=100*named_gain/pos,
        other_21_summed_gain=net-named_gain,
        variance_coverage_choice_agreement=agree, variance_lower_error_choice_count=best,
        denominator_definition='Sum of random expected MSE minus variance-rule MSE over all 23 targets, including negative contributions; not a positive-only sum, absolute gain sum, or count of successful choices.',
        decision_unit='Each target has its own starting set of 207 training identities; one singleton acquisition raises it to 208. Not a shared global acquisition budget or equal cell/cost budget.',
        selection_timing='Response-free selection interface; retrospective case specified after existing support-ablation results were known, with choices frozen before the separate case evaluation.',
        influence_timing='This named-pair concentration and full distribution were calculated after the selection-case outcomes were known. No target is excluded from the primary estimate.')
    primary.to_csv(O / 'primary_target_influence.csv', index=False)
    all_targets.to_csv(O / 'all_27_target_outcomes_recomputed.csv', index=False)
    pd.DataFrame(policy_rows).to_csv(O / 'all_policy_losses_recomputed.csv', index=False)
    dump(O / 'influence_summary.json', summary)

    ordered = primary.sort_values('random_minus_variance_mse', ascending=False)
    with plt.rc_context(publication_style()):
        fig, ax = plt.subplots(figsize=(7.15, 6.35))
        fig.subplots_adjust(left=.31, right=.95, bottom=.13, top=.85)
        for y, row in enumerate(ordered.itertuples(index=False)):
            x = row.random_minus_variance_mse*1000
            color = BLUE if x > 0 else CLAY
            ax.plot([0, x], [y, y], color=color, lw=1.5)
            ax.scatter(x, y, color=color, s=27, zorder=3)
        ax.axvline(0, color=INK, lw=.9)
        ax.set_yticks(range(len(ordered)), [t.replace('_', ' + ') for t in ordered.target], fontsize=9)
        for label, target in zip(ax.get_yticklabels(), ordered.target):
            if target in NAMED:
                label.set_weight('bold')
        ax.set_ylim(len(ordered)-.4, -.7)
        ax.set_xlim(-.85, 1.83)
        ax.set_xticks([-.5, 0, .5, 1, 1.5])
        ax.set_xlabel(r'Random expected MSE $-$ variance-rule MSE ($\times10^{-3}$)', fontsize=9.2)
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        sec = ax.secondary_xaxis('top', functions=(lambda x: x/(1000*net)*100,
                                                   lambda x: x*(1000*net)/100))
        sec.set_xlabel('Signed share of the net summed gain (%)', fontsize=9.2)
        sec.set_xticks([-10, 0, 10, 20, 30, 40])
        fig.text(.04, .97, 'Distribution of acquisition benefit across all 23 targets', fontsize=11)
        fig.text(.04, .926, f'The two bold targets contribute {100*named_gain/net:.1f}% of net gain', fontsize=10)
        fig.text(.31, .027, 'Positive: lower error than random; negative: higher error', fontsize=9)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        outside = []
        for text in fig.findobj(Text):
            if text.get_visible() and text.get_text():
                box = text.get_window_extent(renderer)
                if box.width and box.height and (box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width+1 or box.y1 > fig.bbox.height+1):
                    outside.append(text.get_text())
        assert not outside, outside
        for ext in ['pdf', 'svg', 'png']:
            fig.savefig(O / f'decision_case_influence.{ext}', dpi=240)
        plt.close(fig)

    tex = r'''\paragraph{Concentration of the singleton-selection gain.}
We decomposed the mean benefit across all 23 primary targets after the selection-case outcomes were known. For target $t$, let $g_t=L_{t,R}-L_{t,V}$, where $L_{t,R}$ is the exact random-action expected MSE and $L_{t,V}$ is the variance-rule MSE. The signed contribution of a target set $S$ is
\begin{equation}
 H_S=\frac{\sum_{t\in S}g_t}{\sum_{t=1}^{23}g_t}.
\end{equation}
The denominator includes both beneficial and harmful choices. Twelve targets had positive gains and eleven had negative gains, summing to $@@POS@@\times10^{-3}$ and $@@NEG@@\times10^{-3}$, respectively. The net summed gain was $@@NET@@\times10^{-3}$, corresponding to mean gain $@@MEAN@@\times10^{-4}$.

ZC3HAV1 + CEBPE and AHR + FEV contributed $@@ZC@@\times10^{-3}$ and $@@AHR@@\times10^{-3}$: together, @@NETSHARE@@\% of the signed net gain (Fig.~\ref{fig:decision_influence}). Their share of the positive contributions alone was @@POSSHARE@@\%, a different denominator. All 23 targets remain in the primary estimate. The full distribution explains how the rule achieved @@PCT@@\% lower mean MSE than random while choosing the lower-error action for only 12/23 targets. Its agreement with least coverage on 22/23 choices further limits the gain attributable to the variance criterion itself.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.96\textwidth]{figures/decision_case_influence.pdf}
\caption{All 23 primary targets contribute to the reported singleton-selection contrast. Each point shows exact random-action expected MSE minus variance-rule MSE for one fixed target; horizontal segments connect the contrast to zero. The upper axis divides each signed contribution by the net sum over all 23 targets. Blue and terracotta indicate lower and higher error than random expectation, respectively. Bold target labels identify the two contributions quantified in the text. Ordering and emphasis are post hoc descriptive displays; no target was removed from the primary estimate.}
\label{fig:decision_influence}
\end{figure}
'''
    values = {'@@POS@@': f'{pos*1e3:.5f}', '@@NEG@@': f'{neg*1e3:.5f}',
              '@@NET@@': f'{net*1e3:.5f}', '@@MEAN@@': f'{net/23*1e4:.5f}',
              '@@ZC@@': f'{float(named.set_index("target").loc[NAMED[0], "random_minus_variance_mse"])*1e3:.5f}',
              '@@AHR@@': f'{float(named.set_index("target").loc[NAMED[1], "random_minus_variance_mse"])*1e3:.5f}',
              '@@NETSHARE@@': f'{100*named_gain/net:.1f}', '@@POSSHARE@@': f'{100*named_gain/pos:.1f}',
              '@@PCT@@': f'{summary["percent_lower_mean_mse"]:.2f}'}
    for token, value in values.items():
        tex = tex.replace(token, value)
    assert '@@' not in tex
    figure_start = tex.index(r'\begin{figure}')
    (O / 'decision_case_influence_S5.tex').write_text(tex[:figure_start])
    (O / 'decision_case_influence_figure.tex').write_text(tex[figure_start:])
    (O / 'README.md').write_text('''# Singleton decision influence

This is a post hoc decomposition of the frozen primary 23-target decision case,
not a new selection rule, refit, exclusion analysis, or prospective experiment.
Positive gain is exact random-action expected MSE minus variance-rule MSE.
The denominator is the signed net sum across all 23 primary targets.

Run `python review/scripts/decision_influence_20261009.py` from the
revision directory using its configured environment. The script recomputes
108 arm losses and all 81 policy losses from saved predictions, checks them
against the frozen case, and retains all 27 target results. Only the original
23 exposure-defined targets enter the primary influence distribution.

`primary_target_influence.csv` contains every primary target, both action
losses, all policies, training counts, acquired cell counts, signed gains and
denominator-specific shares. `influence_summary.json` defines the denominators
and analysis timing. The PDF/SVG/PNG display every primary target. The S5 include
is separate from the master manuscript. Source inputs are not modified.
''')
    for rel, digest in inputs.items():
        assert sha(R / rel) == digest, rel
    dump(O / 'verification.json', dict(
        passed=True, actor='Codex AI; numerical recomputation, not human independent screening',
        actual_started_utc=started, actual_completed_utc=datetime.now(timezone.utc).isoformat(),
        analysis_intent='Post hoc contribution decomposition requested after the existing case outcomes were available.',
        script_sha256=sha(__file__), inputs_sha256=inputs,
        original_inputs_unchanged=True, arm_losses_recomputed=108,
        policy_losses_recomputed=81, primary_policy_losses=69,
        primary_targets=23, max_arm_loss_difference=max_arm_error,
        max_policy_loss_difference=max(x['absolute_recomputation_difference'] for x in policy_rows),
        model_refits=0, all_primary_targets_retained=True,
        original_choices_reused_without_reselection=True,
        original_selection_completed_utc=selection['completed_utc'],
        original_evaluation_started_utc=evaluation['started_utc'],
        signed_share_sum=float(primary.signed_share_of_net_gain_percent.sum()),
        figure_point_count=23, text_outside_artboard=outside))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
