"""Publication artwork from archived outputs; no fitting or inferential reanalysis.

One shared style, with layouts chosen for each scientific comparison. Main figures
and the supplement use the same artboard width and embedded font families.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from review_art_style import publication_style

R = Path(__file__).resolve().parents[1]
INK = '#111111'
BLUE, CLAY, COAL, OLIVE = '#526781', '#AC7661', '#535863', '#AC7661'
C = [BLUE, CLAY, COAL, OLIVE]
GUIDE = '#D8DADD'
W = 7.15
DATASETS = [('norman', 'Norman · K562'), ('tian', 'Tian · neurons')]
PAIRS = [('ridge', 'knn'), ('ridge', 'perturbation_mean'),
         ('knn', 'perturbation_mean'), ('ridge', 'control_mean'),
         ('knn', 'control_mean'), ('perturbation_mean', 'control_mean')]
PAIR_LABELS = ['Ridge − KNN', 'Ridge − pert. mean', 'KNN − pert. mean',
               'Ridge − control', 'KNN − control', 'Pert. − control']

collection = Path('/System/Library/Fonts/HelveticaNeue.ttc')
if collection.exists():
    from fontTools.ttLib import TTFont
    cache = Path(matplotlib.get_cachedir()) / 'minrui_typefaces'
    cache.mkdir(exist_ok=True)
    for i, label in [(0, 'Regular'), (1, 'Bold')]:
        target = cache / f'HelveticaNeue-{label}.ttf'
        if not target.exists():
            font = TTFont(collection, fontNumber=i)
            font.save(target)
            font.close()
        font_manager.fontManager.addfont(str(target))
FONT = 'Helvetica Neue' if 'Helvetica Neue' in {x.name for x in font_manager.fontManager.ttflist} else 'Arial'
plt.rcParams.update({
    'font.family': FONT, 'font.size': 9, 'axes.labelsize': 9,
    'axes.titlesize': 9.6, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
    'ytick.color': INK, 'axes.edgecolor': INK, 'axes.linewidth': .9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 1.65, 'lines.markersize': 4.1,
    'lines.solid_capstyle': 'round', 'mathtext.fontset': 'stix',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'legend.frameon': False, 'legend.fontsize': 8.5,
    'legend.handlelength': 1.6, 'legend.handletextpad': .55,
    'figure.facecolor': 'white', 'axes.titleweight': 'regular',
    'axes.labelpad': 5, 'xtick.major.pad': 4, 'ytick.major.pad': 4,
    'savefig.facecolor': 'white',
})
QA = {}


def save(fig, name):
    output = R / 'outputs/figures'
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f'{name}.pdf')
    plt.close(fig)


def title(ax, letter, text, letter_x=None):
    ax.set_title(text, loc='left', pad=11)
    pos = ax.get_position()
    ax.figure.text(pos.x0 - .055 if letter_x is None else letter_x,
                   pos.y1 + 11 / 72 / ax.figure.get_figheight(), letter,
                   fontsize=11.5, weight='bold', va='baseline')


def clean(ax, horizontal=False):
    ax.tick_params(length=3.2, width=.9)
    ax.set_axisbelow(True)
    if horizontal:
        ax.spines.left.set_visible(False)
        ax.tick_params(axis='y', length=0)


def budget(ax, ks=(2, 4, 8, 16, 32), label=True, stratified=False):
    ax.set_xscale('log', base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(1.75, 36)
    if label:
        ax.set_xlabel('Controls per stratum\nper reference, $k$' if stratified else r'Controls per reference, $k$')
    clean(ax)


def arm_key(ax, loc='best', **kwargs):
    handles = [Line2D([], [], color=BLUE, marker='o', lw=1.65, label='Shared'),
               Line2D([], [], color=CLAY, marker='s', mfc='white', mew=1.2,
                      lw=1.65, label='Nonshared')]
    return ax.legend(handles=handles, loc=loc, **kwargs)


def arm_curve(ax, x, y, arm, **kwargs):
    col, marker = (BLUE, 'o') if arm == 'shared' else (CLAY, 's')
    return ax.plot(x, y, color=col, marker=marker, mfc=col if arm == 'shared' else 'white',
                   mew=1.1, **kwargs)


def fig3():
    sim = pd.read_csv(R / 'results/simulation/confirmation/pooled_summary.csv').query("metric == 'pearson'")
    fig = plt.figure(figsize=(W, 4.95))
    positions = [[.115, .595, .345, .29], [.625, .595, .325, .29],
                 [.115, .135, .345, .29], [.625, .135, .325, .29]]
    axes = [fig.add_axes(p) for p in positions]
    ax = axes[0]
    title(ax, 'A', 'Resolution across scenarios', letter_x=.035)
    scenarios = [('common_only', 'Common-only', COAL, 'o', '-'),
                 ('separated', 'Separated', BLUE, 's', '-'),
                 ('near_tie', 'Near tie', COAL, '^', ':'),
                 ('reference_dependent', 'Reference-dependent', OLIVE, 'D', '--')]
    for scenario, label, col, marker, ls in scenarios:
        f = sim[(sim.scenario == scenario) & (sim.arm == 'shared')]
        ax.plot(f.k, f.resolved_fraction, color=col, marker=marker, ls=ls,
                mfc='white' if scenario == 'reference_dependent' else col, mew=1.1, zorder=3)
    ax.text(2.1, 1.075, 'Common-only', fontsize=8.5)
    ax.text(2.12, .86, 'Separated', fontsize=8.5)
    ax.text(2.15, .27, 'Reference-dependent', fontsize=8.5)
    ax.text(4.1, .08, 'Near tie', fontsize=8.5)
    ax.set(ylabel='Certified fraction', ylim=(-.06, 1.18), yticks=[0, .5, 1])
    budget(ax)
    ax = axes[1]
    title(ax, 'B', 'False decisions for near ties', letter_x=.55)
    for arm in ['shared', 'nonshared']:
        f = sim[(sim.scenario == 'near_tie') & (sim.arm == arm)]
        arm_curve(ax, f.k, f.false_decisive_rate*100, arm)
    f = sim[(sim.scenario == 'near_tie') & (sim.arm == 'shared')]
    ax.plot(f.k, f.joint_false_decisive_rate*100, '^-', color=INK, label='Joint rule')
    handles = [Line2D([], [], color=BLUE, marker='o', label='Shared'),
               Line2D([], [], color=CLAY, marker='s', mfc='white', label='Nonshared'),
               Line2D([], [], color=INK, marker='^', label='Joint rule')]
    ax.legend(handles=handles, loc='upper left', borderaxespad=.2, labelspacing=.35)
    ax.annotate('3 / 320', (32, float(f.joint_false_decisive_rate.iloc[-1])*100),
                xytext=(-2, 9), textcoords='offset points', ha='right', fontsize=8.5)
    ax.set(ylabel='Realizations (%)', ylim=(-.25, 6.5), yticks=[0, 2, 4, 6])
    budget(ax)
    ax = axes[2]
    title(ax, 'C', 'Bias with separated model quality', letter_x=.035)
    for arm in ['shared', 'nonshared']:
        f = sim[(sim.scenario == 'separated') & (sim.arm == arm)]
        arm_curve(ax, f.k, f.bias, arm)
    ax.axhline(0, color=INK, lw=.9)
    ax.set(ylabel='Mean − ideal advantage', ylim=(-.135, .01), yticks=[-.12, -.08, -.04, 0])
    budget(ax)
    arm_key(ax, loc='lower right', borderaxespad=.25, labelspacing=.35)
    ax = axes[3]
    title(ax, 'D', 'Held-out reference stability', letter_x=.55)
    # The joint-calibration archive stores each comparison once, tagged shared.
    cal = pd.read_csv(R / 'results/simulation/confirmation/conditional_calibration.csv')
    cal = cal[(cal.metric == 'pearson') & (cal.arm == 'shared')]
    vals = cal.heldout_joint_probability.to_numpy()
    bins = np.r_[np.arange(.94, .998, .005), 1.00001]
    ax.hist(vals, bins=bins, color=BLUE, edgecolor='white', linewidth=.85)
    ax.axvline(.95, ymax=.77, color=CLAY, ls=(0, (4, 3)), lw=1.5)
    ax.text(.952, 200, '0.95', fontsize=8.5)
    ax.text(.035, .94, f'{sum(vals == 1):,} / {len(vals):,} at 1.000', transform=ax.transAxes,
            va='top', fontsize=8.5)
    ax.set(xlim=(.94, 1.002), xlabel='Frequency in 1,000 new draws', ylabel='Certified comparisons',
           yscale='log', ylim=(.8, 17000), xticks=[.94, .96, .98, 1], yticks=[1, 10, 100, 1000])
    ax.yaxis.set_minor_locator(NullLocator())
    clean(ax)
    save(fig, 'Fig3')


def ordered_pair(frame, a, b):
    out = frame[(frame.model_i == a) & (frame.model_j == b)].copy()
    if out.empty:
        out = frame[(frame.model_i == b) & (frame.model_j == a)].copy()
        for arm in ['shared', 'nonshared']:
            lo, hi = out[arm+'_q025'].copy(), out[arm+'_q975'].copy()
            out[arm+'_advantage'] *= -1
            out[arm+'_q025'], out[arm+'_q975'] = -hi, -lo
        out['stable_direction'] *= -1
    return out.sort_values('k_per_stratum_per_reference')


def fig4():
    fig = plt.figure(figsize=(W, 6.4))
    frames = {ds: pd.read_csv(R / f'results/external_primary/{ds}/global_comparisons_g2000_tol0.01.csv').query("metric == 'pearson'") for ds, _ in DATASETS}
    lefts = [.265, .675]
    width = .28
    row_bottoms = [.823 - i*.083 for i in range(6)]
    # Six aligned comparisons retain the entire budget response, with no forest
    # display or repeated coefficient table. Each miniature has a numerical y axis.
    for j, (ds, name) in enumerate(DATASETS):
        fig.text(lefts[j]-.055, .945, 'AB'[j], weight='bold', fontsize=11.5)
        fig.text(lefts[j], .945, name, fontsize=9.6)
        for i, (a, b) in enumerate(PAIRS):
            p = ordered_pair(frames[ds], a, b)
            ax = fig.add_axes([lefts[j], row_bottoms[i], width, .058])
            all_q = np.r_[p.shared_q025, p.shared_q975, p.nonshared_q025, p.nonshared_q975]
            lo = min(0., all_q.min())
            hi = max(.01, all_q.max())
            span = hi-lo
            ax.set_ylim(lo-.10*span, hi+.18*span)
            ax.axhline(0, color=INK, lw=.8, zorder=0)
            for arm, col in [('shared', BLUE), ('nonshared', CLAY)]:
                x = p.k_per_stratum_per_reference
                ax.fill_between(x, p[arm+'_q025'], p[arm+'_q975'], color=col, alpha=.16, lw=0)
                arm_curve(ax, x, p[arm+'_advantage'], arm, ms=3.4, lw=1.5)
            budget(ax, label=False)
            ax.spines.bottom.set_visible(False)
            ax.tick_params(axis='x', length=0, labelbottom=i == 5, pad=3)
            # Explicit, locally scaled ticks keep the small comparisons readable.
            ticks = [0, .1] if j == 0 and i == 0 else [0, .01] if j == 1 and i == 0 else [0, .4] if j == 0 and i in [1,2] else [0, .8] if j == 0 else [0, -.005] if j == 1 and i == 1 else [0, -.02] if j == 1 and i == 2 else [0, .15]
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{v:g}'))
            ax.tick_params(axis='y', length=2.8, labelsize=8.2, pad=3)
            if j == 0:
                fig.text(.025, row_bottoms[i]+.029, PAIR_LABELS[i], va='center', fontsize=8.8)
        fig.text(lefts[j]+width/2, .347, 'Controls per stratum\nper reference, $k$', ha='center', va='top', fontsize=9)
        ax = fig.add_axes([lefts[j], .087, width, .142])
        title(ax, 'CD'[j], 'Target identity recovery', letter_x=lefts[j]-.055)
        models = ['ridge', 'knn', 'perturbation_mean', 'control_mean']
        v = pd.read_csv(R / f'results/external_primary/{ds}/identity_retrieval_g2000.csv').set_index('model').loc[models]
        n = 27 if ds == 'norman' else 20
        ax.bar(np.arange(4), v.accuracy, width=.48, color=COAL, zorder=2)
        for i, rate in enumerate(v.accuracy):
            ax.text(i, rate+.035, f'{round(rate*n):d}/{n}', ha='center', va='bottom', fontsize=8.5)
        ax.axhline(float(v.chance.iloc[0]), color=INK, ls=(0, (2.5, 2.5)), lw=1, zorder=1)
        ax.set(xticks=np.arange(4), xticklabels=['Ridge', 'KNN', 'Pert.\nmean', 'Control'],
               ylim=(0, 1.0), xlim=(-.55, 3.55), yticks=[0, .5, 1])
        if j == 0:
            ax.set_ylabel('Correct fraction')
        clean(ax)
    handles = [Line2D([], [], color=BLUE, marker='o', label='Shared', ms=4),
               Line2D([], [], color=CLAY, marker='s', mfc='white', label='Nonshared', ms=4)]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.256, .920), ncol=2,
               columnspacing=1.1, borderaxespad=0, fontsize=8.5)
    fig.text(.025, .902, 'Pearson advantage', fontsize=9)
    save(fig, 'Fig4')


def figs1():
    fig = plt.figure(figsize=(W, 4.8))
    axes = [fig.add_axes(p) for p in [[.115, .60, .345, .29], [.625, .60, .325, .29],
                                     [.115, .14, .345, .29], [.625, .14, .325, .29]]]
    approx = pd.read_csv(R/'results/method_checks/normalization_approximation.csv')
    ax = axes[0]
    title(ax, 'A', 'Normalization approximation', letter_x=.035)
    for col, label, color, mark in [('first_abs_error', 'Ratio of means', CLAY, 's'), ('second_abs_error', 'Second order', BLUE, 'o')]:
        f = approx.groupby('k')[col].mean()
        ax.plot(f.index, f.values, marker=mark, label=label, color=color, mfc='white' if mark == 's' else color, mew=1.1)
    budget(ax)
    ax.set(ylabel='Mean absolute error', yscale='log')
    ax.legend(fontsize=8.5, labelspacing=.35)
    ax.yaxis.set_minor_locator(NullLocator())
    ax = axes[1]
    title(ax, 'B', 'Coverage of ideal advantage', letter_x=.55)
    sim = pd.read_csv(R/'results/simulation/confirmation/pooled_summary.csv').query("metric == 'pearson'")
    for arm in ['shared', 'nonshared']:
        f = sim[(sim.scenario == 'separated') & (sim.arm == arm)]
        arm_curve(ax, f.k, f.ideal_interval_coverage, arm)
    ax.axhline(.95, color=INK, ls=(0, (4, 3)), lw=1)
    budget(ax)
    ax.set(ylabel='Coverage fraction', ylim=(-.03, 1.05), yticks=[0, .5, 1])
    arm_key(ax, loc='upper left', bbox_to_anchor=(.02, .88))
    for j, (ds, name) in enumerate(DATASETS):
        ax = axes[j+2]
        title(ax, 'CD'[j], name, letter_x=.035 if j == 0 else .55)
        for genes, col, mark in [(1000, COAL, 's'), (2000, BLUE, 'o')]:
            f = pd.read_csv(R/f'results/external_primary/{ds}/global_comparisons_g{genes}_tol0.01.csv')
            f = f[(f.metric == 'pearson') & (f.model_i == 'ridge') & (f.model_j == 'knn')]
            ax.plot(f.k_per_stratum_per_reference, f.nonshared_advantage, marker=mark, color=col,
                    mfc='white' if genes == 1000 else col, mew=1.1, label=f'{genes:,} genes')
        budget(ax, stratified=True)
        ax.set_ylabel('Nonshared Ridge − KNN')
        ax.legend(labelspacing=.35)
    save(fig, 'FigS1')
