"""Shared typography, color and export conventions for review figures."""
from pathlib import Path
import matplotlib
from matplotlib import font_manager

INK, BLUE, CLAY, GRAPHITE = '#111111', '#526781', '#AC7661', '#535863'
PALE_BLUE, PALE_CLAY, PALE_GRAY = '#BEC8D4', '#D9BBAF', '#D2D4D8'
LABEL, TITLE, PANEL = 10, 10.8, 12
ARTBOARD_WIDTH, READING_WIDTH = 7.15, 6.5


def font_family():
    collection = Path('/System/Library/Fonts/HelveticaNeue.ttc')
    if collection.exists():
        from fontTools.ttLib import TTFont
        cache = Path(matplotlib.get_cachedir()) / 'minrui_typefaces'
        cache.mkdir(exist_ok=True)
        for index, label in [(0, 'Regular'), (1, 'Bold')]:
            target = cache / f'HelveticaNeue-{label}.ttf'
            if not target.exists():
                face = TTFont(collection, fontNumber=index)
                face.save(target)
                face.close()
            font_manager.fontManager.addfont(str(target))
    names = {face.name for face in font_manager.fontManager.ttflist}
    return next((family for family in ('Helvetica Neue', 'Arial') if family in names), 'DejaVu Sans')


def publication_style():
    """At 6.5 inch reading width, 10 pt artwork labels reproduce at 9.1 pt."""
    return {
        'font.family': font_family(), 'font.size': LABEL, 'axes.labelsize': LABEL,
        'axes.titlesize': TITLE, 'axes.titleweight': 'regular',
        'xtick.labelsize': LABEL, 'ytick.labelsize': LABEL,
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
        'ytick.color': INK, 'axes.edgecolor': INK, 'axes.linewidth': .9,
        'axes.spines.top': False, 'axes.spines.right': False,
        'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'legend.frameon': False, 'legend.fontsize': LABEL,
        'legend.handlelength': 1.4, 'legend.handletextpad': .5,
        'legend.columnspacing': 1.2, 'lines.linewidth': 1.5,
        'lines.solid_capstyle': 'round', 'axes.labelpad': 5,
        'xtick.major.pad': 4, 'ytick.major.pad': 4,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    }


def panel_header(fig, y, letter, title, x=.035, title_x=.081):
    fig.text(x, y, letter, fontsize=PANEL, weight='bold', va='baseline')
    fig.text(title_x, y, title, fontsize=TITLE, va='baseline')
