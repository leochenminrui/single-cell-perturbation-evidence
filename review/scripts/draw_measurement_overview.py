"""Illustrated Fig. 2: measurements, prediction, biological readouts and acquisition.

Cell and laboratory-object illustrations are original Irasutoya assets, copyright
Takashi Mifune. Text, RNA symbols, arrows and selection marks remain editable
vectors. Original assets are downloaded to a local cache, not redistributed.
Terms: https://www.irasutoya.com/p/terms.html.
No marks encode numerical results or model performance. The two forecast examples
represent distinct tasks; they do not combine the review's experimental screens.

Usage: python draw_measurement_overview.py --out DIR [--art-dir DIR]
"""
from pathlib import Path
import argparse
import hashlib
import urllib.request
from functools import lru_cache
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch
from matplotlib.text import Text
import numpy as np
from review_art_style import publication_style, INK, BLUE, CLAY, GRAPHITE

PALE = "#ECF0F4"
WARM = "#F4E6DE"
GRAY = "#E8E9EB"
RULE = "#C8CCD1"


ART = {
    "cell_blue": {
        "page": "https://www.irasutoya.com/2016/05/blog-post_61.html",
        "url": "https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEgjQPwawS_4BR-pG6g50G_LB_tlcp57U0kUfJs8otuXyIMVQJZm2z4K14hp0QKoejsSfRr_HQNmSszSS8u0hyphenhyphen_J_7xTbEuhm5cNG8hbvglGzjF06JH36v3IkiRFsg5THu_-6vVf7VML1-S1/s800/body_cell3_blue.png",
        "sha256": "a8067f5b1f52fd60d4d628c1ea125577f109373fb6c7f53d4a4300b6d9b5cbba"
    },
    "cell_orange": {
        "page": "https://www.irasutoya.com/2016/05/blog-post_61.html",
        "url": "https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEifiNrOVQ2hQKhACUV0sPrV6tkbAfDaZ9IgD1Dwt-F91Ddx85q4S8nH7JExvZTTktE-8YlK0Vt_9EHnRcewsc8NrYSJxoOI9Z0FJQcsAgyu1_gUcghbIlv11j02oxBhVK4FwJ4NpG3X6k1i/s800/body_cell6_orange.png",
        "sha256": "305fb18f39f933d14279d7586cb600e045a5b6e99e541feca56613b536606d2c"
    },
    "pipette": {
        "page": "https://www.irasutoya.com/2017/03/blog-post_21.html",
        "url": "https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEi4h-RmdhD3-fhLkpgUt3U_TG5JJNlHKqqFmquNKgZ4zjwINuD9ZSuWhlABqnIB9zqtFPbltBQN3qw0DyiCMb34Iw5eIbV86uo5S4xYO7M1UvzfduHgE6-ZQH-w57zr30YYiTVafqkjcNAq/s800/kagaku_micropipette.png",
        "sha256": "648783fb84bc66194d1c7e94d34ac9ddda899636efa3a4d41bc437c173147bd4"
    },
    "petri": {
        "page": "https://www.irasutoya.com/2016/08/blog-post_938.html",
        "url": "https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEjCKEStUQY84plWvm5MxWE4SO0NTiled3dU07Tw2TD4oPJLFcixamx_7ZCxhhTjE9_ATnTnQY1lBMr8YzFS-AacjEsv7LQcqbrzfB6VB_a_P0ukgG34t0VKgVMVGKvusuv2Yu5AZw0arPdU/s800/science_schale.png",
        "sha256": "6492da02e3654975c33ad91b7fe50b5a9d939d41b9d522cbd174c24bbeb16ccf"
    },
    "lab": {
        "page": "https://www.irasutoya.com/2015/03/blog-post_97.html",
        "url": "https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEg_OuWipqxF0EOSpDlj7P7DFuqehiylZrat5aNvP2avybkchX46z0UWNA-k7RCKnaRNjReNnUjxV27_HgZJ7qqeU4wKTlWkLfHW-AOZaU9KvXkLOFS7i2DznmtY1sRb0_eFn_iDmN3t3I_O/s800/kenkyu_man.png",
        "sha256": "dfa23a066d147625582443b4848321080369b627bcc75c4ea21f634ad279ef0b"
    }
}
ART_DIR = None


@lru_cache(maxsize=None)
def artwork(name):
    directory = Path(ART_DIR) if ART_DIR else Path(matplotlib.get_cachedir()) / "perturbation_review_irasutoya"
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/f"{name}.png"
    if not path.exists():
        with urllib.request.urlopen(ART[name]["url"],timeout=30) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=ART[name]["sha256"]:
        raise ValueError(f"Artwork checksum changed: {name}")
    with Image.open(path) as source:
        rgba=source.convert("RGBA")
        # White is the figure background; the original colours and proportions
        # are preserved, with no recolouring, mirroring or synthetic redraw.
        white=Image.new("RGBA",rgba.size,"white")
        white.alpha_composite(rgba)
        return np.asarray(white.convert("RGB"))


def illustration(ax,name,x,y,width):
    pixels=artwork(name);height=width*pixels.shape[0]/pixels.shape[1]
    return ax.imshow(pixels,extent=(x-width/2,x+width/2,y-height/2,y+height/2),
                     interpolation="none",zorder=2)


def label(ax, x, y, s, size=9, color=INK, ha="center", weight="normal", **kw):
    return ax.text(x,y,s,fontsize=size,color=INK,ha=ha,va="center",weight=weight,**kw)


def arrow(ax, start, end, color=GRAPHITE, style="-", lw=1.0, bend=0):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=9,
                               lw=lw,color=color,linestyle=style,
                               connectionstyle=f"arc3,rad={bend}"))


def rna(ax, x, y, scale=1, color=BLUE):
    for j in range(3):
        t=np.linspace(0,1,32)
        ax.plot(x+scale*(t-.5)*.75,
                y+scale*((j-1)*.18+.035*np.sin(t*3*np.pi+j)),
                color=color,lw=1.15,solid_capstyle="round")


def cell(ax,x,y,r=.34,color=BLUE,fill=PALE,unknown=False,phase=0,expression=True):
    name="cell_orange" if color==CLAY else "cell_blue"
    illustration(ax,name,x,y,2*r)
    if unknown:
        # A separate dashed boundary marks the withheld response; the underlying
        # original cell artwork is unchanged.
        ax.add_patch(Ellipse((x,y),2.35*r,2.35*r,facecolor="none",edgecolor=BLUE,
                            lw=1.0,linestyle=(0,(3,2)),zorder=3))


def badge(ax,x,y,s,color=CLAY):
    label(ax,x,y,s,size=9,color=INK)


def well(ax,x,y,s,selected=False):
    illustration(ax,"petri",x,y,.78)
    if selected:
        ax.add_patch(Ellipse((x,y),.84,.48,facecolor="none",edgecolor=CLAY,lw=1.0,zorder=3))
    label(ax,x,y,"?",size=10,color=CLAY if selected else GRAPHITE,zorder=4)
    label(ax,x,y-.39,s,size=9)


def pipette(ax,x,y):
    # Original pipette points down-left. Its tip aligns with the selected dish.
    width=.47;height=width*artwork("pipette").shape[0]/artwork("pipette").shape[1]
    illustration(ax,"pipette",x+width*.41,y+height*.46,width)


def draw_figure(art_dir=None):
    global ART_DIR
    ART_DIR=art_dir
    artwork.cache_clear()
    with plt.rc_context(publication_style()):
        fig=plt.figure(figsize=(7.15,6.05))
        ax=fig.add_axes([.015,.025,.97,.95]);ax.set(xlim=(0,10),ylim=(-1.25,7))
        ax.set_aspect("equal");ax.axis("off")
        label(ax,.10,6.78,"a",12,weight="bold",ha="left")
        label(ax,.45,6.78,"Define the prediction task",10,ha="left")
        label(ax,6.72,6.78,"b",12,weight="bold",ha="left")
        label(ax,7.05,6.78,"Evaluate biological use",10,ha="left")

        # Two distinct prediction tasks, each with visibly held-out targets.
        label(ax,1.27,6.25,"Measured components",9.2)
        for x,s,phase in [(.80,"A",.2),(1.77,"B",1.3)]:
            cell(ax,x,5.65,r=.34,phase=phase)
            badge(ax,x,5.07,s)
        label(ax,1.27,5.65,"+",12,color=GRAPHITE)
        arrow(ax,(2.33,5.65),(3.60,5.65),BLUE)
        label(ax,2.98,5.96,"Predict",8.8,color=BLUE)
        cell(ax,4.12,5.65,r=.43,unknown=True,phase=.5)
        badge(ax,4.12,6.32,"Pair AB")
        label(ax,4.12,4.91,"Unmeasured\ncombination",8.8)

        label(ax,1.27,4.52,"Support in the new context",9.2)
        cell(ax,.80,3.90,r=.34,color=CLAY,fill=WARM,phase=1.6)
        cell(ax,1.77,3.90,r=.34,color=CLAY,fill=WARM,phase=.8)
        label(ax,.80,3.31,"Untreated",8.6)
        label(ax,1.77,3.28,"Other\ntreatments",8.6)
        arrow(ax,(2.33,3.90),(3.60,3.90),BLUE)
        label(ax,2.98,4.20,"Predict",8.8,color=BLUE)
        cell(ax,4.12,3.90,r=.43,color=CLAY,unknown=True,phase=1.7)
        label(ax,4.12,3.20,"Held-out treatment",8.8)
        # Training responses from other contexts enter the transfer task.
        for x,y,r in [(.49,2.84,.115),(.78,2.87,.12),(1.06,2.84,.11)]:
            cell(ax,x,y,r,color=GRAPHITE,fill=GRAY,expression=False)
        label(ax,1.28,2.84,"Other contexts",8,ha="left",color=GRAPHITE)
        arrow(ax,(2.56,2.84),(2.99,3.67),GRAPHITE,bend=.25,lw=.8)

        # Common predicted expression representation. No generic AI/model icon.
        ax.plot([4.69,5.12,5.12],[5.65,5.65,4.79],color=BLUE,lw=.9)
        ax.plot([4.69,5.12,5.12],[3.90,3.90,4.79],color=BLUE,lw=.9)
        arrow(ax,(5.12,4.79),(5.39,4.79),BLUE)
        rna(ax,5.91,4.79,.9)
        label(ax,5.91,4.16,"Predicted\nexpression",8.8,color=BLUE)

        # Different biological evaluations, with no invented success or ranking.
        arrow(ax,(6.42,4.95),(7.47,5.94),BLUE,bend=-.1,lw=.85)
        arrow(ax,(6.42,4.79),(7.47,4.79),BLUE,lw=.85)
        arrow(ax,(6.42,4.62),(7.47,3.54),BLUE,bend=.1,lw=.85)
        rna(ax,8.05,5.98,.7)
        label(ax,8.80,5.98,"Expression\nchange",8.8,ha="left")
        # Candidate perturbation identities remain peers: there is no fake winner.
        for x,s,ph in [(7.74,"Pair AB",.3),(8.26,"Pair AC",1.4),(8.78,"Pair BC",2.2)]:
            cell(ax,x,4.90,.17,phase=ph)
            label(ax,x,4.48,s.replace("Pair ",""),size=8.3)
        label(ax,9.14,4.82,"Match\nidentity",8.8,ha="left")
        # A separate downstream predictor precedes a functional readout.
        label(ax,6.89,3.35,"Downstream\nmodel",7.6,color=GRAPHITE)
        cell(ax,8.10,3.48,.23,color=CLAY,fill=WARM,phase=1.6)
        cell(ax,8.53,3.58,.13,color=GRAPHITE,fill=GRAY,phase=.2,expression=False)
        label(ax,8.95,3.48,"Drug\nsensitivity",8.8,ha="left")
        ax.plot([7.65,9.62],[2.96,2.96],color=RULE,lw=.8)
        label(ax,8.62,2.68,"Evaluate against held-out observations",8.0,color=GRAPHITE)

        # Common candidates feed different rules. The right-hand procedure is
        # repeated separately for each rule; measurements are never pooled.
        ax.plot([.10,9.83],[2.29,2.29],color=RULE,lw=.75)
        label(ax,.10,1.98,"c",12,weight="bold",ha="left")
        label(ax,.45,1.98,"Compare selection rules at equal budgets",10,ha="left")
        label(ax,1.22,1.40,"Candidate responses",9)
        for x,name in [(.70,"A"),(1.67,"B")]:
            illustration(ax,"petri",x,.30,.74)
            label(ax,x,.30,"?",10,zorder=4)
            label(ax,x,-.13,name,9)
        # Each branch states a different operation, not a different winner.
        arrow(ax,(2.16,.30),(2.55,.30),GRAPHITE,lw=.85)
        ax.plot([2.55,2.55],[-.38,.98],color=GRAPHITE,lw=.85)
        for yy,rule in [(.98,"Minimize design variance"),(.30,"Fewest prior combinations"),(-.38,"Draw at random")]:
            arrow(ax,(2.55,yy),(2.94,yy),GRAPHITE,lw=.85)
            label(ax,4.15,yy,rule,8.4)
            ax.plot([5.40,5.70],[yy,yy],color=GRAPHITE,lw=.85)
        ax.plot([5.70,5.70],[-.38,.98],color=GRAPHITE,lw=.85)
        arrow(ax,(5.70,.30),(6.08,.30),GRAPHITE,lw=.85)
        label(ax,6.65,1.40,"For each rule",9)
        illustration(ax,"lab",6.65,.30,1.05)
        label(ax,6.65,-.48,"Measure one response",8.5)
        arrow(ax,(7.27,.30),(8.05,.30),BLUE,lw=.85)
        cell(ax,8.65,.30,.36,unknown=True)
        label(ax,8.65,1.40,"Predict pair AB",9)
        label(ax,8.65,-.48,"Same biological\nendpoint",8.5)
        label(ax,2.78,-.91,"Candidate responses unseen at selection",8.1)
        label(ax,7.65,-.91,"Evaluate each rule separately",8.1)
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        for item in fig.findobj(Text):
            if item.get_visible() and item.get_text():
                box=item.get_window_extent(renderer)
                if box.width and box.height:
                    assert box.x0>=-1 and box.y0>=-1 and box.x1<=fig.bbox.width+1 and box.y1<=fig.bbox.height+1,item.get_text()
        return fig


def export(out,art_dir=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    fig=draw_figure(art_dir)
    with plt.rc_context(publication_style()):
        for ext in ["pdf","svg","eps"]:
            fig.savefig(out/f"Figure_2_Measurements_and_Endpoints.{ext}",dpi=600)
        fig.savefig(out/"Figure_2_Measurements_and_Endpoints.png",dpi=300)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    parser.add_argument("--art-dir")
    args=parser.parse_args()
    export(args.out,args.art_dir)
