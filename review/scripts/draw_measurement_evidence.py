"""Fig. 2: measured evidence with small illustrations of the experimental inputs.

Reads the frozen extraction and analysis tables; no fitting or resampling is run.
Illustrations explain the measurement setting. Every statistical mark comes from
the named CSV files. The figure is not a cross-study model ranking.

Usage: python draw_measurement_evidence.py --out DIR [--art-dir DIR]
Artwork: original Irasutoya files, copyright Takashi Mifune; used under
https://www.irasutoya.com/p/terms.html. Originals are cached, not redistributed.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.text import Text
import numpy as np
from PIL import Image

from review_art_style import publication_style, INK, BLUE, CLAY, GRAPHITE

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "chemCPA": ROOT / "evidence/revision_20261009_evidence/chemCPA_original_values_20261009.csv",
    "CellFlow": ROOT / "results/core_synthesis_20261009/cellflow_fixed_target_positive_budget_means.csv",
    "selection": ROOT / "results/decision_case_20261009/target_decision_outcomes.csv",
    "policy_summary": ROOT / "results/decision_case_20261009/policy_summary.csv",
    "policy_contrasts": ROOT / "results/decision_case_20261009/policy_contrasts.csv",
    "RPE1": ROOT / "results/systematic_review/support_selection_tradeoffs.csv",
}
# The research release uses undated, descriptive directory names.
RELEASE_PATHS = {
    "chemCPA": "evidence/literature/evidence_validation/chemCPA_original_values_20261009.csv",
    "CellFlow": "results/literature_synthesis/core_claims/cellflow_fixed_target_positive_budget_means.csv",
    "selection": "results/acquisition_policy/evaluation/target_decision_outcomes.csv",
    "policy_summary": "results/acquisition_policy/evaluation/policy_summary.csv",
    "policy_contrasts": "results/acquisition_policy/evaluation/policy_contrasts.csv",
    "RPE1": "results/systematic_review/support_selection_tradeoffs.csv",
}
INPUTS = {key: path if path.exists() else ROOT / RELEASE_PATHS[key]
          for key, path in INPUTS.items()}
ART = {
    "cell": {
        "page": "https://www.irasutoya.com/2015/04/blog-post_72.html",
        "url": "https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEgYJstr8ozlfo3seZV9xh-e5Z1lWAr1B9ooJr6L3kWKb31bnrVkvuQCCMB6hxHxl6Pr9QnR9WXwF5A9kdVO2QoL_hg5bipFTnmqa5XIHoPes8seviytMDCF3OM2Bh9AxSUiyLl7k1mWhjM/s800/body_saibou.png",
    },
    "scientist": {
        "page": "https://www.irasutoya.com/2019/06/blog-post_698.html",
        "url": "https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEg8upjoS_6f68vbaoYjd9ZWxzTME-QJhqTmleFqHBWmN2TnP7wiONjUKtJ4-ohNUew1V19gWrcGc_brvWHQfczsC9XS7qmV1qaK9p4wu3KkfiNv2LggRaAcfL2s6i2yGnj91yOG0Ch01Qp8/s800/doctor_woman2_4_think.png",
    },
}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def artwork(directory=None):
    directory = Path(directory) if directory else Path(matplotlib.get_cachedir()) / "gpb_overview_art"
    directory.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, item in ART.items():
        file = directory / f"{name}.png"
        if not file.exists():
            with urllib.request.urlopen(item["url"], timeout=30) as response:
                file.write_bytes(response.read())
        with Image.open(file) as im:
            rgba = im.convert("RGBA")
            white = Image.new("RGBA", rgba.size, "white")
            white.alpha_composite(rgba)
            result[name] = np.asarray(white.convert("RGB"))
    return result


def data():
    values = {key: read_csv(path) for key, path in INPUTS.items()}
    chem = [r for r in values["chemCPA"] if r["Study_ID"] == "B5" and r["Model"] in ("chemCPA", "chemCPA OOD")]
    assert len(chem) == 4
    cf = sorted([r for r in values["CellFlow"] if r["method"] == "cf"], key=lambda r: float(r["num_cytokines_in_train"]))
    assert len(cf) == 8 and [float(r["num_cytokines_in_train"]) for r in cf] == [1, 2, 4, 8, 16, 32, 64, 80]
    choices = [r for r in values["selection"] if r["policy"] == "target_design_variance" and r["exposure_representable"] == "True"]
    assert len(choices) == 23 and sum(r["policies_disagree"] == "False" for r in choices) == 22
    summary = next(r for r in values["policy_summary"] if r["population"] == "exposure_defined_23" and r["policy"] == "target_design_variance")
    assert np.isclose(np.mean([float(r["mse"]) for r in choices]), float(summary["mean_mse"]))
    contrast = next(r for r in values["policy_contrasts"] if r["population"] == "exposure_defined_23" and r["reference"] == "random")
    assert float(contrast["descriptive_target_bootstrap_q025"]) < 0 < float(contrast["descriptive_target_bootstrap_q975"])
    rpe = {(r["Model"], r["Endpoint"]): r for r in values["RPE1"]}
    assert all(rpe[(m,e)]["Fold_count"] == "5" for m in ("TabICL", "TabPFN") for e in ("COS", "RECALL"))
    return chem, cf, choices, contrast, rpe


def draw_figure(art_dir=None):
    chem, cf, choices, contrast, rpe = data()
    art = artwork(art_dir)
    with plt.rc_context({**publication_style(), "font.size": 9,
                         "axes.labelsize": 9, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "legend.fontsize": 8.5}):
        fig = plt.figure(figsize=(7.15, 6.25))
        a = fig.add_axes([.10, .59, .34, .265])
        b = fig.add_axes([.61, .59, .34, .265])
        c = fig.add_axes([.10, .115, .34, .29])
        d = fig.add_axes([.61, .115, .34, .29])

        def title(x, y, letter, words):
            fig.text(x, y, letter, fontsize=12, weight="bold", va="center")
            fig.text(x+.035, y, words, fontsize=10.3, va="center")

        def image(name, x, y, width, height):
            artist = fig.add_axes([x, y, width, height])
            artist.imshow(art[name])
            artist.axis("off")
            return artist

        def mini(x, y, w, h):
            ax = fig.add_axes([x, y, w, h])
            ax.set(xlim=(0,1), ylim=(0,1)); ax.axis("off")
            return ax

        title(.035, .973, "a", "Direct drug responses · chemCPA")
        title(.545, .973, "b", "Target-donor responses · CellFlow")
        title(.035, .493, "c", "One-measurement selection · Norman")
        title(.545, .493, "d", "Endpoint trade-offs · RPE1")

        # Small experiment illustrations explain what changes in each comparison.
        image("cell", .065, .883, .075, .063)
        fig.text(.16, .929, "Panobinostat combinations", fontsize=9)
        fig.text(.16, .899, "Same nine targets", fontsize=8.8)
        image("cell", .575, .883, .075, .063)
        fig.text(.675, .929, "Same donors and test cytokines", fontsize=9)
        fig.text(.675, .899, "Additional measured responses", fontsize=8.8)

        image("scientist", .065, .418, .052, .061)
        choose = mini(.13, .428, .11, .045)
        for x, gene in [(.2, "$A$"), (.8, "$B$")]:
            choose.add_patch(Rectangle((x-.16, .04), .32, .58, facecolor="white", edgecolor=GRAPHITE, lw=.9))
            choose.text(x, .35, "?", fontsize=9, ha="center", va="center")
            choose.text(x, .86, gene, fontsize=9, ha="center", va="center")
        fig.text(.265, .451, "Choose before observing", fontsize=8.8)
        fig.text(.265, .427, "either candidate response", fontsize=8.8)

        library = mini(.585, .429, .104, .045)
        # Four profile glyphs, one retained: schematic quarter, not a sample count.
        for j in range(4):
            for k, v in enumerate([.4,.75,.55]):
                library.add_patch(Rectangle((.04+j*.245+k*.058, .08), .042, v,
                                            facecolor=BLUE if j==0 else "#B8BDC5", edgecolor="none"))
        fig.text(.712, .451, "Select a measured quarter", fontsize=8.8)
        fig.text(.712, .427, "from the available profiles", fontsize=8.8)

        # (a) Directly reported condition medians, no fabricated dispersion.
        vals = {(r["Model"],r["Metric"]): float(r["Comparison_value"]) for r in chem}
        xx = np.arange(2)
        for offset, model, label, color in [(-.18,"chemCPA","Available",BLUE),(.18,"chemCPA OOD","Removed",CLAY)]:
            yy = [vals[(model,k)] for k in ("median_R2_all","median_R2_DEG")]
            a.bar(xx+offset, yy, .30, color=color, label=label, zorder=3)
            for x,y in zip(xx+offset,yy):
                a.text(x,y+.025,f"{y:g}",ha="center",fontsize=8.5)
        a.set(xlim=(-.6,1.6), ylim=(0,1.16), xticks=xx,
              xticklabels=["All genes","DEGs"], yticks=[0,.5,1], ylabel="Median $R^2$")
        a.legend(loc="upper center", bbox_to_anchor=(.5,1.12),ncol=2,frameon=False,
                 title="Direct panobinostat responses",title_fontsize=8.5,columnspacing=1)

        # (b) Only the eight fixed-target CellFlow means; no incomparable baselines.
        budget = np.array([float(r["num_cytokines_in_train"]) for r in cf])
        energy = np.array([float(r["ood_e_distance"]) for r in cf])
        b.plot(budget,energy,"o-",color=BLUE,lw=1.6,ms=4)
        b.plot(budget[3:5],energy[3:5],color=CLAY,lw=1.8)
        b.set_xscale("log",base=2)
        b.set(xlim=(.83,102),ylim=(8,18.5),xticks=[1,2,4,8,16,32,80],
              xticklabels=["1","2","4","8","16","32","80"],yticks=[8,12,16],
              xlabel="Measured target-donor cytokines",ylabel="Mean latent energy distance")
        b.minorticks_off()
        b.annotate("17.26",(budget[0],energy[0]),xytext=(6,4),textcoords="offset points",fontsize=8.5)
        b.annotate("9.36",(budget[-1],energy[-1]),xytext=(-4,-15),textcoords="offset points",ha="right",fontsize=8.5)

        # (c) All 23 targets; the exact random expectation averages both actions.
        random = np.array([float(r["exact_random_expected_mse"]) for r in choices])*1000
        selected = np.array([float(r["mse"]) for r in choices])*1000
        c.plot([0,11],[0,11],color=GRAPHITE,lw=1,ls=(0,(3,3)),zorder=0)
        c.scatter(random,selected,color=BLUE,s=22,zorder=3)
        c.set(xlim=(0,11),ylim=(0,11),xticks=[0,5,10],yticks=[0,5,10],
              xlabel="Random-choice MSE ($10^{-3}$)",ylabel="Selection-rule MSE ($10^{-3}$)")
        c.set_aspect("equal",adjustable="box")
        c.text(.04,.94,"23 gene pairs",transform=c.transAxes,fontsize=8.8,va="top")
        c.text(.04,.85,"Retrospective rule",transform=c.transAxes,fontsize=8.5,va="top")

        # (d) Same five folds; x/y bars are saved fold standard errors.
        handles=[]
        for model,color,marker in [("TabICL",BLUE,"o"),("TabPFN",CLAY,"s")]:
            xr,yr=rpe[(model,"COS")],rpe[(model,"RECALL")]
            coords=[]
            for mean_key,sem_key,filled in [("Full_mean","Full_fold_SEM",False),
                                             ("Selected_quarter_mean","Selected_fold_SEM",True)]:
                x,y=float(xr[mean_key]),float(yr[mean_key]);coords.append((x,y))
                d.errorbar(x,y,xerr=float(xr[sem_key]),yerr=float(yr[sem_key]),
                           fmt=marker,color=color,mfc=color if filled else "white",mec=color,
                           ms=3.8,elinewidth=.9,capsize=3,lw=1,zorder=3,barsabove=True)
            d.add_patch(FancyArrowPatch(coords[0],coords[1],arrowstyle="-|>",
                                        mutation_scale=9,color=color,lw=1.1,
                                        shrinkA=6,shrinkB=6,zorder=2))
            handles.append(Line2D([],[],marker=marker,color="none",markerfacecolor=color,
                                  markeredgecolor=color,label=model,markersize=5))
        d.set(xlim=(.54,.67),ylim=(.345,.49),xticks=[.55,.60,.65],yticks=[.35,.4,.45],
              xlabel="Cosine similarity on DEGs",ylabel="Phenocopy recall@10")
        d.text(.547,.48,"Full support",fontsize=8.8)
        d.text(.65,.352,"Selected quarter",fontsize=8.8,ha="right")
        d.legend(handles=handles,loc="upper right",bbox_to_anchor=(1.02,1.14),
                 ncol=2,frameon=False,columnspacing=1,handletextpad=.4)

        fig.text(.5,.025,"Cell and researcher artwork: © Takashi Mifune / Irasutoya",
                 fontsize=6.5,ha="center",color=INK)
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
    before={key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in INPUTS.items()}
    fig=draw_figure(art_dir)
    with plt.rc_context(publication_style()):
        for ext in ["pdf","svg","eps"]:
            fig.savefig(out/f"Figure_2_Measurements_and_Endpoints.{ext}",dpi=600)
        fig.savefig(out/"Figure_2_Measurements_and_Endpoints.png",dpi=300)
    plt.close(fig)
    assert before=={key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in INPUTS.items()}
    (out/"figure_data_provenance.json").write_text(json.dumps({
        "sources":{key:{"path":str(path.relative_to(ROOT)),"sha256":before[key]} for key,path in INPUTS.items()},
        "new_fitting_or_resampling":False,"artwork":ART},indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    parser.add_argument("--art-dir")
    args=parser.parse_args()
    export(args.out,args.art_dir)
