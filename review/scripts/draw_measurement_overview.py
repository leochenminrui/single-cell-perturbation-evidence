"""Illustrated Fig. 2: measurements, prediction, biological readouts and acquisition.

All cell, RNA, culture-well and pipette drawings are editable vector schematics.
No marks encode numerical results or model performance. The two forecast examples
represent distinct tasks; they do not combine the review's experimental screens.

Usage: python draw_measurement_overview.py --out DIR
"""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Ellipse, Circle, FancyArrowPatch, Polygon
from matplotlib.text import Text
import numpy as np
from review_art_style import publication_style, INK, BLUE, CLAY, GRAPHITE

PALE = "#ECF0F4"
WARM = "#F4E6DE"
GRAY = "#E8E9EB"
RULE = "#C8CCD1"


def label(ax, x, y, s, size=9, color=INK, ha="center", weight="normal", **kw):
    return ax.text(x,y,s,fontsize=size,color=color,ha=ha,va="center",weight=weight,**kw)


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
    # Smooth closed organic boundary, drawn from a fixed radial contour.
    angles=np.linspace(0,2*np.pi,13)[:-1]
    points=[]
    for a in angles:
        radius=r*(1+.065*np.sin(3*a+phase)+.035*np.cos(5*a-phase))
        points.append(np.array([x+radius*np.cos(a),y+radius*.87*np.sin(a)]))
    verts=[points[0]];codes=[MPath.MOVETO]
    for i in range(12):
        p0,p1,p2,p3=points[(i-1)%12],points[i],points[(i+1)%12],points[(i+2)%12]
        verts.extend([p1+(p2-p0)/6,p2-(p3-p1)/6,p2]);codes.extend([MPath.CURVE4]*3)
    verts.append(points[0]);codes.append(MPath.CLOSEPOLY)
    ax.add_patch(PathPatch(MPath(verts,codes),facecolor="white" if unknown else fill,
                           edgecolor=color,lw=1.1,linestyle=(0,(3,2)) if unknown else "solid"))
    ax.add_patch(Ellipse((x-.06*r,y+.04*r),r*.79,r*.67,
                        angle=23,facecolor="white" if unknown else "#CBD4DF",
                        edgecolor=color,lw=.65))
    if not unknown:
        ax.add_patch(Circle((x-.03*r,y+.06*r),r*.10,color=color,lw=0))
    if expression and not unknown:
        for dx,dy in [(.35,-.27),(-.41,-.29),(.37,.29)]:
            t=np.linspace(0,1,15)
            ax.plot(x+r*(dx+(t-.5)*.28),y+r*(dy+.06*np.sin(t*2*np.pi)),
                    lw=.7,color=color)


def badge(ax,x,y,s,color=CLAY):
    label(ax,x,y,s,size=9,color=color,weight="bold")


def well(ax,x,y,s,selected=False):
    ax.add_patch(Ellipse((x,y),.67,.39,facecolor=WARM if selected else "white",
                        edgecolor=CLAY if selected else GRAPHITE,lw=1.25 if selected else .8))
    ax.add_patch(Ellipse((x,y+.025),.53,.26,facecolor="none",edgecolor=RULE,lw=.55))
    label(ax,x,y,"?",size=10,color=CLAY if selected else GRAPHITE)
    label(ax,x,y-.39,s,size=9)


def pipette(ax,x,y):
    scale=.48
    def at(points):
        return [(x+scale*a,y+scale*b) for a,b in points]
    # The tip points to the selected culture well, rather than a decorative icon.
    ax.add_patch(Polygon(at([(0,0),(.12,.07),(.48,.72),(.30,.82)]),
                         closed=True,facecolor=GRAY,edgecolor=GRAPHITE,lw=.8))
    ax.add_patch(Polygon(at([(.32,.77),(.49,.68),(.60,.90),(.44,.98)]),
                         closed=True,facecolor=BLUE,edgecolor=BLUE,lw=.8))
    ax.plot([x+scale*.06,x+scale*.13],[y+scale*.08,y+scale*.25],color=CLAY,lw=1.5)


def draw_figure():
    with plt.rc_context(publication_style()):
        fig=plt.figure(figsize=(7.15,5.70))
        ax=fig.add_axes([.015,.025,.97,.95]);ax.set(xlim=(0,10),ylim=(-.9,7))
        ax.set_aspect("equal");ax.axis("off")
        label(ax,.10,6.78,"a",12,weight="bold",ha="left")
        label(ax,.45,6.78,"Measurements define the forecast",10,ha="left")
        label(ax,6.72,6.78,"b",12,weight="bold",ha="left")
        label(ax,7.05,6.78,"Read out the biology",10,ha="left")

        # Two distinct prediction tasks, each with visibly held-out targets.
        label(ax,1.27,6.25,"Measured components",9.2)
        for x,s,phase in [(.80,"A",.2),(1.77,"B",1.3)]:
            cell(ax,x,5.65,r=.34,phase=phase)
            badge(ax,x,5.07,s)
        label(ax,1.27,5.65,"+",12,color=GRAPHITE)
        arrow(ax,(2.33,5.65),(3.60,5.65),BLUE)
        label(ax,2.98,5.96,"Predict",8.8,color=BLUE)
        cell(ax,4.12,5.65,r=.43,unknown=True,phase=.5)
        badge(ax,4.12,6.24,r"$A+B$")
        label(ax,4.12,4.99,"Unmeasured\ncombination",8.8)

        label(ax,1.27,4.52,"Target-context measurements",9.2)
        cell(ax,.80,3.90,r=.34,color=CLAY,fill=WARM,phase=1.6)
        cell(ax,1.77,3.90,r=.34,color=CLAY,fill=WARM,phase=.8)
        label(ax,.80,3.31,"Untreated",8.6)
        label(ax,1.77,3.28,"Other\ntreatments",8.6)
        arrow(ax,(2.33,3.90),(3.60,3.90),BLUE)
        label(ax,2.98,4.20,"Predict",8.8,color=BLUE)
        cell(ax,4.12,3.90,r=.43,unknown=True,phase=1.7)
        badge(ax,4.12,4.48,r"$P_*$")
        label(ax,4.12,3.31,"Held-out treatment",8.8)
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
        for x,s,ph in [(7.74,r"$A+B$",.3),(8.26,r"$A+C$",1.4),(8.78,r"$B+C$",2.2)]:
            cell(ax,x,4.90,.17,phase=ph)
            label(ax,x,4.48,s,size=7.7)
        label(ax,9.14,4.82,"Identity",8.8,ha="left")
        # A separate downstream predictor precedes a functional readout.
        label(ax,6.89,3.35,"Downstream\nmodel",7.6,color=GRAPHITE)
        cell(ax,8.10,3.48,.23,color=CLAY,fill=WARM,phase=1.6)
        cell(ax,8.53,3.58,.13,color=GRAPHITE,fill=GRAY,phase=.2,expression=False)
        label(ax,8.95,3.48,"Phenotype",8.8,ha="left")
        ax.plot([7.65,9.62],[2.96,2.96],color=RULE,lw=.8)
        label(ax,8.62,2.68,"Compare with held-out observations",7.7,color=GRAPHITE)

        # Acquisition is explicitly upstream of observing the selected response.
        ax.plot([.10,9.83],[2.29,2.29],color=RULE,lw=.75)
        label(ax,.10,1.98,"c",12,weight="bold",ha="left")
        label(ax,.45,1.98,"Choose before measuring",10,ha="left")
        # Short step labels share a baseline; explanatory text has its own row.
        label(ax,1.65,1.50,"Select",9.2)
        label(ax,5.00,1.50,"Measure",9.2)
        label(ax,8.25,1.50,"Predict and evaluate",9.2)
        for x,s,selected in [(.60,"A",True),(1.65,"B",False),(2.70,"…",False)]:
            well(ax,x,.65,s,selected)
        pipette(ax,.53,.71)
        arrow(ax,(3.34,.65),(4.40,.65),GRAPHITE)
        label(ax,3.87,.16,"Fixed budget",8.5)
        cell(ax,5.00,.65,.34,color=CLAY,fill=WARM,phase=.3)
        badge(ax,5.00,.10,"A")
        arrow(ax,(5.61,.65),(7.63,.65),BLUE)
        cell(ax,8.25,.65,.35,unknown=True,phase=1.2)
        badge(ax,8.25,.10,r"$A+B$")
        label(ax,1.65,-.43,"Use available information\nResponses remain unknown",8.5,color=GRAPHITE)
        label(ax,5.00,-.43,"Selected response",8.5,color=GRAPHITE)
        label(ax,8.25,-.43,"Same target and\nbiological endpoint",8.5,color=GRAPHITE)
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        for item in fig.findobj(Text):
            if item.get_visible() and item.get_text():
                box=item.get_window_extent(renderer)
                if box.width and box.height:
                    assert box.x0>=-1 and box.y0>=-1 and box.x1<=fig.bbox.width+1 and box.y1<=fig.bbox.height+1,item.get_text()
        return fig


def export(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    fig=draw_figure()
    with plt.rc_context(publication_style()):
        for ext in ["pdf","svg","eps"]:
            fig.savefig(out/f"Figure_2_Measurements_and_Endpoints.{ext}",dpi=600)
        fig.savefig(out/"Figure_2_Measurements_and_Endpoints.png",dpi=300)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    export(parser.parse_args().out)
