"""Render the manuscript's complete figure set from frozen numerical outputs.

This entrypoint only reads saved analyses. It performs no fitting, policy choice,
source adjudication, numerical-data write, or manuscript-text generation. Run it
last after any table update so all active figure files share the same style.
"""
from pathlib import Path
import hashlib, json, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from review_art_style import publication_style, INK, BLUE, CLAY, GRAPHITE
import build_figures as base
from prisma_flow_membership import flow_membership

R=Path(__file__).resolve().parents[1]
OUT=R/'outputs/figures'
QA={}
D=R/'results/systematic_review'
A=R/'results/measurement_value/validation'
E=R/'results/measurement_value/endpoint_comparisons'
Q=R/'results/acquisition_policy/evaluation'
I=R/'results/acquisition_policy/target_influence'
B=R/'results/measurement_value/batch_retrieval'
STYLE={**publication_style(), 'font.size':9, 'axes.labelsize':9,
       'axes.titlesize':10, 'xtick.labelsize':8.5, 'ytick.labelsize':8.5,
       'legend.fontsize':8.5, 'lines.linewidth':1.5}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def csv(p): return pd.read_csv(p)
def js(p): return json.loads(p.read_text())
def panel(ax,letter,title):
    ax.set_title(title,loc='left',pad=10)
    pos=ax.get_position();ax.figure.text(pos.x0-.06,pos.y1+10/(72*ax.figure.get_figheight()),letter,weight='bold',fontsize=12)
def identity(ax,lim):
    ax.plot(lim,lim,color=GRAPHITE,lw=1,ls=(0,(4,3)),zorder=0)
    ax.set_xlim(lim);ax.set_ylim(lim);ax.set_aspect('equal',adjustable='box')
def target_points(ax,frame,x,y):
    for yes,mark,col,label in [(True,'o',BLUE,'23 component-represented targets'),
                                (False,'D',CLAY,'4 exposure-limited targets')]:
        rows=frame[frame.exposure_representable==yes]
        ax.scatter(rows[x]*1000,rows[y]*1000,s=28,marker=mark,
                   facecolor=col if yes else 'white',edgecolor=col,lw=1,label=label,zorder=3)

def save(fig,name):
    # Normalize text generated only on first draw, as well as explicit annotations.
    fig.canvas.draw()
    for ax in fig.axes:
        for axis in [ax.xaxis,ax.yaxis]:
            low,high=sorted(axis.get_view_interval())
            for tick in [*axis.get_major_ticks(),*axis.get_minor_ticks()]:
                if not low <= tick.get_loc() <= high:
                    tick.label1.set_visible(False);tick.label2.set_visible(False)
    for item in fig.findobj(Text):
        if name in {'Review_framework', 'Measurements'}:
            if item in fig.texts and item.get_fontweight() == 'bold' and item.get_text() in ('a', 'b', 'c', 'd'):
                item.set_text(item.get_text().upper())
        elif item.get_text() in ('A', 'B', 'C', 'D'):
            item.set_text(item.get_text().lower())
        if item.get_color() not in ('white','#FFFFFF'): item.set_color(INK)
    fig.canvas.draw();renderer=fig.canvas.get_renderer();outside=[]
    for item in fig.findobj(Text):
        if item.get_visible() and item.get_text():
            box=item.get_window_extent(renderer)
            if box.width and box.height and (box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width+1 or box.y1 > fig.bbox.height+1):outside.append(item.get_text())
    if outside: raise RuntimeError(f'{name}: text outside artwork: {outside}')
    fig.savefig(OUT / f'{name}.pdf', dpi=240)
    QA[name] = {'artboard_inches': list(fig.get_size_inches()), 'text_outside_artboard': outside}
    plt.close(fig);print(name,flush=True)

def ecdf(ax, values, color, label=None, ls='-'):
    """Display every saved realization; ties retain their empirical mass."""
    values=np.sort(np.asarray(values,float))
    assert values.size and np.isfinite(values).all()
    ax.step(np.r_[values[0],values],np.r_[0,np.arange(1,len(values)+1)/len(values)],
            where='post',color=color,lw=1.65,label=label,ls=ls)
    return values

def framework():
    """Illustrate measurement availability and five distinct prediction endpoints."""
    fig=plt.figure(figsize=(7.15,4.9))
    rule='#C9CDD2'
    def head(x,y,letter,title):
        fig.text(x,y,letter,weight='bold',fontsize=12,va='baseline')
        fig.text(x+.035,y,title,fontsize=10,va='baseline')
    def response(ax,x,y,measured=True,target=False,support=False):
        col=BLUE if target else CLAY if support else GRAPHITE
        ax.scatter(x,y,s=64,marker='s' if target else 'o',
                   facecolor='white' if target or not measured else col,
                   edgecolor=col,lw=1.25,zorder=3)

    head(.035,.945,'a','Component responses')
    a=fig.add_axes([.045,.49,.335,.37]);a.axis('off')
    a.set(xlim=(-.02,1.02),ylim=(-.10,1.03))
    for x,label in zip([.53,.73,.96],['$A$','$B$','$A+B$']):
        a.text(x,.96,label,ha='center',va='center',fontsize=10)
    for y,label,n in [( .72,'Two responses',2),(.38,'One response',1),(.04,'Zero responses',0)]:
        a.text(0,y,label,va='center',fontsize=9)
        for j,x in enumerate([.53,.73]):response(a,x,y,measured=j<n)
        response(a,.96,y,target=True)
    a.plot([.845,.845],[-.06,.83],color=rule,lw=.8)

    head(.445,.945,'b','Target-context measurements')
    b=fig.add_axes([.455,.49,.515,.37]);b.axis('off')
    b.set(xlim=(-.02,1.02),ylim=(-.10,1.03))
    xx=[.48,.645,.81,.975]
    for x,label in zip(xx,['Control','$P_1$','$P_2$','$P_*$']):
        b.text(x,.96,label,ha='center',va='center',fontsize=9)
    labels=['Source context 1','Source context 2','No target cells','Untreated target cells','Treated target support']
    yy=[.76,.58,.36,.18,0]
    for i,(label,y) in enumerate(zip(labels,yy)):
        b.text(0,y,label,va='center',fontsize=8.5)
        for j,x in enumerate(xx):
            if i<2:response(b,x,y)
            elif j==3:response(b,x,y,target=True)
            elif i==4 or (i==3 and j==0):response(b,x,y,support=True)
            else:b.plot([x-.016,x+.016],[y,y],color=GRAPHITE,lw=1.2)
    b.plot([0,1.01],[.47,.47],color=rule,lw=.8)
    b.plot([.895,.895],[-.08,.86],color=rule,lw=.8)
    fig.legend(handles=[
        Line2D([],[],marker='o',color='none',markerfacecolor=GRAPHITE,markeredgecolor=GRAPHITE,label='Measured'),
        Line2D([],[],marker='o',color='none',markerfacecolor='white',markeredgecolor=GRAPHITE,label='Unmeasured'),
        Line2D([],[],marker='o',color='none',markerfacecolor=CLAY,markeredgecolor=CLAY,label='Target-context support'),
        Line2D([],[],marker='s',color='none',markerfacecolor='white',markeredgecolor=BLUE,label='Prediction target')],
        ncol=4,loc='center',bbox_to_anchor=(.51,.425),fontsize=8.3,
        handletextpad=.4,columnspacing=1.2,frameon=False)

    head(.035,.345,'c','Biological endpoint')
    fig.legend(handles=[Line2D([],[],color='none',marker='o',markerfacecolor=GRAPHITE,markeredgecolor=GRAPHITE,label='Observed'),
                        Line2D([],[],color='none',marker='s',markerfacecolor='white',markeredgecolor=BLUE,markeredgewidth=1.2,label='Predicted')],
               loc='center right',bbox_to_anchor=(.98,.352),ncol=2,
               fontsize=8.5,handlelength=1.5,handletextpad=.5,columnspacing=1.5,frameon=False)
    # All values below are illustrative, not experimental observations.
    for i,label in enumerate(['Expression','Change','Distribution','Identity','Phenotype']):
        ax=fig.add_axes([.065+.19*i,.105,.14,.17])
        ax.set_title(label,fontsize=9,pad=9)
        ax.set(xticks=[],yticks=[]);ax.spines[['top','right']].set_visible(False)
        ax.tick_params(length=0)
        if i<2:
            measured=np.array([.52,.85,.36]) if i==0 else np.array([-.22,.46,.13])
            predicted=np.array([.47,.72,.43]) if i==0 else np.array([-.17,.34,.19])
            ax.bar(np.arange(3)-.16,measured,width=.27,color=GRAPHITE)
            ax.bar(np.arange(3)+.16,predicted,width=.27,facecolor='white',edgecolor=BLUE,lw=1.2)
            ax.axhline(0,color=INK,lw=.8)
            ax.set(xlim=(-.6,2.6),ylim=(0,1) if i==0 else (-.32,.6),xlabel='Genes')
            ax.xaxis.labelpad=6
            if i==1:ax.text(-.08,0,'0',transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=8)
        elif i==2:
            x=np.linspace(-3,3,160)
            ax.plot(x,np.exp(-(x+.3)**2),color=GRAPHITE)
            ax.plot(x,.85*np.exp(-(x-.2)**2/1.4),color=BLUE,ls='--')
            ax.set(xlim=(-3,3),ylim=(0,1.15),xlabel='Expression')
            ax.xaxis.labelpad=6
        elif i==3:
            ax.scatter([.22,.78,.50],[.72,.72,.18],color=GRAPHITE,s=28)
            ax.scatter(.28,.53,facecolor='white',edgecolor=BLUE,lw=1.3,s=38,marker='s',zorder=4)
            for x,y,lab in [(.22,.72,'$A$'),(.78,.72,'$B$'),(.50,.18,'$C$')]:
                ax.annotate(lab,(x,y),xytext=(0,6),textcoords='offset points',ha='center',fontsize=9)
            ax.set(xlim=(0,1),ylim=(0,1.12),xlabel='Response space')
            ax.xaxis.labelpad=6
        else:
            x=np.array([.15,.3,.45,.6,.75,.9])
            ax.plot([0,1],[0,1],color=GRAPHITE,lw=.9,ls=(0,(1,2.5)),zorder=0)
            ax.set(xlim=(0,1),ylim=(0,1),aspect='equal')
            ax.scatter(x,[.22,.35,.32,.62,.69,.8],s=20,color=BLUE,zorder=3)
            ax.set(xlabel='Observed',ylabel='Predicted')
            ax.xaxis.labelpad=6;ax.yaxis.labelpad=5
    save(fig,'Review_framework')

def measurements():
    fig=plt.figure(figsize=(7.15,6.2))
    axes=[fig.add_axes(pos) for pos in [[.10,.60,.37,.29],[.59,.60,.37,.29],[.10,.14,.37,.28],[.59,.14,.37,.28]]]
    for j,ds in enumerate(['norman','tian']):
        ax=axes[j];f=csv(E/ds/'matched_retrieval_summary.csv').set_index('model');raw=csv(E/ds/'matched_retrieval_draws.csv')
        for model,col,label,ls in zip(['observed_split','ridge','knn'],[GRAPHITE,BLUE,CLAY],['Observed response','Ridge','Nearest neighbour'],['-','--',':']):
            ecdf(ax,100*raw[raw.model==model].accuracy,col,label,ls)
        ax.axvline(100*f.chance.iloc[0],color=GRAPHITE,lw=.9,ls=(0,(2,3)),zorder=0)
        ax.set(xlim=(-3,103),ylim=(0,1.04),xticks=[0,25,50,75,100],yticks=[0,.5,1],xlabel='Exact identity retrieved (%)',ylabel='Cumulative fraction')
        panel(ax,'ab'[j],f'{ds.title()} ({int(f.n_targets.iloc[0])} targets)')
    handles,labs=axes[0].get_legend_handles_labels();fig.legend(handles,labs,loc='upper center',bbox_to_anchor=(.53,.99),ncol=3,fontsize=8.5)
    s=csv(A/'population_condition_summary.csv');s=s[s.alpha==1];ax=axes[2];order=['support_2','support_1','support_0']
    for pop,label,ls,mark in [('exposure_defined_23','Direct removal, 23','-','o'),('all_27','Direct removal, 27','--','^')]:
        f=s[s.population==pop].set_index('condition');ax.plot([0,1,2],f.loc[order,'mse_mean']*1000,ls,marker=mark,color=BLUE,label=label,ms=4.5)
    f=s[s.population=='exposure_defined_23'].set_index('condition');ax.plot([0,1,2],f.loc[['support_2','size_control_1','size_control_2'],'mse_mean']*1000,':s',color=GRAPHITE,label='Unrelated removal, 23',ms=4)
    val=float(f.measured_additive_mse.iloc[0])*1000;ax.scatter(0,val,marker='D',color=CLAY,s=30,label='Measured additive')
    ax.set(xlim=(-.15,2.15),ylim=(0,7.5),xticks=[0,1,2],yticks=[0,2,4,6],xlabel='Singleton responses removed',ylabel=r'Mean MSE ($\times10^{-3}$)')
    panel(ax,'c','Singleton removal');ax.legend(fontsize=8.1,loc='lower left',frameon=False,labelspacing=.3)
    p=csv(A/'paired_target_differences.csv');p=p[p.alpha==1];ax=axes[3]
    target_points(ax,p,'two_support_mse','zero_support_mse');lim=(-.3,max(p.two_support_mse.max(),p.zero_support_mse.max())*1100);identity(ax,lim)
    ax.set(xlabel=r'Two responses: MSE ($\times10^{-3}$)',ylabel=r'Zero responses: MSE ($\times10^{-3}$)')
    panel(ax,'d','Target-level errors')
    handles,labs=ax.get_legend_handles_labels();fig.legend(handles,labs,loc='lower center',bbox_to_anchor=(.53,.006),ncol=2,fontsize=8.2)
    save(fig,'Measurements')

def paired_targets():
    p=csv(A/'paired_target_differences.csv');p=p[p.alpha==1].sort_values(['paired_mse_difference','target']).reset_index(drop=True)
    fig=plt.figure(figsize=(7.15,7.4));a=fig.add_axes([.345,.08,.245,.82]);b=fig.add_axes([.69,.08,.27,.82])
    v=p[['two_support_mse','zero_support_mse']].to_numpy()*1000
    cmap=colors.LinearSegmentedColormap.from_list('mse',['#FFFFFF','#C4CFDC',BLUE])
    im=a.imshow(v,cmap=cmap,aspect='auto',vmin=0,vmax=np.ceil(v.max()))
    a.set(xticks=[0,1],xticklabels=['Two','Zero'],yticks=range(len(p)),yticklabels=[x.target.replace('_',' + ')+(' †' if not x.exposure_representable else '') for x in p.itertuples()])
    a.tick_params(axis='y',length=0,labelsize=8.6);a.tick_params(axis='x',length=0);a.spines[:].set_visible(False);a.set_xlabel('Singleton responses')
    d=p.paired_mse_difference.to_numpy()*1000
    b.barh(np.arange(len(p)),d,color=[BLUE if x>=0 else CLAY for x in d],height=.65)
    b.axvline(0,color=INK,lw=.9);b.set(ylim=(len(p)-.5,-.5),yticks=[],xlabel=r'MSE difference ($\times10^{-3}$)',xlim=(-1.4,3.65),xticks=[-1,0,1,2,3]);b.spines.left.set_visible(False)
    fig.text(.345,.95,'a',weight='bold',fontsize=12);fig.text(.385,.95,'Prediction error',fontsize=10)
    fig.text(.69,.95,'b',weight='bold',fontsize=12);fig.text(.73,.95,'Zero − two',fontsize=10)
    cax=fig.add_axes([.345,.925,.245,.012]);bar=fig.colorbar(im,cax=cax,orientation='horizontal');bar.ax.xaxis.set_ticks_position('bottom');bar.set_ticks([0,5,10]);bar.ax.tick_params(labelsize=8)
    fig.text(.345,.983,r'MSE ($\times10^{-3}$)',fontsize=9)
    save(fig,'PairedTargetDifferences')

def regularization():
    s=csv(A/'population_condition_summary.csv');l=csv(A/'leave_component_out.csv')
    fig,ax=plt.subplots(1,2,figsize=(7.15,3.35));fig.subplots_adjust(left=.10,right=.97,bottom=.23,top=.85,wspace=.46)
    for pop,ls,label in [('exposure_defined_23','-','23 targets'),('all_27','--','27 targets')]:
        for arm,col,mark,arm_label in [('support_2',BLUE,'o','Two'),('support_0',CLAY,'s','Zero')]:
            f=s[(s.population==pop)&(s.condition==arm)].sort_values('alpha');ax[0].plot(f.alpha,f.mse_mean*1000,ls,marker=mark,color=col,label=arm_label+', '+label,ms=4)
    ax[0].set(xscale='log',xticks=[.1,1,10],xticklabels=['0.1','1','10'],xlabel=r'Ridge penalty $\alpha$',ylabel=r'Mean MSE ($\times10^{-3}$)');panel(ax[0],'a','Regularization');ax[0].legend(fontsize=8.2,labelspacing=.25)
    for pop,col,label,ls in [('all_27',GRAPHITE,'27 targets; 39 omissions','-'),('exposure_defined_23',BLUE,'23 targets; 33 omissions','--')]:
        f=l[(l.population==pop)&(l.alpha==1)].sort_values('excluded_component');ecdf(ax[1],f.percent_change,col,label,ls)
    ax[1].set(xlim=(0,26),ylim=(0,1.04),yticks=[0,.5,1],xlabel='MSE increase after removal (%)',ylabel='Cumulative fraction');panel(ax[1],'b','Component omission');ax[1].legend(fontsize=8.2,loc='upper left',bbox_to_anchor=(-.03,1),labelspacing=.3)
    save(fig,'RegularizationAndComponentDependence')

def decision():
    s=csv(Q/'policy_summary.csv');p=s[s.population=='exposure_defined_23'].set_index('policy');rr=csv(Q/'random_reference.csv').set_index('population').loc['exposure_defined_23']
    t=csv(Q/'complete_target_table.csv');outcomes=csv(Q/'all_available_action_outcomes.csv');random=np.load(Q/'random_assignment_indices.npz')
    targets=random['targets'];keep=np.array([bool(t.set_index('target').loc[x,'exposure_representable']) for x in targets]);arms=t.set_index('target').loc[targets,['component_a_mse','component_b_mse']].to_numpy()
    sampled=arms[np.arange(len(targets))[None,:],random['choices']][:,keep].mean(1)
    np.testing.assert_allclose(np.quantile(sampled,[.025,.975]),[rr.assignment_q025,rr.assignment_q975],atol=1e-15)
    fig=plt.figure(figsize=(7.15,6.8));a=fig.add_axes([.13,.68,.80,.23]);b=fig.add_axes([.20,.125,.59,.36])
    a.hist(sampled*1000,bins=45,density=True,color='#CED2D7',edgecolor='white',lw=.5,label='Random assignments')
    for value,col,ls,label in [(p.loc['random','no_acquisition_mse'],GRAPHITE,'--','No acquisition (0)'),(p.loc['random','both_measured_mse'],GRAPHITE,':','Both measured (2)'),(p.loc['random','mean_mse'],INK,'-.','Random expectation (1)'),(p.loc['target_design_variance','mean_mse'],BLUE,'-','Variance rule (1)'),(p.loc['least_coverage','mean_mse'],CLAY,'--','Coverage rule (1)')]:
        a.axvline(value*1000,color=col,ls=ls,lw=1.5,label=label)
    a.axvspan(rr.assignment_q025*1000,rr.assignment_q975*1000,color=GRAPHITE,alpha=.08,zorder=0)
    a.set(xlim=(3.5,4.6),xlabel=r'Mean MSE ($\times10^{-3}$)',ylabel='Density');panel(a,'a','One-profile acquisition')
    handles,labs=a.get_legend_handles_labels();fig.legend(handles,labs,loc='center',bbox_to_anchor=(.53,.565),ncol=3,fontsize=8.1,columnspacing=1.2)
    target_points(b,t,'exact_random_expected_mse','mse');identity(b,(-.3,15))
    b.set(xlabel=r'Random expected MSE ($\times10^{-3}$)',ylabel=r'Variance-rule MSE ($\times10^{-3}$)');panel(b,'b','Target-level errors')
    handles,labs=b.get_legend_handles_labels();fig.legend(handles,labs,loc='lower center',bbox_to_anchor=(.50,.005),ncol=2,fontsize=8.2)
    save(fig,'decision_case')

def influence():
    t=csv(I/'primary_target_influence.csv').sort_values('random_minus_variance_mse',ascending=False);s=js(I/'influence_summary.json')
    fig,ax=plt.subplots(figsize=(7.15,4.8));fig.subplots_adjust(left=.11,right=.91,bottom=.40,top=.89)
    vals=t.random_minus_variance_mse.to_numpy()*1000
    ax.bar(np.arange(len(t)),vals,width=.73,color=[BLUE if v>=0 else CLAY for v in vals],linewidth=0)
    ax.axhline(0,color=GRAPHITE,lw=.9)
    ax.set_xticks(range(len(t)),[x.replace('_',' + ') for x in t.target],rotation=65,ha='right',fontsize=8.5)
    for label,target in zip(ax.get_xticklabels(),t.target):
        if target in s['named_targets']:label.set_weight('bold')
    ax.set(xlim=(-.7,len(t)-.3),ylim=(-.88,1.85),ylabel=r'Random MSE − rule MSE ($\times10^{-3}$)')
    sec=ax.secondary_yaxis('right',functions=(lambda x:100*x/(1000*s['net_summed_gain']),lambda x:x*(1000*s['net_summed_gain'])/100));sec.set_ylabel('Share of signed net gain (%)',fontsize=9)
    ax.set_title('Contribution of each acquisition decision',loc='left',fontsize=10,pad=12)
    save(fig,'decision_case_influence')

def batches():
    conditions=['original_saved_budget','target_specific_matched_budget','common_batch_composition','cross_batch_groups']
    fig,axes=plt.subplots(2,4,figsize=(7.15,5.45));fig.subplots_adjust(left=.10,right=.97,bottom=.14,top=.80,wspace=.28,hspace=.90)
    for ai,ds in enumerate(['norman','tian']):
        part=csv(B/ds/'summary.csv');draws=csv(B/ds/'reciprocal_averaged_draws.csv');original=csv(E/ds/'matched_retrieval_draws.csv');nt=int(part.n_targets.iloc[0]);old=int(part[part.condition==conditions[0]].cells_per_half.iloc[0]);n=int(part[part.condition==conditions[1]].cells_per_half.iloc[0])
        for ci,condition in enumerate(conditions):
            ax=axes[ai,ci]
            for model,label,col,ls in zip(['observed_split','ridge','knn'],['Observed response','Ridge','Nearest neighbour'],[GRAPHITE,BLUE,CLAY],['-','--',':']):
                raw=original[original.model==model] if ci==0 else draws[(draws.model==model)&(draws.condition==condition)]
                values=raw.accuracy;summary=part[(part.model==model)&(part.condition==condition)].iloc[0]
                assert len(values)==200
                np.testing.assert_allclose([values.mean(),*values.quantile([.025,.975])],[summary.accuracy_mean,summary.accuracy_q025,summary.accuracy_q975],atol=1e-12)
                ecdf(ax,100*values,col,label,ls)
            ax.axvline(100/nt,color=GRAPHITE,ls=(0,(2,3)),lw=.8,zorder=0)
            ax.set(xlim=(-3,103),ylim=(0,1.04),xticks=[0,50,100],yticks=[0,.5,1]);ax.set_title([f'Target-specific\n{old} cells / half',f'Target-specific\n{n} cells / half',f'Common mixture\n{n} cells / half',f'Cross groups\n{n} cells / half'][ci],fontsize=8.5,pad=9)
            if ci==0:ax.set_ylabel('Cumulative fraction')
            else:ax.tick_params(labelleft=False)
        pos=axes[ai,0].get_position();fig.text(.035,pos.y1+.095,'ab'[ai],weight='bold',fontsize=12);fig.text(.10,pos.y1+.095,f'{ds.title()} ({nt} targets)',fontsize=10)
    handles,labs=axes[0,0].get_legend_handles_labels();fig.legend(handles,labs,ncol=3,loc='upper center',bbox_to_anchor=(.54,.995),fontsize=8.5)
    fig.text(.53,.035,'Exact identity retrieved (%)',ha='center',fontsize=9)
    save(fig,'batch_matching')

def flow():
    """Reconcile recorded screening streams with the unchanged study catalogue."""
    c=js(D/'current_counts.json')
    f=js(R/'evidence/screening/decisions/derived/final_flow_counts.json')
    g=f['new7272_final_groups']
    studies=csv(D/'studies_current.csv')
    membership,stream_counts=flow_membership(R)
    historical=stream_counts['initial']
    screened=csv(D/'supplementary_screening.csv')
    dispositions=screened.final_decision.value_counts()
    followed=f['original35_current_counts']
    # Follow-up timing and search origin are different: use the source-screen
    # groups, not the catalogue's administrative update-cohort labels.
    september=int(dispositions['Include']+followed['Include'])
    october=int(g['include_records'])
    sept_excluded=int(sum(dispositions.get(k,0) for k in ['Exclude at title','Exclude at abstract','Exclude'])+followed['Exclude after full text'])
    prior=int(dispositions['Linked prior study'])
    versions=int(dispositions['Linked report version']+followed['Linked report version'])
    unavailable=followed['Unresolved: source unavailable'];unresolved=followed['Unresolved eligibility']
    assert historical==151-5-3-1
    assert september==int(dispositions['Include'])+followed['Include']==57
    assert september+sept_excluded+prior+versions+unavailable+unresolved==len(screened)==1079
    assert sum(g.values())==f['newly_unassessed_records']
    assert september==stream_counts['supplementary']
    assert october==stream_counts['update']==g['include_records']==31
    assert historical+september+october==len(studies)==c['studies']==230
    fig=plt.figure(figsize=(7.15,7.4))
    ax=fig.add_axes([.035,.02,.93,.96]);ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
    def box(x,y,w,h,t,dashed=False):
        ax.add_patch(Rectangle((x,y),w,h,facecolor='white',edgecolor=GRAPHITE,lw=1,
                               linestyle=(0,(4,3)) if dashed else '-'))
        ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=8.5,linespacing=1.4)
    def arrow(x,y,xx,yy):
        ax.annotate('',xy=(xx,yy),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',color=GRAPHITE,lw=1))
    cols=[0,.35,.70]
    for x,label in zip(cols,['Initial search','Supplementary search','Update search']):
        ax.text(x+.15,.985,label,ha='center',va='top',fontsize=10)
    box(0,.735,.30,.20,'2,965 records retrieved\n702 pre-screen removals\n2,263 records screened\n2,095 records excluded',True)
    box(.35,.735,.30,.20,'30 September 2026\n1,908 records retrieved\n829 duplicate returns\n1,079 records screened')
    box(.70,.735,.30,.20,f"8 October 2026\n{f['retrieved_records']:,} records retrieved\n{f['duplicate_returns']:,} duplicate returns\n{f['unique_records']:,} unique records")
    for x in cols:arrow(x+.15,.735,x+.15,.695)
    box(0,.39,.30,.30,'168 reports assessed\n16 reports excluded\n\n152 reports / 151 studies\n\n6 studies excluded\n3 eligibility unresolved')
    box(.35,.39,.30,.30,f"{sept_excluded} records excluded\n{prior} prior-study links\n{versions} report-version links\n{unavailable} sources unavailable\n{unresolved} eligibility unresolved\n\n49 directly included studies\n8 included after follow-up")
    box(.70,.39,.30,.30,f"{f['initial_prior_record_links']} prior-record links\n{f['newly_unassessed_records']:,} new records assessed\n\n{g['excluded_records']:,} records excluded\n{g['linked_report_records']} report-version links\n{g['source_unavailable_records']} sources unavailable\n{g['unresolved_eligibility_records']} eligibility unresolved\n{g['include_records']} records mapped to new studies")
    for x,n in zip(cols,[historical,september,october]):
        arrow(x+.15,.39,x+.15,.345)
        box(x,.26,.30,.08,f'{n} included studies')
        arrow(x+.15,.26,.50,.195)
    box(.18,.09,.64,.10,f"{c['studies']} studies included in the review\n{c['reports']} retained reports")
    ax.text(.5,.035,'Publication eligibility cutoff: 16 July 2026',ha='center',fontsize=9)
    save(fig,'Review_flow')
    QA['flow_accounting']={'initial_studies':historical,'supplementary_studies':september,
                          'update_studies':october,'total_studies':len(studies),
                          'supplementary_screening_records':len(screened),
                          'supplementary_final_dispositions_sum':september+sept_excluded+prior+versions+unavailable+unresolved,
                          'update_final_dispositions_sum':sum(g.values()),
                          'catalogue_membership_changed':False,
                          'all_studies_mapped_exactly_once':True,
                          'membership':membership}

def evidence_matrix():
    f=csv(D/'scientific_question_design_matrix_current.csv');v=f.iloc[:,1:].to_numpy();assert int(v.sum())==js(D/'current_counts.json')['mechanisms']
    fig=plt.figure(figsize=(7.15,7.7));ax=fig.add_axes([.37,.07,.52,.79])
    cmap=colors.LinearSegmentedColormap.from_list('review_blue',['#EDF1F5','#B5C2D1',BLUE]);cmap.set_bad('white')
    im=ax.imshow(np.ma.masked_equal(v,0),cmap=cmap,norm=colors.LogNorm(vmin=1,vmax=v.max()),aspect='auto')
    ax.set_xticks(range(5),['Fixed target\ninformation','Support +\ntargets','Fixed forecast\nscoring','Other design\nchanges','Design\nunresolved'],fontsize=8.3);ax.xaxis.tick_top()
    ax.set_yticks(range(len(f)),[textwrap.fill(q,28) for q in f.Question],fontsize=8.7)
    ax.set_xticks(np.arange(-.5,5,1),minor=True);ax.set_yticks(np.arange(-.5,len(f),1),minor=True)
    ax.grid(which='minor',color='white',lw=1);ax.tick_params(which='both',length=0);ax.spines[:].set_visible(False)
    cax=fig.add_axes([.91,.07,.018,.79]);bar=fig.colorbar(im,cax=cax,ticks=[1,3,10,30,100]);bar.ax.set_yticklabels(['1','3','10','30','100']);bar.ax.tick_params(labelsize=8.5,pad=2);bar.set_label('Task comparisons',fontsize=9,labelpad=2)
    fig.text(.045,.97,'Scientific questions and comparison designs',fontsize=11)
    save(fig,'Review_direction')

def reference_objects():
    data=js(R/'results/method_checks/counterexample.json')
    fig=plt.figure(figsize=(7.15,5.55));axes=[fig.add_axes(p) for p in [[.12,.59,.32,.29],[.63,.59,.32,.29],[.12,.14,.32,.28],[.63,.14,.32,.28]]]
    cmap=colors.LinearSegmentedColormap.from_list('signed',[CLAY,'#FFFFFF',BLUE]);norm=colors.TwoSlopeNorm(vmin=-5.1,vcenter=0,vmax=5.1)
    for ax,values,labels,title,letter in [(axes[0],np.asarray(data['pool']),[str(i+1) for i in range(6)],'Control cells','a'),(axes[1],np.vstack([data['predictions'],data['truth']]),[r'$p_1$',r'$p_0$',r'$y$'],'Fixed responses','b')]:
        im=ax.imshow(values,cmap=cmap,norm=norm,aspect='auto');ax.set(xticks=range(4),xticklabels=range(1,5),yticks=range(len(labels)),yticklabels=labels,xlabel='Gene');ax.tick_params(length=0);ax.spines[:].set_visible(False);panel(ax,letter,title)
    axes[0].set_ylabel('Cell');cax=fig.add_axes([.49,.59,.018,.29]);cb=fig.colorbar(im,cax=cax,ticks=[-5,0,5]);cb.ax.tick_params(labelsize=8)
    ax=axes[2];ax.imshow([[0,1],[1,0]],cmap=colors.ListedColormap([BLUE,CLAY]),vmin=0,vmax=1)
    for i in range(2):
        for j in range(2):ax.text(j,i,'Shared' if i==j else 'Nonshared',ha='center',va='center',color='white',fontsize=9)
    ax.set(xticks=[0,1],xticklabels=['$c_A$','$c_B$'],yticks=[0,1],yticklabels=['$c_A$','$c_B$'],xlabel='Test-response reference',ylabel='Prediction reference');ax.tick_params(length=0);ax.spines[:].set_visible(False);panel(ax,'c','Reference pairing')
    ax=axes[3];vals=np.array(data['shared_nonshared_mean_advantages'])
    for j,arm in enumerate(['shared','nonshared']):base.arm_curve(ax,data['k'],vals[:,j],arm,label=arm.title())
    ax.axhline(data['ideal_Pearson_advantage'],color=GRAPHITE,ls=(0,(4,3)),lw=1.2,label='Ideal control');ax.axhline(0,color=INK,lw=.9)
    ax.set(xlim=(.88,3.12),ylim=(-.06,.445),xticks=[1,2,3],yticks=[0,.2,.4],xlabel='Controls per reference, $k$',ylabel='Model advantage');panel(ax,'d','Six-cell counterexample');ax.legend(loc='center left',bbox_to_anchor=(0,.43),fontsize=8.2,labelspacing=.3)
    save(fig,'FigS2')

def rpe1():
    rep=js(R/'results/rpe1_replay/verification.json');fig=plt.figure(figsize=(7.15,5.7));axes=[fig.add_axes(p) for p in [[.11,.62,.35,.27],[.625,.62,.325,.27],[.11,.14,.35,.27],[.625,.14,.325,.27]]]
    ax=axes[0];panel(ax,'a','Scores at $k=4$')
    for pi in [0,1]:
        row=rep['budgets'][1]['pools'][pi]
        for m,col in [(0,BLUE),(1,CLAY)]:
            sh,ns=row['shared_p1_p0'][m],row['nonshared_p1_p0'][m]
            ax.plot([0,1],[ns,sh],color=col,marker='o' if pi==0 else 's',linestyle='-' if pi==0 else '--',mfc=col if pi==0 else 'white',mew=1.1)
            if pi==0:ax.text(1.07,sh,r'$p_1$' if m==0 else r'$p_0$',va='center',fontsize=10)
    ax.set(xticks=[0,1],xticklabels=['Nonshared','Shared'],xlim=(-.15,1.28),ylim=(-.02,.68),yticks=[0,.2,.4,.6],ylabel='Pearson score');ax.legend(handles=[Line2D([],[],marker='o',color=GRAPHITE,label='R1'),Line2D([],[],marker='s',color=GRAPHITE,mfc='white',linestyle='--',label='R2')],fontsize=8.3,loc='lower right',ncol=2)
    ax=axes[1];panel(ax,'b','Paired model advantage');z=np.load(R/'results/rpe1_replay/scores_k04.npz')['scores'][:,:,:,0,:,:]
    for pi in [0,1]:
        for arm,cols,col in [('Shared',slice(0,2),BLUE),('Nonshared',slice(2,4),CLAY)]:
            scores=z[pi,...,cols].mean(-1);values=(scores[...,0]-scores[...,1]).mean(1)
            recorded=rep['budgets'][1]['pools'][pi][arm.lower()+'_p1_p0'];np.testing.assert_allclose(values.mean(),recorded[0]-recorded[1],atol=1e-12)
            ecdf(ax,values,col,f'{arm}, R{pi+1}','-' if pi==0 else '--')
    ax.set(xlim=(.15,.39),ylim=(0,1.04),xticks=[.2,.3],yticks=[0,.5,1],xlabel=r'Pearson advantage, $p_1-p_0$',ylabel='Cumulative fraction')
    handles,_=ax.get_legend_handles_labels();ax.legend(handles[:2],['Shared','Nonshared'],fontsize=8.1,loc='center',bbox_to_anchor=(.53,.75),labelspacing=.3)
    axes[2].axis('off');panel(axes[2],'c','Target-level transitions')
    tab=csv(R/'results/rpe1_replay/transition_9cells_source.csv').query("k == 4 and metric == 'pearson' and tolerance == .01")
    cmap=colors.LinearSegmentedColormap.from_list('counts',['#E9EEF3',BLUE]);cmap.set_bad('white')
    for j,pool in enumerate(['R1','R2']):
        ax=fig.add_axes([.11+j*.205,.155,.145,.22]);arr=np.array([[int(tab[(tab.shared==s)&(tab.nonshared==n)][pool].iloc[0]) for n in ['p0','U','p1']] for s in ['p0','U','p1']]);assert arr.sum()==547
        im=ax.imshow(np.ma.masked_equal(arr,0),cmap=cmap,norm=colors.LogNorm(vmin=1,vmax=400),aspect='equal');ax.set(xticks=range(3),yticks=range(3),xticklabels=[r'$p_0$','U',r'$p_1$'],yticklabels=[r'$p_0$','U',r'$p_1$']);ax.set_title(pool,fontsize=9,pad=6);ax.tick_params(length=0,pad=4);ax.spines[:].set_visible(False)
        if j==0:ax.set_ylabel('Shared')
    cax=fig.add_axes([.11,.08,.35,.012]);cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[1,10,100,400]);cb.ax.set_xticklabels(['1','10','100','400']);cb.ax.tick_params(labelsize=8);fig.text(.285,.025,'Targets',ha='center',fontsize=9);fig.text(.285,.395,'Nonshared',ha='center',fontsize=9)
    ax=axes[3];panel(ax,'d','Reference budget');ks=np.array([v['k'] for v in rep['budgets']])
    for pi,col in [(0,BLUE),(1,CLAY)]:
        vals=np.array([v['pools'][pi]['mean_delta'] for v in rep['budgets']]);q=np.array([v['pools'][pi]['reference_quantiles'] for v in rep['budgets']]);ax.fill_between(ks,q[:,0],q[:,1],color=col,alpha=.16,lw=0);ax.plot(ks,vals,color=col,marker='o' if pi==0 else 's',mfc=col if pi==0 else 'white',ls='-' if pi==0 else '--',label=f'R{pi+1}')
    ax.set(xscale='log',xticks=ks,xticklabels=ks,xlabel='Controls per stratum\nper reference, $k$',ylabel=r'$\Delta=D_N-D_S$',ylim=(.085,.168),yticks=[.10,.13,.16]);ax.minorticks_off();ax.legend(loc='upper right',ncol=2,fontsize=8.3)
    save(fig,'FigS3')

def base_supplements():
    mapping={'Fig3':'FigS4','Fig4':'FigS5','FigS1':'FigS1'}
    original=base.save;base.save=lambda fig,name:save(fig,mapping[name])
    try:
        for fun in [base.figs1,base.fig3,base.fig4]:fun()
    finally:base.save=original
    reference_objects();rpe1()

def coordinate_checks():
    p=csv(A/'paired_target_differences.csv').query('alpha == 1')
    assert len(p)==27 and p.exposure_representable.sum()==23
    np.testing.assert_allclose(p.zero_support_mse-p.two_support_mse,p.paired_mse_difference,atol=1e-15)
    assert (p.paired_mse_difference>0).sum()==18 and (p.paired_mse_difference<0).sum()==9
    for ds in ['norman','tian']:
        raw=csv(E/ds/'matched_retrieval_draws.csv');summary=csv(E/ds/'matched_retrieval_summary.csv').set_index('model')
        for model in ['observed_split','ridge','knn']:
            values=raw[raw.model==model].accuracy
            assert len(values)==200
            np.testing.assert_allclose([values.mean(),*values.quantile([.025,.975])],summary.loc[model,['accuracy_mean','accuracy_q025','accuracy_q975']].astype(float),atol=1e-12)
    t=csv(Q/'complete_target_table.csv');assert len(t)==27 and t.exposure_representable.sum()==23
    assert t[['exact_random_expected_mse','mse']].to_numpy().min()>-.0003 and t[['exact_random_expected_mse','mse']].to_numpy().max()<.015
    inf=csv(I/'primary_target_influence.csv');assert len(inf)==23
    np.testing.assert_allclose(inf.random_minus_variance_mse.sum(),js(I/'influence_summary.json')['net_summed_gain'],atol=1e-15)
    return {'ablation_targets':27,'component_represented_targets':23,'higher_error_after_removal':18,'lower_error_after_removal':9,'technical_draws_per_model_per_screen':200,'selection_targets':27,'influence_targets':23,'all_scatter_points_within_axes':True,'stored_summary_coordinates_verified':True}

def numeric_snapshot():
    return {str(p.relative_to(R)):sha(p) for directory in [R/'results',R/'config'] for p in directory.rglob('*') if p.is_file() and p.suffix in ['.csv','.json','.npz','.npy'] and not p.name.endswith('production_check.json')}

def main():
    before=numeric_snapshot();OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        framework();measurements();paired_targets();regularization();decision();influence();batches();flow();evidence_matrix();base_supplements()
    after=numeric_snapshot();assert before==after,'Frozen numerical files changed'
    QA['coordinate_checks']=coordinate_checks()
    QA['preservation']={'scientific_files_unchanged':len(before),'source_hashes':before,'source_hashes_scope':'Input bytes at this rendering run; supplied package hashes are recorded in MANIFEST.json.','model_or_inference_rerun':False}
    QA['style']={'vector_font':STYLE['font.family'],'math_font':'STIX','text':INK,'series':[BLUE,CLAY,GRAPHITE],'forest_plots':False,'numeric_table_panels':False,'explanatory_arrow_schematics':False,'distribution_display':'ECDFs retain all saved technical realizations; uncertainty tables remain in the supplementary results'}
    (R/'outputs/unified_figure_verification.json').write_text(json.dumps(QA,indent=2)+'\n')
    print('All 14 active figures rendered; frozen inputs unchanged.',flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure',choices=['all','framework','flow'],default='all',
                        help='Render the complete set or one selected overview figure.')
    args=parser.parse_args()
    if args.figure=='all':
        main()
    else:
        before=numeric_snapshot();OUT.mkdir(parents=True, exist_ok=True)
        with plt.rc_context(STYLE):
            (framework if args.figure=='framework' else flow)()
        assert before==numeric_snapshot(),'Frozen numerical files changed'
        receipt=R/'outputs/unified_figure_verification.json'
        report=js(receipt) if receipt.exists() else {}
        report.update(QA)
        report[args.figure+'_refresh']={'scientific_files_unchanged':len(before),
                                     'other_figures_rerendered':False,
                                     'model_or_inference_rerun':False,
                                     'geometry':'Schematic; no experimental estimates.' if args.figure=='framework' else 'Recorded search, screening and study-linkage counts.'}
        receipt.write_text(json.dumps(report,indent=2)+'\n')
