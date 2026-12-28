"""Figure 5: paired differences of three-run means against CARVEPrep."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from paper_layout import finish

RUN_DIR=Path(sys.argv[1]).resolve()
OUT=Path(sys.argv[2]).resolve()
DEST=OUT.parent
TRAIN_SEEDS={'0','1','2'}
DATASETS=('adult','beers','breast_cancer','flights','hospitals','tax')
SHORT=('Ad','Be','BC','Fl','Ho','Tax')
FULL='four_actions'
ACTIONS=('two_actions','cell_level','prior_only_signal','structural_only_signal')
RULES=('evidence_rule','value_rule','no_gate','one_stage','certified_adoption')
VARIANTS=ACTIONS+RULES+('lora_mlp','proxy_probe')
# Use the same color and marker for each contrast across panels.
STYLE={'two_actions':('#4E79A7','s'),
 'cell_level':('#F28E2B','^'),
 'prior_only_signal':('#59A14F','D'),
 'structural_only_signal':('#B279A2','o'),
 'evidence_rule':('#8C564B','v'),
 'value_rule':('#AAAAAA','P'),
 'no_gate':('#17BECF','X'),
 'one_stage':('#6A3D9A','<'),
 'certified_adoption':('#4C9A9A','>'),
 'lora_mlp':('#BCBD22','h'),
 'proxy_probe':('#2B2B2B','d')}
assert set(STYLE)==set(VARIANTS)
assert len({t[0] for t in STYLE.values()})==len(VARIANTS) and len({t[1] for t in STYLE.values()})==len(VARIANTS)
COLORS={v:STYLE[v][0] for v in VARIANTS}
MARKERS={v:STYLE[v][1] for v in VARIANTS}
RADIAL_SCALE_PP=2.0
RADIAL_LIMITS_PP=(-50.0,12.0)
RADIAL_TICKS_PP=(-10,0,5)
RADIAL_LABEL_DEG=90.0
FIGSIZE=(5.5,2.35)
ROW_NAMES={'two_actions':'Deletion only','cell_level':'RepairAll','prior_only_signal':'Prior rank',
 'structural_only_signal':'Structure rank','value_rule':'Rerun','no_gate':'No validation',
 'evidence_rule':'Evidence rule','one_stage':'ICL only','certified_adoption':'e-process','lora_mlp':'LoRA fit',
 'proxy_probe':'Logistic'}
LEGEND_NAMES={FULL:'CARVEPrep',**ROW_NAMES}
assert set(LEGEND_NAMES)>={FULL,*VARIANTS}
MINUS='\u2212'
def signed(text):
    return text.replace('-',MINUS)

# Offset the Hospitals label toward Flights.
HO_LABEL_RADIUS=1.03
HO_LABEL_SHIFT_DEG=9.0
def mean_label(value):
    # Suppress the sign of means rounded to zero.
    rounded=round(value+1e-12,1)
    return '0.0' if rounded==0 else signed(f'{rounded:+.1f}')

def transformed(delta):
    return np.arcsinh(np.asarray(delta)/RADIAL_SCALE_PP)-np.arcsinh(RADIAL_LIMITS_PP[0]/RADIAL_SCALE_PP)

def raw_files():
    files=sorted(RUN_DIR.glob('*/f5/raw.csv'))
    if len(files)!=len(DATASETS):raise ValueError(f'Expected six raw files, found {len(files)}')
    return files

DATA_SEED={}

def load():
    rows=[]
    for path in raw_files():
        with path.open(newline='') as handle:rows+=[r for r in csv.DictReader(handle) if r['dataset'] in DATASETS]
    if any(r['status']!='ok' for r in rows):raise ValueError('Row with status other than ok')
    runs={}
    for r in rows:
        if DATA_SEED.setdefault(r['dataset'],r['seed'])!=r['seed']:raise ValueError(f"Two data seeds on {r['dataset']}")
        cell=runs.setdefault((r['dataset'],r['variant']),{})
        if r['train_seed'] in cell:raise ValueError(f"Duplicate run {r['dataset']} {r['variant']} {r['train_seed']}")
        cell[r['train_seed']]=float(r['test_acc'])
    for d in DATASETS:
        for v in (FULL,)+VARIANTS:
            if set(runs.get((d,v),{}))!=TRAIN_SEEDS:raise ValueError(f'Missing training runs for {d} {v}')
    mean3={key:float(np.mean([cell[t] for t in sorted(cell)])) for key,cell in runs.items()}
    delta={v:np.array([100*(mean3[(d,v)]-mean3[(d,FULL)]) for d in DATASETS]) for v in VARIANTS}
    cells={key:{'mean3':mean3[key],'runs':runs[key]} for key in runs}
    return delta,cells

def axes_at(fig,x,y,size,polar=False):
    return fig.add_axes([x/FIGSIZE[0],y/FIGSIZE[1],size/FIGSIZE[0],size/FIGSIZE[1]],projection='polar' if polar else None)

def radar(ax,delta,variants,show_radial_labels):
    theta=np.linspace(0,2*np.pi,6,endpoint=False)
    angles=np.r_[theta,theta[0]]
    ax.set_theta_offset(np.pi/2);ax.set_theta_direction(-1)
    ax.set_ylim(0,float(transformed(RADIAL_LIMITS_PP[1])))
    ax.set_xticks(theta);ax.set_xticklabels([])
    outer=float(transformed(RADIAL_LIMITS_PP[1]))
    for j,(angle,label) in enumerate(zip(theta,SHORT)):
        radius=outer*(1.055 if j in (0,3) else HO_LABEL_RADIUS if label=='Ho' else .97)
        if label=='Ho':angle=angle-np.deg2rad(HO_LABEL_SHIFT_DEG)
        ax.text(angle,radius,label,ha='center',va='center',fontsize=7.5,clip_on=False,
          bbox={'facecolor':'white','edgecolor':'none','pad':.05},zorder=25)
    ax.set_yticks(transformed(RADIAL_TICKS_PP))
    ax.set_yticklabels([])
    if show_radial_labels:
        for tick in RADIAL_TICKS_PP:
            label = signed(f'{tick:+g}' if tick > 0 else f'{tick:g}')
            ax.text(np.deg2rad(RADIAL_LABEL_DEG),float(transformed(tick)),label,ha='center',va='center',
                    fontsize=6.5,zorder=30)
    ax.grid(color='#B8B8B8',lw=.4,alpha=.40)
    ax.spines['polar'].set_color('#111111');ax.spines['polar'].set_linewidth(.9)
    baseline=float(transformed(0))
    ax.fill(angles,np.full_like(angles,baseline),facecolor='#D62728',alpha=.13,edgecolor='none',zorder=0)
    ax.plot(angles,np.full_like(angles,baseline),color='#D62728',lw=1.9,zorder=3)
    # Draw smaller markers last to show coincident observations.
    sizes=np.linspace(7.0,3.8,len(variants))
    for k,v in enumerate(variants):
        values=transformed(delta[v]);closed=np.r_[values,values[0]]
        assert np.all(closed>=0) and np.all(closed<=transformed(RADIAL_LIMITS_PP[1]))
        ax.plot(angles,closed,color=COLORS[v],ls='-',lw=1.6,zorder=5)
        ax.plot(theta,values,color=COLORS[v],ls='none',marker=MARKERS[v],ms=float(sizes[k]),
          mec='white',mew=.35,zorder=10+k,clip_on=False)
    ax.set_axisbelow(True)

def linear_style(ax):
    for sp in ax.spines.values():sp.set_visible(True);sp.set_color('#111111');sp.set_linewidth(.9)
    ax.grid(axis='x',color='#BBBBBB',lw=.5,alpha=.50)
    ax.tick_params(axis='x',top=True,direction='in',length=3,pad=3)
    ax.tick_params(axis='y',left=True,right=True,direction='in',length=2.5,pad=3)
    ax.axvline(0,color='#222222',ls=(0,(3,2)),lw=1.0,zorder=1)
    ax.set_axisbelow(True)

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    delta,cells=load()
    order=sorted(VARIANTS,key=lambda v:float(np.mean(delta[v])),reverse=True)
    allvalues=np.concatenate(list(delta.values()))
    radial_values=np.concatenate([delta[v] for v in ACTIONS+RULES])
    assert radial_values.min()>RADIAL_LIMITS_PP[0] and radial_values.max()<RADIAL_LIMITS_PP[1]
    plt.rcdefaults()
    plt.rcParams['hatch.linewidth']=0.5
    plt.rcParams.update({'font.size':8.3,
      'axes.labelsize':8.3,'xtick.labelsize':7.0,'ytick.labelsize':6.6,'legend.fontsize':7.4,
      'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
      'savefig.dpi':450,'axes.unicode_minus':True})
    fig=plt.figure(figsize=FIGSIZE,facecolor='white')
    side=1.14
    # Share labels on the right of panels c and d.
    a=axes_at(fig,.04,.72,side,True)
    b=axes_at(fig,1.28,.72,side,True)
    c=axes_at(fig,2.52,.72,side)
    d=axes_at(fig,3.66,.72,side)
    radar(a,delta,ACTIONS,True);radar(b,delta,RULES,False)
    positions=np.arange(len(order))
    box=c.boxplot([delta[v] for v in order],vert=False,positions=positions,widths=.55,
      whis=(0,100),patch_artist=True,showfliers=False,
      medianprops={'color':'#111111','lw':1.8},whiskerprops={'color':'#333333','lw':1.5},
      capprops={'color':'#333333','lw':1.5})
    for p,v in zip(box['boxes'],order):p.set_facecolor(COLORS[v]);p.set_alpha(.36);p.set_edgecolor('#222222');p.set_linewidth(1.0)
    for y,v in enumerate(order):
        # Offset tied points by dataset.
        c.scatter(delta[v],y+np.linspace(-.16,.16,6),s=18,marker=MARKERS[v],color=COLORS[v],edgecolor='#222222',lw=.25,zorder=4)
    c.set_xlim(-49,12);c.set_xticks([-40,-20,0])
    c.set_yticks(positions);c.tick_params(labelleft=False)
    means=[float(np.mean(delta[v])) for v in order]
    bars=d.barh(positions,means,height=.63,color=[COLORS[v] for v in order],alpha=.82,edgecolor='#222222',lw=.45)
    for i,bar in enumerate(bars):bar.set_hatch(['///','\\\\','..','xx'][i%4])
    d.set_xlim(-17.8,7.8);d.set_xticks([-12,-6,0])
    d.sharey(c)
    d.set_yticks(positions);d.set_yticklabels([ROW_NAMES[v] for v in order]);d.tick_params(labelleft=False,labelright=True,pad=1)
    for i,value in enumerate(means):
        d.annotate(mean_label(value),xy=(value,i),xytext=(3 if value>=0 or value<=-8 or mean_label(value)=='0.0' else -3,0),textcoords='offset points',
          va='center',ha='left' if value>=0 or value<=-8 or mean_label(value)=='0.0' else 'right',fontsize=6.6,
          bbox={'facecolor':'white','edgecolor':'none','alpha':.85,'pad':.08} if value<=-8 else None)
    for ax in (c,d):
        ax.set_ylim(len(order)-.5,-.5);linear_style(ax)
    c.set_xlabel('Change (pp)',labelpad=3,fontsize=7.6)
    d.set_xlabel('Mean change (pp)',labelpad=3,fontsize=7.6)
    handles=[Patch(facecolor='#D62728',alpha=.20,edgecolor='#D62728',label=LEGEND_NAMES[FULL])]
    handles += [Line2D([],[],color=COLORS[v],ls='-',marker=MARKERS[v],ms=4.9,mew=.4,
       mec='#222222',lw=1.6,label=LEGEND_NAMES[v]) for v in order]
    # Interleave legend entries for Matplotlib's column-first layout.
    upper,lower=handles[:6],handles[6:]
    arranged=[h for pair in zip(upper,lower) for h in pair]
    assert len(arranged)==len(handles)
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    key_y=(max(ax.get_tightbbox(renderer).y1 for ax in (a,b,c,d))+3*fig.dpi/72)/(fig.get_figheight()*fig.dpi)
    fig.legend(handles=arranged,loc='lower center',bbox_to_anchor=(.51,key_y),ncol=6,frameon=False,
       handlelength=1.15,handletextpad=.28,columnspacing=.42,labelspacing=.20,borderaxespad=0,borderpad=0,fontsize=7.0)
    for ax in (a,b):
        ax.text(.5,-.18,'Change (pp)',transform=ax.transAxes,ha='center',va='top',fontsize=7.6)
    finish(fig,[a,b,c,d],['(a) Allocation','(b) Rules and selection','(c) Distribution','(d) Mean'],
           OUT,fontsize=8.1,pad_pt=2)
    with (DEST/'contrasts.csv').open('w',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(['variant',*DATASETS,'mean_pp'])
        for v in VARIANTS:writer.writerow([v,*delta[v],float(np.mean(delta[v]))])
    plt.close(fig)
    print(json.dumps({'cells':len(cells),'variants':len(VARIANTS),'minimum_pp':float(allvalues.min()),
      'maximum_pp':float(allvalues.max()),'outputs':str(OUT)+'.{pdf,png,svg}'},indent=2))
if __name__=='__main__':main()
