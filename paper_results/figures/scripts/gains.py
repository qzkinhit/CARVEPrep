"""Figure 4: per-table gains, cross-table distributions and TEP results."""
from pathlib import Path
import sys,csv,json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from paper_layout import finish
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
from build_paper_tables import load,ORDER,TABULAR,SEQUENTIAL,PRETTY
RED='#D62728';BLUE='#1F77B4';GREEN='#59A14F';GRAY='#9A9A9A'

def main():
    cells,_=load(ROOT/'results_raw/main_comparison',ROOT.parent/'results_and_logs/paper/f2_merged.csv')
    frames={a:[cells[(d,a)] for d in TABULAR] for a in ORDER if a!='clean'}
    means={a:{f:statistics.mean(float(r[f]) for r in rows) for f in ['test_acc','cells_changed']} for a,rows in frames.items()}
    gain=[100*(float(cells[(d,'carveprep')]['test_acc'])-float(cells[(d,'nofix')]['test_acc'])) for d in TABULAR]
    riskrows=[r for (d,a),r in cells.items() if d=='adult' and a in ORDER and a!='clean' and float(r['cells_changed'])>0]
    tep={a:[100*(float(cells[(d,a)]['test_acc'])-float(cells[(d,'nofix')]['test_acc'])) for d in SEQUENTIAL] for a in ['carveprep','rho_loss']}
    plt.rcdefaults()
    plt.rcParams['hatch.linewidth']=0.5
    plt.rcParams.update({'font.size':9,
        'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':9,
        'axes.linewidth':1.05,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
        'pdf.fonttype':42,'svg.fonttype':'none'})
    # Physical order is (a) tabular, (b) TEP, (c) box, (d) mean.
    W,H=6.3,2.3
    fig=plt.figure(figsize=(W,H))
    side=1.13
    box=lambda x:fig.add_axes([x/W,.62/H,side/W,side/H])
    axes=[box(.57),box(3.27),box(4.44),box(1.88)]
    for ax in axes:ax.grid(alpha=.20,lw=.45);ax.set_axisbelow(True)
    ax=axes[0];y=np.arange(6);ax.hlines(y,0,gain,color=RED,lw=2.1);ax.scatter(gain,y,color=RED,marker='*',s=77,zorder=3)
    ax.set_yticks(y);ax.set_yticklabels(['Adult','Beers','Breast C.','Flights','Hosp.','Tax']);ax.invert_yaxis();ax.margins(y=.075)
    ax.set_xlim(-.8,24);ax.set_xticks([0,10,20]);ax.set_xlabel('Gain vs NoFix (pp)')
    for yi,gi in enumerate(gain):ax.annotate(f'{gi:.1f}'.replace('-','\u2212'),(gi,yi),xytext=(-6 if gi>20 else 6,0),textcoords='offset points',fontsize=7.5,va='center',ha='right' if gi>20 else 'left',bbox={'facecolor':'white','edgecolor':'none','alpha':.85,'pad':.1})
    top=sorted(means,key=lambda a:-means[a]['test_acc'])[:8]
    gains={a:[100*(float(cells[(d,a)]['test_acc'])-float(cells[(d,'nofix')]['test_acc'])) for d in TABULAR] for a in top}
    colors=[RED if a=='carveprep' else BLUE if a=='jellyfish' else '#222222' if a=='nofix' else GRAY for a in top]
    labels={'structural_only':'Struct. only','carveprep':'CARVEPrep','jellyfish':'Jellyfish','picket':'Picket','repairall':'RepairAll','nofix':'NoFix','activeclean':'ActiveClean','prior_align':'PriorAlign'}
    ax=axes[1];pos=np.arange(len(top))
    boxes=ax.boxplot([gains[a] for a in top],vert=False,positions=pos,widths=.58,patch_artist=True,whis=(0,100),showfliers=False,
        medianprops={'color':'#222222','lw':1.8},whiskerprops={'color':'#777777','lw':1.5},capprops={'color':'#777777','lw':1.5})
    for patch,color in zip(boxes['boxes'],colors):patch.set_facecolor(color);patch.set_alpha(.28);patch.set_linewidth(1.0)
    for yi,(a,color) in enumerate(zip(top,colors)):
        ax.scatter(gains[a],yi+np.linspace(-.15,.15,6),color=color,s=22,edgecolor='white',lw=.2,zorder=3)
    ax.set_xlim(-21,34);ax.set_xticks([-15,0,15,30]);ax.set_ylim(len(top)-.5,-.5)
    ax.set_yticks(pos);ax.tick_params(axis='y',labelleft=False,labelright=False)
    ax.axvline(0,color='#333333',ls='--',lw=.75);ax.set_xlabel('Gain vs NoFix (pp)')
    ax=axes[2];ax.sharey(axes[1]);mean_gains=[statistics.mean(gains[a]) for a in top]
    bars=ax.barh(pos,mean_gains,color=colors,height=.64,zorder=3,edgecolor='#333333',linewidth=.35)
    for patch,a in zip(bars,top):
        patch.set_hatch('///' if a=='carveprep' else '\\\\' if a=='jellyfish' else '..')
    ax.set_yticks(pos);ax.set_yticklabels([labels.get(a,PRETTY[a]) for a in top],fontsize=7.4)
    ax.tick_params(axis='y',labelleft=False,labelright=True,pad=1.)
    for yi,(v,color) in enumerate(zip(mean_gains,colors)):
        ax.annotate(f'{v:+.2f}'.replace('-','\u2212'),(v if v>3 else max(v,0),yi),xytext=(-3 if v>3 else 3,0),textcoords='offset points',
                    ha='right' if v>3 else 'left',va='center',fontsize=7.8,color='white' if v>3 else '#222222',
                    bbox=None)
    assert min(x for xs in gains.values() for x in xs)>=-21 and max(x for xs in gains.values() for x in xs)<=34
    assert min(mean_gains)>=-.8 and max(mean_gains)<=8.6
    ax.set_xlim(-.8,8.6);ax.set_xticks([0,4,8]);ax.axvline(0,color='#333333',ls='--',lw=.75);ax.set_xlabel('Mean gain (pp)')
    ax=axes[3];y=np.arange(6)
    ax.barh(y-.17,tep['carveprep'],height=.31,color=RED,hatch='///',edgecolor='#333333',linewidth=.35,zorder=3)
    ax.barh(y+.17,tep['rho_loss'],height=.31,color=GREEN,hatch='\\\\',edgecolor='#333333',linewidth=.35,zorder=3)
    ax.set_yticks(y);ax.set_yticklabels(['F01','F04','F05','F07','F12','F14']);ax.tick_params(axis='y',labelleft=False,labelright=True,pad=1.);ax.invert_yaxis()
    ax.set_xlim(0,12);ax.set_xticks([0,6,12]);ax.set_xlabel('Gain vs NoFix (pp)')
    handles=[Patch(facecolor=RED,hatch='///',edgecolor='#333333',label='CARVEPrep'),
             Patch(facecolor=BLUE,hatch='\\\\',edgecolor='#333333',label='Jellyfish'),
             Patch(facecolor=GREEN,hatch='\\\\',edgecolor='#333333',label='RHO-LOSS'),
             Patch(facecolor=GRAY,hatch='..',edgecolor='#333333',label='Other methods')]
    legend_gap_pt=3.
    legend_y=axes[0].get_position().y1+(legend_gap_pt/72)/H
    legend=fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,legend_y),ncol=4,
                      frameon=False,columnspacing=.9,handlelength=1.2,handletextpad=.35,
                      borderaxespad=0,borderpad=0,fontsize=8.5)
    ordered=[axes[0],axes[3],axes[1],axes[2]]
    output=ROOT.parent/'results_and_logs/paper'
    layout=finish(fig,ordered,['(a) Tabular gain','(b) TEP gain','(c) Distribution','(d) Mean gain'],
                  output/'gains',fontsize=8.5,pad_pt=2.)
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    lb=legend.get_window_extent(renderer)
    layout.update({'panel_order':['tabular','TEP','box','mean'],
                   'legend_gap_pt':float((lb.y0-axes[0].get_window_extent(renderer).y1)/fig.dpi*72),
                   'box_mean_gap_in':float((axes[2].get_position().x0-axes[1].get_position().x1)*W),
                   'font_family':list(plt.rcParams['font.family']),
                   'shared_method_labels':'right side of mean panel only',
                   'box_xlim':list(axes[1].get_xlim()),'mean_xlim':list(axes[2].get_xlim())})
    assert 0 <= layout['box_mean_gap_in'] <= .08
    assert abs(layout['legend_gap_pt']-3.) < 1e-6
    # Check the label positions and plot bounds.
    tep_labels=[t.get_window_extent(renderer) for t in axes[3].get_yticklabels() if t.get_visible()]
    assert max(b.x1 for b in tep_labels) < axes[1].get_window_extent(renderer).x0
    method_labels=[t.get_window_extent(renderer) for t in axes[2].get_yticklabels() if t.get_visible()]
    assert max(b.x1 for b in method_labels) <= W*fig.dpi
    assert min(gain)>=axes[0].get_xlim()[0] and max(gain)<=axes[0].get_xlim()[1]
    assert min(v for values in tep.values() for v in values)>=axes[3].get_xlim()[0]
    assert max(v for values in tep.values() for v in values)<=axes[3].get_xlim()[1]
    layout['tep_labels_to_box_gap_pt']=float((axes[1].get_window_extent(renderer).x0-max(b.x1 for b in tep_labels))/fig.dpi*72)
    layout['all_values_within_axes']=True
    layout['negative_distribution_values']=sum(v<0 for values in gains.values() for v in values)
    values = dict(tabular=gain, tep=tep, per_method=gains, means=dict(zip(top,mean_gains)))
    (output/'gains.json').write_text(json.dumps(values, indent=2)+'\n')
    print('Figure 4:',len(means),'non-oracle methods;',len(top),'leading methods plotted; mean gain',statistics.mean(gain))
if __name__=='__main__':main()
