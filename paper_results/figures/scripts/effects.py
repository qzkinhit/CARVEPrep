"""Figure 3: error-rate response and preparation effects across eight panels."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.transforms as transforms
import numpy as np
import pandas as pd
from error_rate import CONSUMERS,DATASETS,RHOS,SHORT,load_grid

ROOT=Path(__file__).resolve().parents[2];SUM=ROOT.parent/'results_and_logs/paper'
TABLES=list(DATASETS);W,H=6.3,3.42
RED='#D62728';BLUE='#4E79A7';ORANGE='#F28E2B';GREEN='#59A14F';GRAY='#888888';DARK='#303030';PURPLE='#B279A2'
FS=8.7;TICK=8.0;LEGEND=8.1

def box(fig,x,y,w,h,**kw):return fig.add_axes([x/W,y/H,w/W,h/H],**kw)
def frame(ax,axis='y'):
    for s in ax.spines.values():s.set_visible(True);s.set_linewidth(.8)
    ax.tick_params(direction='in',top=True,right=True,labelsize=TICK,length=2.4,pad=1.8)
    ax.grid(axis=axis,alpha=.20,lw=.4);ax.set_axisbelow(True)
def key(fig,handles,x,y,cols=2,size=LEGEND,upper=False):
    return fig.legend(handles=handles,loc='upper center' if upper else 'lower center',bbox_to_anchor=(x/W,y/H),ncol=cols,
      frameon=False,fontsize=size,handlelength=1.0,handletextpad=.27,columnspacing=.5,
      labelspacing=.12,borderaxespad=0,borderpad=0)
def title_row(fig,axes,titles):
    fig.canvas.draw();r=fig.canvas.get_renderer();bottom=min(a.get_tightbbox(r).y0 for a in axes)
    y=(bottom-2*fig.dpi/72)/(H*fig.dpi);artists=[]
    for a,t in zip(axes,titles):
        p=a.get_position();artists.append(fig.text((p.x0+p.x1)/2,y,t,ha='center',va='top',fontsize=FS))
    return artists

def main():
    plt.rcdefaults();plt.rcParams.update({'font.size':FS,'axes.labelsize':FS,'xtick.labelsize':TICK,
      'ytick.labelsize':TICK,'axes.linewidth':.8,'pdf.fonttype':42,'svg.fonttype':'none','hatch.linewidth':.45})
    paired=load_grid(ROOT/'results_raw/error_rate/validated/f1','all');mix=paired[paired.error_type=='mixture']
    means=mix.groupby(['consumer','strategy','rho'],as_index=False).gain_nofix_pp.mean()
    fig=plt.figure(figsize=(W,H),facecolor='white');science={};legends=[]
    y=2.07;side=1.0;xs=[.40,1.75,3.34,4.69];pw=1.18
    top=[box(fig,x,y,pw,side) for x in xs]
    styles=[('carveprep','CARVEPrep',RED,'*'),('prior_only','Prior',BLUE,'^'),('structural_only','Struct.',ORANGE,'D'),('clean','Clean',GREEN,'s')]
    for ax,consumer in zip(top[:2],CONSUMERS):
        ax.axhline(0,color=DARK,ls=(0,(3,2)),lw=1.2)
        for strategy,label,color,marker in styles:
            vals=means[(means.consumer==consumer)&(means.strategy==strategy)].set_index('rho').loc[RHOS,'gain_nofix_pp'].to_numpy()
            ax.plot(RHOS,vals,color=color,marker=marker,ms=6.5 if strategy=='carveprep' else 4.7,
              ls='--' if strategy=='clean' else '-',lw=2.1 if strategy=='carveprep' else 1.6,mec='white',mew=.25)
            science[f'{consumer}/{strategy}']=vals.tolist()
        ax.set_ylim(-12,47);ax.set_yticks([0,20,40]);ax.set_xticks([0,.1,.2,.3,.4,.5]);ax.set_xticklabels(['0','.1','.2','.3','.4','.5'],fontsize=7.5)
        ax.set_xlabel(r'Error rate $\rho$',labelpad=1.5);frame(ax)
    top[0].set_ylabel('Gain (pp)',labelpad=1);top[1].tick_params(labelleft=False)
    handles=[Line2D([],[],color=c,marker=m,ms=5.5,lw=2.1 if l=='CARVEPrep' else 1.6,label=l) for _,l,c,m in styles]
    handles.append(Line2D([],[],color=DARK,lw=1.2,ls='--',label='NoFix'))
    # Align the method legend with the heatmap color key.
    legends.append(key(fig,handles,1.66,3.07+3/72,5,size=7.2))
    ft=mix[mix.consumer=='train_set'].pivot(index=['dataset','rho'],columns='strategy',values='test_acc')
    maps=[100*(ft.carveprep-ft[b]).unstack('rho').loc[TABLES,RHOS] for b in ['nofix','prior_only']]
    limit=max(float(np.abs(m.to_numpy()).max()) for m in maps);norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    for k,(ax,g) in enumerate(zip(top[2:4],maps)):
        img=ax.imshow(g.to_numpy(),cmap='RdBu_r',norm=norm,aspect='auto');science['heat_'+str(k)]=g.to_numpy().tolist()
        for iy,row in enumerate(g.to_numpy()):
            for ix,v in enumerate(row):
                if abs(v)>=20:ax.text(ix,iy,f'{int(np.sign(v)*np.floor(round(abs(v),6)+.5))}',ha='center',va='center',fontsize=7.2,color='white' if abs(v)>.55*limit else DARK)
        ax.set_xticks(range(6));ax.set_xticklabels(['0','.1','.2','.3','.4','.5'],fontsize=7.5);ax.set_yticks(range(6));ax.set_yticklabels(SHORT if k==0 else [])
        ax.set_xlabel(r'Error rate $\rho$',labelpad=1.5)
        ax.set_xticks(np.arange(-.5,6),minor=True);ax.set_yticks(np.arange(-.5,6),minor=True)
        ax.grid(which='minor',color='white',lw=.45);ax.tick_params(which='both',length=0,pad=1.7)
        for sp in ax.spines.values():sp.set_visible(True);sp.set_linewidth(.8)
    # Place the color scale above the heatmaps.
    cax=box(fig,3.40,3.07+3/72,2.39,.055);cb=fig.colorbar(img,cax=cax,orientation='horizontal',ticks=[-60,0,60]);cb.ax.tick_params(labelsize=7.0,length=1.2,pad=.6)
    cb.ax.xaxis.set_ticks_position('top');cb.outline.set_linewidth(.6);fig.text(5.85/W,3.16/H,'pp',fontsize=7.2,va='center')
    title_top=title_row(fig,top,['(a) Post-training','(b) ICL transfer','(c) vs NoFix','(d) vs PriorOnly'])

    by=.31;low=[box(fig,x,by,pw,1.0) for x in xs];legend_top=by+1.0+3/72;pos=np.arange(6)
    rho05=mix[(mix.rho==.5)&(mix.strategy=='carveprep')].pivot(index='dataset',columns='consumer',values='gain_nofix_pp').loc[TABLES]
    ax=low[0]
    for off,consumer,c,hat in [(-.17,'train_set',RED,'///'),(.17,'support_set',GRAY,'\\\\')]:
        vals=rho05[consumer].to_numpy();ax.barh(pos+off,vals,height=.32,color=c,edgecolor=DARK,lw=.3,hatch=hat);science['rho05/'+consumer]=vals.tolist()
    ax.set_yticks(pos);ax.set_yticklabels(SHORT);ax.set_ylim(5.55,-.55);ax.set_xlim(0,66);ax.set_xticks([0,30,60]);ax.set_xlabel('Gain (pp)',labelpad=1.5);frame(ax,'x')
    legends.append(key(fig,[Patch(facecolor=RED,hatch='///',edgecolor=DARK,label='FT'),Patch(facecolor=GRAY,hatch='\\\\',edgecolor=DARK,label='ICL')],.99,legend_top,2,size=7.5))
    sel=pd.read_csv(SUM/'e1_selected.csv');sel=sel[(sel.method=='carveprep')&(sel.tag=='full')&(sel.consumer=='train_set')]
    rows=[];xpos=[];groups=[];x=0.
    for regime,label,rhos in [('feature_mixture','Feat.',[.2,.4,.6]),('mixture','Mix.',[.2,.4]),('label_noise','Lab.',[.2,.4])]:
        first=x
        for rho in rhos:
            g=sel[(sel.error_type==regime)&np.isclose(sel.rho,rho)];assert g.dataset.nunique()==6
            rows.append([100*float(g[c].sum()/g.n_rows.sum()) for c in ['n_repaired','n_downweighted','n_deleted']]);xpos.append(x);x+=1
        groups.append((label,(first+x-1)/2));x+=.45
    values=np.array(rows);science['adopted_action_composition']=rows;ax=low[1];bottom=np.zeros(len(rows));action_handles=[]
    for k,c,hat,name in [(0,GREEN,'///','Repair'),(1,PURPLE,'...','Weight'),(2,RED,'\\\\','Delete')]:
        ax.bar(xpos,values[:,k],bottom=bottom,width=.74,color=c,hatch=hat,edgecolor=DARK,lw=.3);bottom+=values[:,k]
        action_handles.append(Patch(facecolor=c,hatch=hat,edgecolor=DARK,label=name))
    ax.set_ylim(0,35);ax.set_yticks([0,10,20,30]);ax.set_ylabel('')
    ax.text(.04,.98,'Acted (%)',transform=ax.transAxes,ha='left',va='top',fontsize=7.7)
    ax.set_xticks(xpos);ax.set_xticklabels(['.2','.4','.6','.2','.4','.2','.4'],fontsize=7.1)
    for lab,centre in groups:ax.text(centre,-.18,lab,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=7.4)
    frame(ax);ax.tick_params(axis='x',length=0)
    legends.append(key(fig,action_handles,2.34,legend_top,3,size=7.5))
    arms=pd.read_csv(SUM/'fourarm.csv');ax=low[2]
    arms=arms[arms.family.isin(['main','tep'])]
    science['four_arms']={r.dataset:[100*r.gain_data,100*r.gain_model,100*r.interaction] for r in arms.itertuples()}
    lim=max(100*arms.gain_data.max(),100*arms.gain_model.max())+2.5
    ax.plot([-2,lim],[-2,lim],color=DARK,ls=(0,(3,2)),lw=1.0,zorder=1)
    ax.axhline(0,color=DARK,lw=.7,zorder=1)
    for r in arms.itertuples():
        x,yv=100*r.gain_data,100*r.gain_model
        marker='o' if r.family=='main' else '^'
        over=r.interaction>0
        ax.plot(x,yv,marker=marker,ms=6.6 if over else 5.6,ls='none',zorder=5 if over else 4,
          color=RED if over else GRAY,mfc=RED if over else 'white',mec='white' if over else GRAY,mew=.8 if over else 1.1)
    for name,dx,dy,ha in (('Fl',-1.0,1.3,'right'),('Ho',1.2,.1,'left'),('Tax',1.25,.35,'left'),('Be',1.2,-.35,'left')):
        row=arms[arms.dataset.eq({'Fl':'flights','Ho':'hospitals','Tax':'tax','Be':'beers'}[name])].iloc[0]
        ax.annotate(name,(100*row.gain_data+dx,100*row.gain_model+dy),fontsize=7.2,color=DARK,ha=ha,va='center')
    ax.set_xlim(-2,lim);ax.set_ylim(-2,lim*.62)
    ax.set_xticks([0,10,20]);ax.set_yticks([0,5,10])
    ax.set_xlabel('Data gain (pp)',labelpad=1.5);ax.set_ylabel('Model gain (pp)',labelpad=1.5);frame(ax,'both')
    legends.append(key(fig,[Line2D([],[],ls='none',marker='o',ms=5.6,color=GRAY,mfc='white',mec=GRAY,mew=1.1,label='Table'),
      Line2D([],[],ls='none',marker='^',ms=5.6,color=GRAY,mfc='white',mec=GRAY,mew=1.1,label='TEP'),
      Line2D([],[],ls='none',marker='o',ms=6.2,color=RED,mec='white',mew=.8,label=r'$\Delta>0$')],3.93,legend_top,3,size=7.5))
    loop=pd.read_csv(SUM/'e3_loop.csv');loop=loop[loop.tag=='union'].set_index('dataset');ax=low[3]
    first=np.array([float(loop.loc[t,'auc_prior_round0']) for t in TABLES]);last=np.array([float(loop.loc[t,'auc_prior_last']) for t in TABLES])
    science['prior_auc_first']=first.tolist();science['prior_auc_last']=last.tolist()
    for yi,a,b in zip(pos,first,last):
        ax.annotate('',xy=(b,yi),xytext=(a,yi),arrowprops={'arrowstyle':'-|>','color':RED,'lw':1.9,'shrinkA':4.0,'shrinkB':4.0,'mutation_scale':10.5})
    ax.scatter(first,pos,s=38,facecolor='white',edgecolor=GRAY,lw=1.15,zorder=4);ax.scatter(last,pos,s=42,color=RED,edgecolor='white',lw=.3,zorder=5)
    ax.set_ylim(5.55,-.55);ax.set_yticks(pos);ax.set_yticklabels(SHORT);ax.tick_params(labelleft=False,labelright=True);ax.set_xlim(.5,1);ax.set_xticks([.5,.75,1]);ax.set_xticklabels(['.5','.75','1']);ax.set_xlabel('Prior AUC',labelpad=1.5);frame(ax,'x')
    legends.append(key(fig,[Line2D([],[],ls='none',marker='o',color=RED,ms=6.1,label='Last'),Line2D([],[],ls='none',marker='o',mfc='white',mec=GRAY,color=GRAY,ms=6.1,label='First')],5.28,legend_top,2,size=7.5))
    fig.canvas.draw();rr=fig.canvas.get_renderer()
    upper_caption_bottom=min(t.get_window_extent(rr).y0 for t in title_top)
    lower_legend_top=max(k.get_window_extent(rr).y1 for k in legends[1:])
    shift=(upper_caption_bottom-lower_legend_top-4*fig.dpi/72)/fig.dpi
    for ax in low:
        bb=ax.get_position();ax.set_position([bb.x0,bb.y0+shift/H,bb.width,bb.height])
    for leg in legends[1:]:
        anchor=leg.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        leg.set_bbox_to_anchor((anchor.x0,anchor.y0+shift/H),transform=fig.transFigure)
    title_low=title_row(fig,low,[r'(e) $\rho=0.5$','(f) Adopted actions','(g) Data and model gains','(h) Feedback'])
    fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.get_tightbbox(renderer)
    assert bounds.x0>=-.03 and bounds.x1<=W+.03,bounds.bounds
    # Check the spacing between row titles and legends.
    top_title_bottom=min(t.get_window_extent(renderer).y0 for t in title_top)
    lower_key_top=max(k.get_window_extent(renderer).y1 for k in legends[1:])
    assert top_title_bottom-lower_key_top>2*fig.dpi/72,(top_title_bottom,lower_key_top)
    crop=transforms.Bbox.from_extents(0,bounds.y0-.02,W,bounds.y1+.02)
    for ext in ['pdf','png','svg']:fig.savefig(SUM/('effects.'+ext),dpi=450,bbox_inches=crop,pad_inches=0)
    (SUM/'effects.json').write_text(json.dumps(science,indent=2)+'\n')
if __name__=='__main__':main()
