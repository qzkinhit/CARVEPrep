"""Physical layout helpers for the manuscript's compact four-panel figures."""
from pathlib import Path
import matplotlib.transforms as transforms

def finish(fig,axes,titles,out,*,fontsize=8.6,pad_pt=2.0):
    """Align panel titles 2 pt below the lowest axis decoration, crop spare vertical canvas."""
    fig.canvas.draw();r=fig.canvas.get_renderer();dpi=fig.dpi
    bottom=min(ax.get_tightbbox(r).y0 for ax in axes)
    y=(bottom-pad_pt*dpi/72)/(fig.get_figheight()*dpi)
    title_art=[]
    for ax,title in zip(axes,titles):
        pos=ax.get_position();title_art.append(fig.text((pos.x0+pos.x1)/2,y,title,ha='center',va='top',fontsize=fontsize))
    fig.canvas.draw();r=fig.canvas.get_renderer();bb=fig.get_tightbbox(r)
    crop=transforms.Bbox.from_extents(0,bb.y0-.022,fig.get_figwidth(),bb.y1+.022)
    # Fix the horizontal extent for scaling in LaTeX.
    if bb.x0 < -.04 or bb.x1 > fig.get_figwidth()+.04:
        raise ValueError(f'Artist outside fixed figure width: {bb.bounds}')
    for ext in ('pdf','png','svg'):fig.savefig(Path(out).with_suffix('.'+ext),dpi=450,bbox_inches=crop,pad_inches=0)
    record={'canvas_width_in':fig.get_figwidth(),'export_height_in':crop.height,
            'panel_widths_in':[ax.get_position().width*fig.get_figwidth() for ax in axes],
            'title_y_px':[t.get_window_extent(r).y1 for t in title_art],
            'nearest_title_gap_pt':pad_pt,'titles_below_axes':True}
    return record
