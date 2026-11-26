"""Rebuild vector figures from explicit geometry and actual reported CSV data.
Run python make_figures.py (both) or python recompute_figure2.py --plot (Figure 2).
Requires Python 3, Matplotlib and Pillow. Input CSVs are never modified.
"""
from pathlib import Path
import argparse,io,json,hashlib,shutil,platform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from PIL import Image,__version__ as pillow_version
from recompute_figure2 import derive,DOMAINS,POLICIES
ROOT=Path(__file__).resolve().parent
FIGDIR=ROOT.parent/'figures'
STYLE={'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'graph-retrieval-planning',
       'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8.5,'ytick.labelsize':9,
       'axes.linewidth':2,'savefig.facecolor':'white','figure.facecolor':'white'}
INK='#17324D';BLUE='#16699B';ORANGE='#AD5800'
COLORS=dict(zip(POLICIES,['#485463','#485463',ORANGE,BLUE,'#007F75','#77529B','#94623A']))
def export(fig,number,mm):
    FIGDIR.mkdir(exist_ok=True);stem=f'figure{number}_frontiers';outputs=[]
    for ext in ('pdf','svg','png'):
        p=ROOT/f'{stem}.{ext}';opts={'metadata':{'CreationDate':None,'ModDate':None}} if ext=='pdf' else ({'metadata':{'Date':None}} if ext=='svg' else {})
        fig.savefig(p,dpi=300,**opts);outputs.append(p)
    buf=io.BytesIO();fig.savefig(buf,format='png',dpi=600);buf.seek(0)
    with Image.open(buf) as im:im.convert('RGB').save(ROOT/f'{stem}.tiff',compression='tiff_lzw',dpi=(600,600))
    outputs.append(ROOT/f'{stem}.tiff')
    for p in outputs:shutil.copy2(p,FIGDIR/p.name)
    for ext in ('pdf','svg'):shutil.copy2(ROOT/f'{stem}.{ext}',FIGDIR/f'figure{number}.{ext}')
    if number==2:
        for ext in ('pdf','svg','png'):shutil.copy2(ROOT/f'{stem}.{ext}',ROOT/f'figure2_recomputed.{ext}')
    manifest={'figure':number,'size_mm':mm,'tiff_dpi':600,'tiff_mode':'RGB','vector_formats':['pdf','svg'],
              'svg_text':'editable; DejaVu Sans required','versions':{'python':platform.python_version(),'matplotlib':matplotlib.__version__,'pillow':pillow_version},
              'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs}}
    (ROOT/f'figure{number}_export.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');plt.close(fig)
def figure1():
    with plt.rc_context(STYLE):
        fig=plt.figure(figsize=(180/25.4,115/25.4));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,180),ylim=(0,115));ax.axis('off')
        def text(x,y,s,size=10,**kw):return ax.text(x,y,s,fontsize=size,color=INK,va='center',ha='center',**kw)
        def box(x,y,w,h,title,body='',fill='#EDF4F8',title_size=10.5,body_size=9.5):
            ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=2',fc=fill,ec=BLUE,lw=2))
            if body:
                text(x+w/2,y+h-6,title,title_size,fontweight='bold');text(x+w/2,y+(h-9)/2,body,body_size,linespacing=1.35)
            else:text(x+w/2,y+h/2,title,title_size,fontweight='bold',linespacing=1.3)
        def arrow(points,dashed=False):
            for a,b in zip(points[:-2],points[1:-1]):ax.plot([a[0],b[0]],[a[1],b[1]],color=INK,lw=2,ls='--' if dashed else '-')
            ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=11,color=INK,lw=2,linestyle='--' if dashed else '-',shrinkA=0,shrinkB=0))
        text(23,111,'(A) Shared probe',10.5,fontweight='bold');text(94,111,'(B) Plan selection',10.5,fontweight='bold');text(160,111,'(C) Execution',10.5,fontweight='bold')
        box(5,93,36,12,'Query +\nconstraints',title_size=10)
        box(5,57,36,27,'Probe cache',r'Ranking $V_q$'+'\n'+r'Linked seeds $\mathcal{E}_q$');arrow([(23,93),(23,84)])
        box(51,76,47,29,'Query features','Margin / entropy\nSeed ambiguity\nBranching / alignment')
        box(51,28,47,39,'Four candidates','VectorReuse\nBoundedRRF\nGraphFirstRerank\nAdaptiveExpand')
        box(108,57,31,27,'Score +\nfeasibility\n'+r'$\widehat{S}(p,q)$',title_size=10.5)
        box(148,57,27,27,'Execute\nselected\nplan '+r'$\widehat{p}$',title_size=10.5)
        box(108,26,67,20,'Top-K targets + context','Fuse / rerank / assemble',body_size=9.5)
        box(108,3,67,15,'Optional decision log','Features / plan / accounted cost',fill='#F2F3F5',body_size=9)
        arrow([(41,75),(46,75),(46,90),(51,90)]);arrow([(41,63),(46,63),(46,47),(51,47)])
        arrow([(98,90),(123,90),(123,84)]);arrow([(98,47),(123,47),(123,57)])
        arrow([(139,70.5),(148,70.5)]);arrow([(161.5,57),(161.5,46)]);arrow([(141.5,26),(141.5,18)],dashed=True)
        arrow([(23,57),(23,20),(102,20),(102,36),(108,36)],dashed=True);text(54,15,'Cached ranking reuse',9.5)
        export(fig,1,[180,115])
def figure2(points):
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(2,3,figsize=(170/25.4,158/25.4),sharey=True)
        fig.subplots_adjust(left=.185,right=.985,bottom=.12,top=.87,wspace=.24,hspace=.47)
        lookup={(p['dataset'],p['method']):p for p in points}
        for col,domain in enumerate(DOMAINS):
            for row in (0,1):
                ax=axes[row,col];ax.set_ylim(6.7,-.7);ax.set_yticks(range(7),POLICIES)
                ax.tick_params(axis='y',length=0,pad=6);ax.tick_params(axis='x',width=2,length=4)
                ax.spines[['top','right','left']].set_visible(False)
                for y,policy in enumerate(POLICIES):
                    p=lookup[domain,policy];val=float(p['delta_mrr_vs_vector'] if row==0 else p['edge_use_percent_of_rrf'])
                    ax.hlines(y,0,val,color=COLORS[policy],lw=2)
                    ax.scatter([val],[y],s=30,marker='D' if policy=='GVPlanner' else 'o',color=COLORS[policy],edgecolors='white',linewidths=.6,zorder=3)
                    label=f'{val:+.4f}' if row==0 else (f'{val:.1f}%' if val>=1 else f'{val:.2f}%')
                    if row==0:dx,ha=(3,'left') if val<0 else (-3,'right')
                    else:dx,ha=(3,'left') if val<72 else (-3,'right')
                    ax.annotate(label,(val,y),xytext=(dx,6),textcoords='offset points',fontsize=8.5,ha=ha,va='bottom',color='#17212B')
                if row==0:
                    ax.set_xlim(-.081,.081);ax.set_xticks([-.06,0,.06],['−0.06','0','+0.06']);ax.axvline(0,color='#7B8790',lw=2,zorder=0)
                    ax.set_xlabel('MRR difference',labelpad=5);n={'MAG':117,'Amazon':149,'Prime':223}[domain]
                    ax.set_title(f'({chr(65+col)}) {domain}\n{n} test queries',fontweight='bold',pad=9)
                else:
                    ax.set_xlim(-4,104);ax.set_xticks([0,50,100],['0','50','100']);ax.set_xlabel('Edges / fixed RRF (%)',labelpad=5)
            axes[1,col].set_title(f'({chr(68+col)}) {domain}',fontweight='bold',pad=9)
        fig.text(.185,.973,'Retrieval quality relative to vector reuse',fontsize=10.5,fontweight='bold',color=INK)
        fig.text(.185,.477,'Graph workload relative to fixed RRF',fontsize=10.5,fontweight='bold',color=INK)
        fig.text(.185,.036,'Reported operating points from Tables 1 and 5; no weight sweep.',fontsize=8.5,color=INK)
        fig.text(.185,.011,'Same scales across domains. Graph edges are not end-to-end latency.',fontsize=8.5,color=INK)
        export(fig,2,[170,158])
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--only',choices=['1','2']);args=parser.parse_args()
    if args.only!='2':figure1()
    if args.only!='1':figure2(derive()[0])
