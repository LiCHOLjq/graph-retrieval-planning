"""Plot the independently supplied full-Prime replay results; no experiments run here.
Input records are copied verbatim from results/windows. Interval meaning:
10,000 paired query-bootstrap replicates, percentile 95% intervals; two-sided
10,000 sign-flip plus-one p-values with Holm adjustment over 12 contrasts.
"""
import csv,json,hashlib
import matplotlib.pyplot as plt
from make_figures import ROOT,STYLE,BLUE,ORANGE,INK,export

def read(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    names=['full_prime_validation_sweep.csv','full_prime_paired_tests.csv','full_prime_run.json']
    sweep=read(names[0]);paired=read(names[1]);run=json.loads((ROOT/names[2]).read_text())
    w=[float(r['weight']) for r in sweep];m=[float(r['mrr10']) for r in sweep];e=[float(r['edges']) for r in sweep]
    assert len(sweep)==6 and len(paired)==12 and run['test']==2801
    sel=max(range(len(sweep)),key=lambda i:float(sweep[i]['objective']))
    assert w[sel]==run['price']
    metrics=['rr10','ndcg10','hit10','recall10'];labels=['MRR@10','NDCG@10','Hit@10','Recall@10']
    rows={r['metric']:r for r in paired if r['baseline']=='two'};assert set(rows)==set(metrics)
    with plt.rc_context(STYLE):
        fig=plt.figure(figsize=(175/25.4,112/25.4))
        aq=fig.add_axes([.12,.59,.35,.29]);ae=fig.add_axes([.12,.17,.35,.26]);ac=fig.add_axes([.69,.37,.25,.44])
        for ax,values in [(aq,m),(ae,e)]:
            ax.plot(w,values,'o-',color=BLUE,lw=2,ms=4)
            ax.scatter([w[sel]],[values[sel]],s=90,marker='*',color=ORANGE,zorder=4)
            ax.spines[['top','right']].set_visible(False);ax.tick_params(width=2,length=4)
            ax.set_xlim(-.0015,.043);ax.set_xticks([0,.01,.02,.03,.04],['0','.01','.02','.03','.04'])
        aq.set_title('(A) Validation quality',loc='left',fontweight='bold',pad=10)
        aq.set_ylabel('MRR@10');aq.set_ylim(.1929,.1950);aq.set_yticks([.193,.194,.195])
        aq.annotate('Selected',xy=(w[sel],m[sel]),xytext=(-4,-18),textcoords='offset points',ha='right',fontsize=9,color=ORANGE)
        ae.set_title('(B) Validation workload',loc='left',fontweight='bold',pad=10)
        ae.set_ylabel('Mean expanded edges');ae.set_ylim(0,16);ae.set_yticks([0,5,10,15]);ae.set_xlabel(r'Edge penalty weight $\lambda_E$')
        for i,metric in enumerate(metrics):
            r=rows[metric];delta,lo,hi=[float(r[k]) for k in ('delta','lo','hi')]
            assert lo<=delta<=hi
            ac.errorbar(delta,i,xerr=[[delta-lo],[hi-delta]],fmt='o',color=BLUE,lw=2,capsize=4,capthick=2,ms=5)
        ac.axvline(0,color='#747E86',lw=2,ls='--',zorder=0)
        ac.set_ylim(3.5,-.5);ac.set_xlim(-.004,.006)
        ac.set_yticks(range(4),labels);ac.tick_params(axis='y',length=0,pad=5)
        ac.set_xticks([-.004,0,.006],['−0.004','0','0.006']);ac.tick_params(axis='x',width=2,length=4)
        ac.spines[['top','right','left']].set_visible(False)
        ac.set_title('(C) Four plans minus two\nHeld-out test',fontsize=10,fontweight='bold',pad=10)
        ac.set_xlabel('Paired metric difference',labelpad=8)
        fig.text(.565,.20,'95% paired bootstrap (n = 2,801)\nAll four Holm-adjusted p = 1.00',fontsize=9,color=INK,linespacing=1.45,va='top')
        fig.text(.12,.043,'Full STaRK-Prime corpus; BM25 replay. Tuning uses 1,179 validation queries.',fontsize=8.5,color=INK)
        export(fig,3,[175,112])
    report={'sources':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names},
            'selected_weight':w[sel],'selection':'maximum supplied validation objective, not selected from test',
            'confidence_intervals':'95% percentile paired query bootstrap, 10000 replicates',
            'hypothesis_tests':'two-sided paired sign flip, 10000 replicates, plus-one p, Holm across 12 contrasts',
            'plotted_contrasts':'four-plan selector minus two-plan selector, all 4 recorded metrics',
            'transformations':'none; float parsing for plotting only','experimental_pipeline':'prime_replay.py'}
    (ROOT/'figure3_provenance.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
