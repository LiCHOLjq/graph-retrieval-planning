"""Derive Figure 2 from Tables 1 and 5; this is not an experiment runner.
Python standard library only for data; --plot adds Matplotlib/Pillow exports.
All 21 selected policy-domain records are retained; no sweep or CI is inferred.
"""
from pathlib import Path
from decimal import Decimal as D
import csv, json, hashlib, argparse
ROOT=Path(__file__).resolve().parent
DOMAINS=('MAG','Amazon','Prime')
POLICIES=('VectorRAG','Fixed RRF','Threshold','GVPlanner','Budgeted','Force G','Force A')
def read_csv(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(name,rows):
    with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def derive():
    t1={(r['dataset'],r['method']):r for r in read_csv('table1_main_results.csv')}
    t5={(r['dataset'],r['method']):r for r in read_csv('table5_finite_plans.csv')}
    assert len(t1)==18 and len(t5)==15
    points,bounds,ratios=[],[],[]
    for domain in DOMAINS:
        vec,rrf=t1[domain,'VectorRAG'],t1[domain,'RRFHybrid'];ref=D(rrf['expanded_edges'])
        assert ref>0
        for policy in POLICIES:
            if policy in ('VectorRAG','Fixed RRF'):
                row=vec if policy=='VectorRAG' else rrf;source='table1_main_results.csv'
            else:row=t5[domain,policy];source='table5_finite_plans.csv'
            if policy in ('Threshold','GVPlanner'):
                name='GVPlanner-Threshold' if policy=='Threshold' else policy
                for metric in ('mrr','ndcg_at10','expanded_edges'):
                    assert row[metric]==t1[domain,name][metric],(domain,policy,metric)
            e,mrr=D(row['expanded_edges']),D(row['mrr'])
            points.append(dict(dataset=domain,method=policy,source_csv=source,source_method=row['method'],
                               mrr=str(mrr),vector_mrr=vec['mrr'],delta_mrr_vs_vector=f'{mrr-D(vec["mrr"]):.4f}',
                               expanded_edges=str(e),fixed_rrf_edges=str(ref),edge_use_percent_of_rrf=f'{100*e/ref:.8f}'))
            bounds.append(float(100*D('.005')*(ref+e)/(ref*(ref-D('.005')))))
        for policy in ('GVPlanner','GVPlanner-Threshold'):
            ratios.append(dict(dataset=domain,method=policy,rrf_edges_over_method_edges=str(ref/D(t1[domain,policy]['expanded_edges']))))
    write_csv('figure2_coordinates.csv',points);write_csv('edge_reduction_factors.csv',ratios)
    report=dict(assumption='nearest rounding: MRR to 4 decimals; mean edges to 2 decimals',
                max_absolute_mrr_delta_rounding_error=.0001,max_edge_use_rounding_error_percentage_points=max(bounds),
                interpretation='Display-rounding bounds only; not confidence intervals or uncertainty estimates.',
                raw_query_logs_available=False,comparison='Seven reported policies; not a validation-weight sweep.',
                sources={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('table1_main_results.csv','table5_finite_plans.csv')})
    (ROOT/'figure2_rounding_bounds.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return points,report
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plot',action='store_true')
    args=parser.parse_args();points,report=derive()
    if args.plot:
        from make_figures import figure2
        figure2(points)
    print(json.dumps({'rows':len(points),**report},indent=2))
