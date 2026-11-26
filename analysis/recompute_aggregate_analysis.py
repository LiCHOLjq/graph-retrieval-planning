"""Recompute descriptive contrasts from printed aggregates, not experiment runs.

Python 3, standard library only. No bootstrap, imputation, synthetic queries,
parameter fitting, or external service is used. Run from any directory.
"""
from pathlib import Path
from decimal import Decimal as D
import csv
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (ROOT / name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


main = read('table1_main_results.csv')
contrasts, costs = [], []
for domain in ['MAG', 'Amazon', 'Prime']:
    records = {r['method']: r for r in main if r['dataset'] == domain}
    finite = records['GVPlanner']
    for reference in ['VectorRAG', 'GVPlanner-Threshold', 'RRFHybrid']:
        baseline = records[reference]
        row = dict(dataset=domain, method='GVPlanner', reference=reference)
        for metric in ['hit_at10', 'mrr', 'ndcg_at10', 'latency_ms', 'expanded_edges']:
            row['delta_' + metric] = str(D(finite[metric]) - D(baseline[metric]))
        contrasts.append(row)
    for method in ['GVPlanner-Threshold', 'GVPlanner']:
        for reference in ['VectorRAG', 'RRFHybrid']:
            r, b = records[method], records[reference]
            costs.append(dict(dataset=domain, method=method, reference=reference,
                latency_delta_ms=str(D(r['latency_ms'])-D(b['latency_ms'])),
                latency_ratio=str(D(r['latency_ms'])/D(b['latency_ms'])),
                latency_saving_percent=str(100*(1-D(r['latency_ms'])/D(b['latency_ms']))),
                edge_delta=str(D(r['expanded_edges'])-D(b['expanded_edges'])),
                edge_saving_percent=(str(100*(1-D(r['expanded_edges'])/D(b['expanded_edges'])))
                    if D(b['expanded_edges']) else 'undefined: zero-edge reference')))
write('within_domain_contrasts.csv', contrasts)
write('latency_edge_contrasts.csv', costs)

frequencies = []
for r in read('table5_finite_plans.csv'):
    counts = {code: int(n) for n, code in re.findall(r'(\d+)([VRGA])', r['plan_counts'])}
    n = sum(counts.values())
    assert n == {'MAG': 117, 'Amazon': 149, 'Prime': 223}[r['dataset']]
    row = dict(dataset=r['dataset'], method=r['method'], test_queries=n)
    for code in 'VRGA':
        row[code + '_count'] = counts.get(code, 0)
        row[code + '_fraction'] = str(D(counts.get(code, 0))/D(n))
    frequencies.append(row)
write('plan_frequencies.csv', frequencies)

gaps = []
for r in read('table2_backbones.csv'):
    # Column names are explicit to keep the analysis tied to its input schema.
    gaps.append(dict(dataset=r['dataset'], backbone=r['backbone'],
        planner_minus_base_mrr=str(D(r['planner_mrr'])-D(r['base_mrr'])),
        planner_minus_fixed_mrr=str(D(r['planner_mrr'])-D(r['fixed_mrr'])),
        planner_minus_base_ndcg=str(D(r['planner_ndcg_at10'])-D(r['base_ndcg_at10']))))
write('backbone_gaps.csv', gaps)

report = {'analysis_type': 'deterministic arithmetic on rounded historical aggregate tables',
          'new_retrieval_runs': False, 'confidence_intervals': None,
          'input_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
              for name in ['table1_main_results.csv', 'table2_backbones.csv', 'table5_finite_plans.csv']},
          'output_rows': {'within_domain_contrasts.csv': len(contrasts),
                          'latency_edge_contrasts.csv': len(costs),
                          'plan_frequencies.csv': len(frequencies), 'backbone_gaps.csv': len(gaps)},
          'all_plan_sums_match_reported_test_counts': True}
(ROOT/'aggregate_analysis_checks.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
print(json.dumps(report['output_rows']))
