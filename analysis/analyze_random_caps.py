"""Exact expected answer survival for uniform caps using official STaRK qrels.

This is an analytic selection-bias diagnostic, NOT retrieval performance.
python analyze_random_caps.py --input-dir PATH
python analyze_random_caps.py --download --input-dir downloaded_labels
Input URLs and pinned SHA256 values are in official_query_sources.json.
Python 3 standard library only. No learned policy or experiment output is used.
"""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import math
import urllib.request

ROOT = Path(__file__).resolve().parent


def survival(n, m, k):
    # C(N-m,k)/C(N,k) = product_j=0..m-1 (N-k-j)/(N-j).
    if not 0 <= m <= n or not 0 <= k <= n:
        raise ValueError('invalid finite-population sizes')
    if m == 0 or k == 0:
        return 0.0
    if k > n-m:
        return 1.0
    return -math.expm1(math.fsum(math.log1p(-k/(n-j)) for j in range(m)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT/'official_query_labels')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--mirror', default='', help='Optional alternate host, e.g. hf-mirror.com; hashes still required')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'official_query_sources.json').read_text(encoding='utf-8'))
    args.input_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in manifest['files'].items():
        p = args.input_dir/name
        if not p.exists() and args.download:
            url = spec['url']
            if args.mirror:
                url = url.replace('huggingface.co', args.mirror)
            with urllib.request.urlopen(url, timeout=120) as response:
                p.write_bytes(response.read())
        if not p.exists():
            raise FileNotFoundError(f'{p}: supply --input-dir or --download')
        if hashlib.sha256(p.read_bytes()).hexdigest() != spec['sha256']:
            raise ValueError(f'input hash mismatch: {name}')

    # Independent exact small-population identity and boundary checks.
    for n in range(1, 18):
        for m in range(n+1):
            for k in range(n+1):
                exact = 1-(math.comb(n-m,k)/math.comb(n,k) if k <= n-m else 0)
                assert abs(survival(n,m,k)-exact) < 2e-14

    rows, domains = [], {}
    for domain, n in manifest['candidate_populations'].items():
        with (args.input_dir/f'{domain}_qa.csv').open(encoding='utf-8-sig', newline='') as f:
            qa = list(csv.DictReader(f))
        by_id = {int(r['id']): r for r in qa}
        assert len(by_id) == len(qa), 'duplicate QA ID'
        ids = [int(x) for x in (args.input_dir/f'{domain}_test.index').read_text().split()]
        assert len(ids) == len(set(ids)), 'duplicate test ID'
        assert set(ids) <= by_id.keys(), 'test ID without qrels'
        answers = [set(map(int, ast.literal_eval(by_id[q]['answer_ids']))) for q in ids]
        assert all(answers), 'empty test answer set'
        union = set().union(*answers)
        assert len(union) <= n
        m = list(map(len, answers))
        domains[domain] = dict(qa_rows=len(qa), test_queries=len(ids), unique_test_ids=len(set(ids)),
            distinct_test_answer_targets=len(union), min_answers=min(m), max_answers=max(m),
            mean_answers=math.fsum(m)/len(m), candidate_population=n,
            candidate_id_membership='not independently checked: candidate-ID inventories not supplied to this script')
        previous = 0.0
        for k in [5000, 10000, 25000]:
            for count in set(m):
                denominator = math.comb(n, count)
                exact_probability = (denominator-math.comb(n-k, count))/denominator
                assert abs(survival(n,count,k)-exact_probability) < 2e-14
            expected_count = math.fsum(survival(n, count, k) for count in m)
            rate = expected_count/len(m)
            assert previous <= rate <= 1
            assert rate + 1e-14 >= k/n
            previous = rate
            feasible = len(union) <= k
            rows.append(dict(domain=domain, candidate_population=n, test_queries=len(ids), cap=k,
                expected_random_retained_queries=f'{expected_count:.10f}',
                expected_random_query_retention=f'{rate:.12f}',
                expected_random_answer_fraction=f'{k/n:.12f}',
                test_answer_union=len(union),
                all_test_answers_fit_cap=str(feasible).lower(),
                oracle_all_answer_query_retention='1.0' if feasible else 'not feasible',
                oracle_all_answer_fraction='1.0' if feasible else 'not feasible'))
    with (ROOT/'random_cap_expectations.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    audit = dict(analysis='exact conditional expectation over uniform sampling without replacement',
        retrieval_runs=False, query_averaging='unweighted over official test queries',
        answer_metric='expected retained relevant-target fraction, equal to cap/N',
        oracle='retains union of all official test answers if it fits; uses test relevance intentionally as a selection-bias diagnostic',
        confidence_intervals='not sampling estimates: probabilities computed analytically conditional on the labels/population',
        assumptions=['N denotes eligible candidate targets', 'every listed relevant target belongs to that population',
                     'uniform target subset of exactly cap distinct targets', 'query retained iff at least one relevant target survives'],
        domains=domains, all_test_ids_resolved=True, duplicate_test_ids=False,
        small_population_identity_checks_passed=True, official_probability_integer_combination_checks_passed=True,
        source_manifest_sha256=hashlib.sha256((ROOT/'official_query_sources.json').read_bytes()).hexdigest())
    (ROOT/'random_cap_audit.json').write_text(json.dumps(audit,indent=2)+'\n', encoding='utf-8')
    for r in rows:
        print(r['domain'], r['cap'], r['expected_random_query_retention'], r['expected_random_answer_fraction'], r['all_test_answers_fit_cap'])


if __name__ == '__main__':
    main()
