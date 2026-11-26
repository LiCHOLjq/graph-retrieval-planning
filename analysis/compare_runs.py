#!/usr/bin/env python3
"""Read-only comparison of a published GVPlanner result set and an independent run.

Python 3.10+, standard library only. No network, execution, model fitting, query
filtering, or changes to either input directory. See ../README.md for the comparison command and interpretation.
"""
import argparse
import ast
import csv
import gzip
import hashlib
import itertools
import json
import math
import statistics
import struct
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

PLANS = ("reuse", "fusion", "graph_first", "adaptive")
STAGES = ("probe", "seed", "features", "scoring", "graph", "merge", "assemble", "total")
CSV_KEYS = {
    "per_query.csv": ("qid", "policy"),
    "test_summary.csv": ("policy",),
    "validation_sweep.csv": ("weight",),
    "paired_tests.csv": ("baseline", "metric"),
    "counterfactual_rankings.csv.gz": ("split", "qid", "plan"),
    "dense_rankings.csv.gz": ("split", "qid", "plan"),
    "regret.csv": ("qid",),
    "kuzu_test_rankings.csv": ("qid",),
    "timings.csv": ("qid", "repeat"),
    "kuzu_timings.csv": ("qid", "repeat"),
    "timing_means.csv": ("repeat",),
    "kuzu_timing_means.csv": ("repeat",),
    "qa_pilot_queries.csv": ("qid", "policy"),
}
JSON_FILES = ("run.json", "diagnostics.json", "dense_summary.json", "qa_pilot_summary.json")
FILES = tuple(CSV_KEYS) + JSON_FILES + ("calibration.npz",)
QA_INPUTS = {"qid", "sample_order", "sample_sha256", "policy", "selected_plan",
             "candidate_ids", "candidate_count", "evidence_character_count",
             "question_sha256", "prompt_sha256", "retrieval_top5_answer_present",
             "retrieval_top1_exact_match"}
QA_PROTOCOL = ("sample_size", "sample_rule", "sample_ids_in_hash_order", "sample_sha256",
               "policies", "retrieval", "model", "model_digest", "model_details", "ollama_template_sha256", "ollama_parameters",
               "response_schema", "system_prompt", "prompt_template", "top_k",
               "per_node_character_budget", "fields", "evidence_rendering",
               "question_truncation", "request_order", "exact_match_definition",
               "grounded_exact_match_definition", "input_sha256")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def number(x):
    if isinstance(x, bool) or x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def flatten(x, prefix=""):
    if isinstance(x, dict):
        if not x:
            yield prefix, {}
        for k, v in sorted(x.items()):
            yield from flatten(v, prefix + "/" + str(k))
    elif isinstance(x, list):
        yield prefix + "/length", len(x)
        for i, v in enumerate(x):
            yield from flatten(v, prefix + "/" + str(i))
    else:
        yield prefix, x


def load_npz(path):
    """Read numeric calibration NPY arrays without requiring NumPy."""
    result = {}
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            with z.open(name) as f:
                if f.read(6) != b"\x93NUMPY":
                    raise ValueError("Not a NPY member: " + name)
                major, minor = f.read(2)
                size_fmt = "<H" if major == 1 else "<I"
                size = struct.unpack(size_fmt, f.read(struct.calcsize(size_fmt)))[0]
                header = ast.literal_eval(f.read(size).decode("latin1" if major < 3 else "utf8"))
                dt = header["descr"]
                codes = {"f8": "d", "f4": "f", "i8": "q", "i4": "i", "u8": "Q", "u4": "I", "b1": "?"}
                if dt[1:] not in codes:
                    raise ValueError("Unsupported calibration dtype/order: " + str(header))
                endian = dt[0] if dt[0] in "<>" else "="
                data = f.read()
                values = [v[0] for v in struct.iter_unpack(endian + codes[dt[1:]], data)]
                if len(values) != math.prod(header["shape"]):
                    raise ValueError("Calibration array length mismatch: " + name)
                if any(not math.isfinite(v) for v in values):
                    raise ValueError("Non-finite calibration value: " + name)
                if header.get("fortran_order"):
                    shape = header["shape"]
                    values = [values[sum(c * math.prod(shape[:i]) for i, c in enumerate(coords))]
                              for coords in itertools.product(*(range(n) for n in shape))]
                result[name] = {"shape": list(header["shape"]), "dtype": dt, "values": values}
    return result


class Comparison:
    def __init__(self, args):
        self.args = args
        self.issues = []
        self.differences = []
        self.inventory = []
        self.loaded = {}
        self.quality = []
        self.timing = []
        self.qa = []
        self.coverage = []

    def issue(self, severity, file, message):
        self.issues.append({"severity": severity, "file": file, "message": message})

    def equal(self, a, b):
        if a == b:
            return True
        x, y = number(a), number(b)
        return x is not None and y is not None and math.isfinite(x) and math.isfinite(y) and math.isclose(
            x, y, abs_tol=self.args.atol, rel_tol=self.args.rtol)

    def delta(self, file, key, field, a, b, kind="reproducibility"):
        exact = field in {"qid", "repeat", "policy", "selected", "plan", "chosen", "matched_oracle",
                          "ranked_ids", "candidate_ids", "selected_plan", "sample_order"} or "sha256" in field or "digest" in field
        if (a != b) if exact else (not self.equal(a, b)):
            x, y = number(a), number(b)
            d = y - x if x is not None and y is not None and math.isfinite(x) and math.isfinite(y) else ""
            self.differences.append({"file": file, "key": str(key), "field": field,
                                     "reference": a, "rerun": b, "delta": d, "kind": kind})

    def load(self, side, root):
        data = {}
        for name in FILES:
            path = root / name
            if not path.is_file():
                self.issue("error", name, f"{side}: required file missing")
                continue
            self.inventory.append({"side": side, "file": name, "bytes": path.stat().st_size,
                                   "sha256": sha256(path)})
            try:
                if name.endswith(".json"):
                    def reject_constant(value):
                        raise ValueError("Non-finite JSON number: " + value)
                    data[name] = json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=reject_constant)
                    if name == "qa_pilot_summary.json":
                        protocol = data[name].get("protocol", {})
                        if "input_sha256" in protocol:
                            hashes = {}
                            for key, digest in protocol["input_sha256"].items():
                                key = key.replace("\\", "/")
                                if key.rsplit("/", 1)[-1] in FILES:
                                    key = "derived_results/" + key.rsplit("/", 1)[-1]
                                hashes[key] = digest
                            protocol["input_sha256"] = hashes
                elif name.endswith(".npz"):
                    data[name] = load_npz(path)
                else:
                    opener = gzip.open if name.endswith(".gz") else open
                    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
                        reader = csv.DictReader(f)
                        fields = reader.fieldnames or []
                        if len(fields) != len(set(fields)) or not set(CSV_KEYS[name]) <= set(fields):
                            raise ValueError("Invalid/duplicate columns or missing key column")
                        rows = {}
                        for row in reader:
                            if None in row or any(v is None for v in row.values()):
                                raise ValueError("Malformed CSV row")
                            key = tuple(row[k] for k in CSV_KEYS[name])
                            if key in rows:
                                raise ValueError("Duplicate key: " + str(key))
                            for col, value in row.items():
                                n = number(value)
                                if n is not None and not math.isfinite(n):
                                    raise ValueError("Non-finite number: " + str(key) + "/" + col)
                            rows[key] = row
                        if not rows:
                            raise ValueError("Empty CSV")
                        data[name] = {"fields": fields, "rows": rows}
            except (ValueError, OSError, EOFError, KeyError, struct.error, zipfile.BadZipFile) as e:
                self.issue("error", name, side + ": " + str(e))
        extras = sorted(p.name for p in root.iterdir() if p.is_file() and p.name not in FILES)
        if extras:
            self.issue("info", "inventory", side + " additional files (not silently scored): " + ", ".join(extras))
        self.loaded[side] = data

    def compare_files(self):
        a, b = self.loaded["reference"], self.loaded["rerun"]
        for name in CSV_KEYS:
            if name not in a or name not in b:
                continue
            x, y = a[name], b[name]
            if set(x["fields"]) != set(y["fields"]):
                self.issue("error", name, "Column sets differ; paired comparison is not complete")
            missing, extra = set(x["rows"]) - set(y["rows"]), set(y["rows"]) - set(x["rows"])
            self.coverage.append({"file": name, "reference_rows": len(x["rows"]), "rerun_rows": len(y["rows"]),
                                  "missing_keys": sorted(missing), "extra_keys": sorted(extra)})
            if missing or extra:
                self.issue("error", name, f"Missing {len(missing)} and extra {len(extra)} keys; no intersection-only quality claim is permitted")
            for key in sorted(set(x["rows"]) | set(y["rows"])):
                if key not in x["rows"] or key not in y["rows"]:
                    self.differences.append({"file": name, "key": str(key), "field": "ROW",
                                             "reference": "present" if key in x["rows"] else "missing",
                                             "rerun": "present" if key in y["rows"] else "missing", "delta": "", "kind": "coverage"})
                    continue
                for col in sorted(set(x["fields"]) | set(y["fields"])):
                    kind = "reproducibility"
                    if ("timing" in name and col in STAGES) or (name == "qa_pilot_queries.csv" and col not in QA_INPUTS):
                        kind = "observed_variation"
                    self.delta(name, key, col, x["rows"][key].get(col), y["rows"][key].get(col), kind)
        for name in JSON_FILES + ("calibration.npz",):
            if name not in a or name not in b:
                continue
            x, y = dict(flatten(a[name])), dict(flatten(b[name]))
            for field in sorted(set(x) | set(y)):
                kind = "reproducibility"
                if name == "run.json" and field.strip("/") not in {"validation", "fit", "tune", "test", "profile", "price", "hardware_timing"}:
                    kind = "environment"
                if name == "dense_summary.json" and field.split("/")[1] in {"onnxruntime", "tokenizers"}:
                    kind = "environment"
                if name == "qa_pilot_summary.json":
                    kind = "observed_variation"
                    parts = field.split("/")
                    if len(parts) > 2 and parts[1] == "protocol":
                        if parts[2] in QA_PROTOCOL or (parts[2] == "options" and parts[-1] != "num_thread"):
                            kind = "reproducibility"
                        if field.startswith("/protocol/input_sha256/derived_results/"):
                            kind = "provenance"
                self.delta(name, "", field, x.get(field), y.get(field), kind)

    def check(self, ok, file, side, message):
        if not ok:
            self.issue("error", file, side + ": " + message)

    def audit(self, side):
        d = self.loaded[side]
        def rows(name):
            return list(d.get(name, {}).get("rows", {}).values())
        run = d.get("run.json", {})
        pq = rows("per_query.csv")
        groups = defaultdict(list)
        for row in pq:
            groups[row["policy"]].append(row)
        ids = {x["qid"] for x in groups.get("reuse", [])}
        self.check(len(ids) == run.get("test", -1), "per_query.csv", side, "Test query count disagrees with run.json")
        summaries = {x["policy"]: x for x in rows("test_summary.csv")}
        self.check(set(groups) == set(summaries), "test_summary.csv", side, "Summary and per-query policy sets differ")
        for policy, rr in sorted(groups.items()):
            self.check({x["qid"] for x in rr} == ids, "per_query.csv", side, "Incomplete policy cohort: " + policy)
            for metric, col in (("mrr10", "rr10"), ("ndcg10", "ndcg10"), ("hit10", "hit10"), ("recall10", "recall10"), ("edges", "edges")):
                val = statistics.fmean(float(x[col]) for x in rr)
                self.quality.append({"side": side, "experiment": "BM25", "policy": policy, "metric": metric, "n": len(rr), "value": val})
                self.check(self.equal(val, summaries.get(policy, {}).get(metric)), "test_summary.csv", side, "Aggregate mismatch: " + policy + "/" + metric)
            counts = Counter(x["selected"] for x in rr)
            for plan in PLANS:
                self.check(self.equal(counts[plan], summaries.get(policy, {}).get(plan)), "test_summary.csv", side, "Selection count mismatch: " + policy + "/" + plan)
        for file in ("counterfactual_rankings.csv.gz", "dense_rankings.csv.gz"):
            cohorts = defaultdict(set)
            for row in rows(file):
                cohorts[(row["split"], row["plan"])].add(row["qid"])
            for split, size in (("val", run.get("validation", -1)), ("test", run.get("test", -1))):
                same = [cohorts[(split, p)] for p in PLANS]
                self.check(all(len(s) == size for s in same) and all(s == same[0] for s in same), file, side, "Incomplete all-plan cohort: " + split)
                if split == "test":
                    self.check(all(s == ids for s in same), file, side, "Test IDs disagree with BM25 per-query records")
        for policy, vals in sorted(d.get("dense_summary.json", {}).get("policies", {}).items()):
            for metric in ("mrr10", "ndcg10", "hit10", "recall10", "edges"):
                self.quality.append({"side": side, "experiment": "dense", "policy": policy, "metric": metric, "n": d["dense_summary.json"].get("test"), "value": vals[metric]})
                fixed = [x for x in rows("dense_rankings.csv.gz") if x["split"] == "test" and x["plan"] == policy]
                if fixed:
                    col = "rr10" if metric == "mrr10" else metric
                    self.check(self.equal(statistics.fmean(float(x[col]) for x in fixed), vals[metric]), "dense_summary.json", side, "Fixed-plan aggregate mismatch: " + policy + "/" + metric)
        for file, means in (("timings.csv", "timing_means.csv"), ("kuzu_timings.csv", "kuzu_timing_means.csv")):
            rr = rows(file)
            if not rr:
                continue
            by_repeat = defaultdict(list)
            for x in rr:
                by_repeat[x["repeat"]].append(x)
                self.check(all(float(x[c]) >= 0 for c in STAGES), file, side, "Negative stage time")
                self.check(math.isclose(sum(float(x[c]) for c in STAGES[:-1]), float(x["total"]), abs_tol=2e-6, rel_tol=1e-6), file, side, "Stage sum differs from total for " + str((x["qid"], x["repeat"])))
            cohort = [set(x["qid"] for x in z) for z in by_repeat.values()]
            self.check(len(cohort) == 3 and all(len(s) == run.get("profile", -1) for s in cohort) and all(s == cohort[0] for s in cohort) and cohort[0] <= ids, file, side, "Expected three complete passes on the fixed profiling cohort")
            mm = {x["repeat"]: x for x in rows(means)}
            self.check(set(mm) == set(by_repeat), means, side, "Repeat IDs differ")
            for stage in STAGES:
                values = [float(x[stage]) for x in rr]
                pass_means = [statistics.fmean(float(x[stage]) for x in z) for z in by_repeat.values()]
                self.timing.append({"side": side, "file": file, "stage": stage, "n": len(values), "unit": "ms", "mean": statistics.fmean(values), "median": statistics.median(values), "pass_mean_min": min(pass_means), "pass_mean_max": max(pass_means)})
                for rep, z in by_repeat.items():
                    self.check(self.equal(statistics.fmean(float(x[stage]) for x in z), mm.get(rep, {}).get(stage)), means, side, "Recorded pass mean disagrees with raw timings")
        self.audit_qa(side, d, rows, ids)

    def audit_qa(self, side, d, rows, test_ids):
        s = d.get("qa_pilot_summary.json", {})
        rr = rows("qa_pilot_queries.csv")
        if not s or not rr:
            return
        p = s.get("protocol", {})
        actual_hash = next((x["sha256"] for x in self.inventory if x["side"] == side and x["file"] == "qa_pilot_queries.csv"), None)
        self.check(s.get("queries_csv_sha256") == actual_hash, "qa_pilot_summary.json", side, "QA CSV hash does not match its summary provenance")
        ids = {str(x) for x in p.get("sample_ids_in_hash_order", [])}
        n = p.get("sample_size", -1)
        self.check(s.get("status") == "complete" and s.get("requests_completed") == 2*n and len(rr) == 2*n, "qa_pilot_queries.csv", side, "Pilot incomplete; failed requests must not be dropped")
        self.check(len(ids) == n and ids <= test_ids, "qa_pilot_summary.json", side, "Invalid sample IDs/count")
        expected = sorted(test_ids, key=lambda q: hashlib.sha256(("pilot-1:" + q).encode()).hexdigest())[:n]
        self.check([str(x) for x in p.get("sample_ids_in_hash_order", [])] == expected, "qa_pilot_summary.json", side, "Sample is not the predetermined hash sample of ALL test IDs")
        for policy in ("reuse", "four"):
            z = [x for x in rr if x["policy"] == policy]
            self.check({x["qid"] for x in z} == ids and len(z) == n, "qa_pilot_queries.csv", side, "Missing/extra QA query for " + policy)
            result = {"side": side, "policy": policy, "n": len(z)}
            recorded = s.get("results", {}).get("by_policy", {}).get(policy, {})
            for col in ("exact_match", "grounded_exact_match", "abstained", "candidate_valid", "quote_verbatim_in_cited_paragraph", "citation_matches_answer", "retrieval_top5_answer_present", "retrieval_top1_exact_match"):
                val = sum(int(x[col]) for x in z)
                result[col] = val
                self.check(self.equal(val, recorded.get(col)), "qa_pilot_summary.json", side, "QA count mismatch: " + policy + "/" + col)
            result["request_errors"] = sum(bool(x.get("request_error_type")) for x in z)
            self.check(result["request_errors"] == 0, "qa_pilot_queries.csv", side, "QA request errors present; report all rows and investigate")
            for col in ("prompt_tokens", "output_tokens", "wall_seconds", "ollama_total_seconds"):
                vals = [float(x[col]) for x in z if x[col] != ""]
                result[col + "_observed_n"] = len(vals)
                result[col + "_mean"] = statistics.fmean(vals) if vals else None
                self.check(len(vals) == n, "qa_pilot_queries.csv", side, "Missing measurements: " + policy + "/" + col)
                if col in ("prompt_tokens", "output_tokens") and vals:
                    self.check(self.equal(statistics.fmean(vals), recorded.get(col + "_mean")), "qa_pilot_summary.json", side, "QA token mean mismatch")
            self.qa.append(result)

    def write(self, out):
        diff_counts = Counter(x["kind"] for x in self.differences)
        errors = sum(x["severity"] == "error" for x in self.issues)
        code = 2 if errors else (1 if diff_counts["reproducibility"] or diff_counts["coverage"] else 0)
        report = {"schema": 1, "reference": str(self.args.reference), "rerun": str(self.args.rerun),
                  "tolerance": {"atol": self.args.atol, "rtol": self.args.rtol},
                  "exit_code": code, "issues": self.issues, "difference_counts": dict(diff_counts),
                  "inventory": self.inventory, "coverage": self.coverage, "quality": self.quality,
                  "timing": self.timing, "qa": self.qa,
                  "limitations": ["Reference artifacts are a comparison target, not independent proof that the science is correct.",
                                  "All policies/queries/repeats are checked. Missing keys invalidate paired claims; no test filtering is supported.",
                                  "Runtime and LLM outputs may vary across platforms. Reported variation is not an efficacy or speedup claim.",
                                  "Dense per-query files contain fixed-plan counterfactuals, not selected-policy query IDs. Dense selector means are compared as recorded; fixed-plan means are recomputed.",
                                  "No test-time retuning, new hypothesis testing, bootstrap selection, or semantic entailment assessment is performed."]}
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
        for filename, data in (("all_differences.csv", self.differences), ("quality.csv", self.quality), ("timing.csv", self.timing), ("qa.csv", self.qa)):
            columns = sorted({k for row in data for k in row}) or ["no_differences"]
            with (out / filename).open("w", encoding="utf8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=columns)
                w.writeheader()
                w.writerows(data)
        for filename, data, keys, value in (("quality_comparison.csv", self.quality, ("experiment", "policy", "metric"), "value"),
                                             ("timing_comparison.csv", self.timing, ("file", "stage"), "mean")):
            grouped = defaultdict(dict)
            for row in data:
                grouped[tuple(row[k] for k in keys)][row["side"]] = row
            result = []
            for key, sides in sorted(grouped.items()):
                x, y = sides.get("reference"), sides.get("rerun")
                record = dict(zip(keys, key))
                record.update(reference_n=x["n"] if x else "", rerun_n=y["n"] if y else "",
                              reference=x[value] if x else "", rerun=y[value] if y else "",
                              delta=y[value]-x[value] if x and y else "")
                result.append(record)
            with (out / filename).open("w", encoding="utf8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(keys) + ["reference_n", "rerun_n", "reference", "rerun", "delta"])
                w.writeheader()
                w.writerows(result)
        lines = ["# Complete-run comparison", "", f"Exit code: **{code}** (0: deterministic artifacts agree; 1: reproducibility differences; 2: incomplete/invalid artifacts).", "",
                 f"Reference: `{self.args.reference}`", f"Rerun: `{self.args.rerun}`", "",
                 f"Absolute tolerance {self.args.atol:g}; relative tolerance {self.args.rtol:g}. These tolerances do not apply to query coverage or ranking IDs.", "",
                 "## Coverage and integrity", "", f"Integrity errors: {errors}. All differences are retained in all_differences.csv; nothing is selected by test performance.", ""]
        lines += [f"- {x['severity'].upper()}: {x['file']}: {x['message']}" for x in self.issues]
        lines += ["", "## Quality (all policies)", "", "| Side | Experiment | Policy | N | MRR@10 |", "|---|---|---|---:|---:|"]
        lines += [f"| {x['side']} | {x['experiment']} | {x['policy']} | {x['n']} | {x['value']:.8f} |" for x in self.quality if x["metric"] == "mrr10"]
        lines += ["", "All other quality metrics and logical work are in quality.csv. Published paired-test and sweep fields are also compared in full; no new inferential claim is made.", "", "## Timing (all stages)", "", "| Side | File | Stage | N | Mean ms | Pass-mean range ms |", "|---|---|---|---:|---:|---:|"]
        lines += [f"| {x['side']} | {x['file']} | {x['stage']} | {x['n']} | {x['mean']:.6f} | {x['pass_mean_min']:.6f}–{x['pass_mean_max']:.6f} |" for x in self.timing]
        lines += ["", "## QA (complete fixed sample)", "", "| Side | Policy | N | Correct entity | Correct + mechanical quotation check | Input tokens | Output tokens |", "|---|---|---:|---:|---:|---:|---:|"]
        lines += [f"| {x['side']} | {x['policy']} | {x['n']} | {x['exact_match']} | {x['grounded_exact_match']} | {x['prompt_tokens_mean']} | {x['output_tokens_mean']} |" for x in self.qa]
        lines += ["", "## Interpretation", ""] + ["- " + x for x in report["limitations"]]
        lines += ["", "Environment changes, request-level QA variation and every differing value are retained in report.json/all_differences.csv. SHA-256 file hashes are provenance, not a requirement for gzip/NPZ container byte identity."]
        (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
        print(f"Comparison complete: exit={code}; integrity_errors={errors}; differences={dict(diff_counts)}")
        print(out / "report.md")
        return code


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True, help="Published repository results directory")
    p.add_argument("--rerun", type=Path, required=True, help="Independent rerun results directory, already copied locally")
    p.add_argument("--out", type=Path, required=True, help="Report directory outside both input trees")
    p.add_argument("--atol", type=float, default=1e-8)
    p.add_argument("--rtol", type=float, default=1e-7)
    args = p.parse_args()
    for k in ("reference", "rerun", "out"):
        setattr(args, k, getattr(args, k).resolve())
    if not args.reference.is_dir() or not args.rerun.is_dir():
        p.error("Both input directories must already exist; this script never connects or downloads")
    if args.atol < 0 or args.rtol < 0 or not math.isfinite(args.atol + args.rtol):
        p.error("Tolerances must be finite and nonnegative")
    if any(args.out == root or root in args.out.parents for root in (args.reference, args.rerun)):
        p.error("Report output must be outside both result directories")
    for root in (args.reference, args.rerun):
        for ancestor in root.parents:
            if (ancestor / ".git").exists():
                if args.out == ancestor or ancestor in args.out.parents:
                    p.error("Report output must also be outside the input's Git repository")
                break
    comp = Comparison(args)
    comp.load("reference", args.reference)
    comp.load("rerun", args.rerun)
    comp.compare_files()
    for side in ("reference", "rerun"):
        try:
            comp.audit(side)
        except (KeyError, ValueError, TypeError, ZeroDivisionError, statistics.StatisticsError) as e:
            comp.issue("error", "internal_consistency", side + ": malformed/incomplete artifact: " + str(e))
    return comp.write(args.out)


if __name__ == "__main__":
    sys.exit(main())
