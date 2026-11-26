#!/usr/bin/env python3
"""Verify packaged scientific artifacts without downloads or experiment execution.

Python 3.10+, standard library only. Run from any working directory. Exit 0 means
file hashes and the declared integrity checks pass; it is not a claim that
platform-dependent outputs are identical or that the underlying science is proved.
"""
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))
from compare_runs import Comparison, load_npz, sha256
from fetch_inputs import urls


def main():
    errors = []
    def check(condition, message):
        if not condition:
            errors.append(message)

    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))

    def verify_manifest(name):
        manifest = read_json(ROOT / name)
        check(isinstance(manifest, dict) and bool(manifest), name + ": empty/invalid manifest")
        for relative, digest in manifest.items():
            path = PurePosixPath(relative)
            check(not path.is_absolute() and ".." not in path.parts and "\\" not in relative,
                  name + ": nonportable path " + relative)
            target = ROOT / path
            check(target.is_file(), "Missing file: " + relative)
            if target.is_file():
                check(sha256(target) == digest, "SHA-256 mismatch: " + relative)
        return manifest

    manifest = verify_manifest("SHA256.json")
    linux_manifest = verify_manifest("replications/linux/SHA256.json")
    expected_linux = {name for name in manifest if name.startswith(("results/linux/", "replications/linux/"))
                      and name != "replications/linux/SHA256.json"}
    check(set(linux_manifest) == expected_linux, "Linux manifest coverage differs from root manifest")
    inputs = read_json(ROOT / "input_sha256.json")
    check(len(inputs) == 42 and set(inputs) == set(urls("https://huggingface.co")),
          "Pinned input inventory must cover exactly the 42 downloader paths")
    check(all(re.fullmatch(r"[0-9a-f]{64}", x) for x in inputs.values()), "Invalid pinned input digest")

    # The shared comparison reader rejects duplicate/missing keys, malformed CSV,
    # non-finite values and nonnumeric NPZ arrays, then checks complete cohorts,
    # aggregate means, timing stage sums, pilot samples and pilot result counts.
    comp = Comparison(SimpleNamespace(atol=1e-8, rtol=1e-7))
    for side in ("windows", "linux"):
        result_dir = ROOT / "results" / side
        comp.load(side, result_dir)
        comp.audit(side)
        run = read_json(result_dir / "run.json")
        check([run[k] for k in ("validation", "fit", "tune", "test", "profile")] ==
              [2241, 1062, 1179, 2801, 280], side + ": unexpected recorded cohort sizes")
        check(len(comp.loaded[side]["validation_sweep.csv"]["rows"]) == 6,
              side + ": expected six validation operating points")
        check(len(comp.loaded[side]["paired_tests.csv"]["rows"]) == 12,
              side + ": expected twelve paired test contrasts")
        pilot = read_json(result_dir / "qa_pilot_summary.json")
        protocol = pilot["protocol"]
        digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        check(digest == pilot["protocol_sha256"], side + ": pilot protocol digest mismatch")
        for key, expected in protocol["input_sha256"].items():
            portable = key.replace("\\", "/")
            supplied = result_dir / portable.rsplit("/", 1)[-1]
            actual = sha256(supplied) if supplied.is_file() else inputs.get(portable)
            check(actual == expected, side + ": pilot input digest mismatch for " + portable)

    # Validate the additional sensitivity archive without normalizing its bytes.
    sensitivity = ROOT / "replications/linux/dense_default_6threads"
    import csv
    import gzip
    with gzip.open(sensitivity / "dense_rankings.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(len(rows) == 20168 and len({(r["split"], r["qid"], r["plan"]) for r in rows}) == 20168,
          "Six-thread dense archive has incomplete or duplicate plan/query keys")
    check(read_json(sensitivity / "dense_summary.json") == read_json(ROOT / "results/linux/dense_summary.json"),
          "Recorded Linux six/eight-thread summary agreement changed")

    for name, key in (("analysis/aggregate_analysis_checks.json", "input_sha256"),
                      ("analysis/figure2_rounding_bounds.json", "sources")):
        for source, digest in read_json(ROOT / name)[key].items():
            check(sha256(ROOT / "analysis" / source) == digest, name + ": input provenance mismatch")
    for suffix in ("validation_sweep.csv", "paired_tests.csv", "run.json"):
        check((ROOT / "analysis" / ("full_prime_" + suffix)).read_bytes() ==
              (ROOT / "results/windows" / suffix).read_bytes(), "Figure 3 source mismatch: " + suffix)
    errors.extend(item["file"] + ": " + item["message"] for item in comp.issues if item["severity"] == "error")
    report = {"status": "FAIL" if errors else "PASS", "distribution_files": len(manifest),
              "pinned_external_inputs": len(inputs), "platforms": ["windows", "linux"],
              "test_queries_per_platform": 2801, "pilot_requests_per_platform": 128,
              "errors": errors,
              "scope": "Artifact integrity and complete-record consistency; no experiments or downloads were run."}
    print(json.dumps(report, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2))
        sys.exit(1)
