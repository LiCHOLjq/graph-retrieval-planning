# Graph retrieval planning

Code, fitted parameters and recorded experiments for *Cost-Aware Graph-Vector Hybrid Retrieval Planning for GraphRAG*. The complete [Windows results](results/windows/) and independent [Linux results](results/linux/) are retained as separate scientific conditions. [Linux setup and comparison notes](replications/linux/README.md) describe the second execution. Historical aggregate tables and their plotting code are included separately from these full-corpus measurements.

## Verify the distribution

From the repository root, use Python 3.10 or later:

```sh
python verify_artifacts.py
python analysis/compare_runs.py --reference results/windows --rerun results/linux --out ../platform-comparison
```

`SHA256.json` covers every distribution file except itself. Git attributes preserve file bytes across operating systems. The verifier checks the manifest, compressed archives and key result coverage without downloading data or running models. The comparison command checks all paired keys and internal aggregates; exit code 1 is expected because the recorded dense rankings differ between platforms. Exit code 2 indicates missing coverage or inconsistent artifacts. Output is written outside the repository and both input directories.

## Reproduce the full-corpus Prime experiment

Use 64-bit Python 3.11 in a new environment. Recorded retrieval runs used Python 3.11.14. The Windows host had an Intel Core i9-12900K and 31.75 GiB RAM; the Linux host had an Intel Xeon w9-3475X and approximately 125 GiB RAM. Recorded environment details are retained in each `run.json` and the [Linux package list](replications/linux/python_packages.txt). The Linux generator pilot used Python 3.12.3, separately from the retrieval environment. Requirements give the tested main computational versions; renderer versions may differ within the stated plotting range.

Choose a writable disk with room for the extracted graph and databases. On Windows, the Kuzu cache must use an ASCII-only absolute path. Use fresh output/cache directories for a new run and keep the archived results as references.

```sh
python -m pip install -r requirements.txt
python fetch_inputs.py --data inputs
python prime_replay.py --data inputs --out replay
python prime_diagnostics.py --data inputs --out replay --cache cache/diagnostics
python prime_graph_backend.py --data inputs --out replay --cache cache/kuzu
```

The Kuzu command above is suitable on Linux. On Windows replace `cache/kuzu` with an ASCII-only absolute path, for example `C:/graph-retrieval-cache/kuzu`. The scripts accept explicit input, output and cache paths.

The downloader obtains official STaRK-Syn labels and splits from [snap-stanford/stark](https://huggingface.co/datasets/snap-stanford/stark) and the serialized Prime graph from [DKGI-STaRK-Graphs](https://huggingface.co/datasets/yuyangbai/DKGI-STaRK-Graphs). Upstream revisions and all 42 file SHA-256 digests are pinned in the downloader and [input manifest](input_sha256.json). A download mirror can be selected with `--base`; hashes are still required. Benchmark data and model licenses/terms remain those of their upstream providers. Large benchmark/model inputs and caches are downloaded locally, rather than included in this distribution.

The experiment covers all 129,375 eligible Prime targets and all 2,801 official test queries. Hash parity divides the 2,241 validation queries into 1,062 coefficient-fitting and 1,179 weight-selection queries. The script fits both ridge models, sweeps the routing price on validation, evaluates the fixed and selected policies, and computes paired intervals and Holm-adjusted sign-flip tests. The warm timing protocol uses three shuffled passes over 280 official profiling queries. The Kuzu adapter verifies all test rankings and edge counts against the SQLite executor before profiling. Work counts emitted neighbor occurrences. Hardware/software differences confound the measured latency comparison; these observations are not controlled backend speedup estimates.

## Recorded outputs

The following files occur in both `results/windows/` and `results/linux/`:

| Files | Contents |
| --- | --- |
| `test_summary.csv`, `per_query.csv` | Test metrics, logical work and selected plan for each policy |
| `counterfactual_rankings.csv.gz` | Fixed-plan top-ten IDs, observed RR@10/work and both predictions on every validation and test query |
| `calibration.npz`, `run.json` | Normalization, ridge coefficients/intercepts, split sizes, routing price and runtime versions |
| `validation_sweep.csv`, `paired_tests.csv` | All six validation operating points and twelve paired test contrasts |
| `regret.csv`, `diagnostics.json` | Matched-price oracle regret, score errors, edge checks and fitted logistic extension |
| `kuzu_test_rankings.csv` | Selected-plan rankings and logical work for all test queries |
| `timings.csv`, `kuzu_timings.csv`, `kuzu_timing_means.csv`, `timing_means.csv` | Individual stage measurements in milliseconds and three pass means |
| `dense_summary.json`, `dense_rankings.csv.gz` | Dense model parameters, sweep, exploratory intervals and all fixed-plan rankings |
| `qa_pilot_summary.json`, `qa_pilot_queries.csv` | Generator configuration, sample IDs, counts, hashes, token counts and mechanical evaluation indicators |

The two-plan and four-plan routers share a fitted score model. The broad BM25 oracle summary evaluates utility at 0.01 per 100 edges; the matched diagnostic uses the selected routing price of 0.04 per 100 edges. These are distinct quantities.

## Dense backbone and local entity-answer pilot

The dense sensitivity analysis replaces BM25 with exact cosine search over all Prime targets. The frozen 8-bit ONNX MiniLM encoder uses at most 32 tokens per document and 64 per query; model/tokenizer bytes and their true upstream revision are verified by the script. Both predictors use the same validation partition as BM25.

```sh
python prime_dense.py --data inputs --out replay --adjacency replay/prime-neighbors.sqlite --model-dir cache/minilm --threads 8
```

Both main platform records used eight ONNX CPU threads. The [Linux six-thread sensitivity outputs](replications/linux/dense_default_6threads/) are also preserved. Dense rankings and selected prices differ between platforms; do not substitute one platform's confidence interval for the other's. Dense intervals are exploratory MRR intervals, separate from the twelve BM25 contrasts and their Holm correction.

For the generator pilot, use local Ollama 0.6.3 and `qwen2.5:1.5b` with the model digest recorded in each pilot summary. No external inference API is needed. Start a loopback-only Ollama service separately, then run:

```sh
ollama pull qwen2.5:1.5b
python prime_qa_pilot.py --data inputs --out replay --host http://127.0.0.1:11434
```

A model tag can change upstream: verify that the installed model digest is `65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`. Use a matching locally installed manifest/blobs when necessary. The archived summaries preserve the actual service version, endpoint, model digest and fixed options.

The pilot consumes the BM25 outputs produced above and presents the top five candidates for 64 official test IDs selected by ascending SHA-256 of `pilot-1:` plus the query ID. Both policies use the same prompt template and model settings; their retrieved evidence can differ. All 128 corresponding prompt hashes match across platforms. Even identical prompts can yield different response strings at temperature zero and a fixed seed. Exact match compares the selected entity with official answer IDs. Grounded exact match additionally requires a matching citation number and a verbatim quote in that paragraph; it is a mechanical provenance check, not semantic fact checking. Raw questions, evidence paragraphs and free-form model responses are not distributed.

## Historical analyses and figures

```sh
python analysis/recompute_aggregate_analysis.py
python analysis/recompute_figure2.py
python analysis/analyze_random_caps.py --download
python analysis/make_figures.py
python analysis/make_figure3.py
python historical_figure/generate_experiment_figures.py --output-dir outputs/historical-figures
```

The first two commands recompute contrasts and coordinates from transcribed table means. The cap analysis calculates exact expected answer survival under uniform target sampling on all three official test splits; it does not infer the historical engine's sampling process. Figures 1 and 2 depict architecture and historical table comparisons. Figure 3 uses the archived Windows BM25 sweep and paired tests in `analysis/full_prime_*`; the scientific BM25 records agree across platforms. To redraw it from a new replay, copy the new `validation_sweep.csv`, `paired_tests.csv` and `run.json` into `analysis/` using the `full_prime_` prefix. The plotting scripts write their exports alongside analysis data and into `figures/`; these commands regenerate derived artifacts, so distribution hash checks should be run before changing them.

The separate historical plotting script reconstructs the earlier Figure 2 using only its printed Table I. It writes English filenames, plot coordinates and a provenance manifest. `--source-pdf PATH` optionally records a locally supplied historical paper's basename and digest; no manuscript is required or included. [Historical plotting notes](historical_figure/README.md) explain the two distinct figure reconstructions.

The historical capped planner engine, per-query traces, tuning records and inclusion manifests were not present in the surviving scientific material. Its aggregate tables support inspection and recomputation of tabulated contrasts. The independent full-corpus implementation supports fresh execution, query-level comparisons and backend verification. See [provenance notes](PROVENANCE.md) for the distinction between recorded execution digests and current distribution hashes.
